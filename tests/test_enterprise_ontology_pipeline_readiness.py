"""Binding, evidence coverage and readers agree on the usable pipeline."""

import os

import pytest
from fastapi import HTTPException
from sqlalchemy import JSON, MetaData
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Session

from app.models.audit_log import AuditLog
from app.models.datasets.records import Dataset
from app.models.documents.records import Document, DocumentChunk
from app.models.knowledge_graph.enterprise_ontology import (
    EnterpriseOntology,
    EnterpriseOntologyBindingJob,
    EnterpriseOntologyDocument,
    EnterpriseOntologyVersion,
)
from app.rag.kg.enterprise_ontology import binding_jobs, documents
from app.rag.kg.enterprise_ontology.activation import active_version_id, switch_dataset_version
from app.rag.kg.enterprise_ontology.definition import OntologyDefinition
from app.rag.kg.enterprise_ontology.preview import ChunkPreview
from app.rag.kg.enterprise_ontology.versions import publish_version, update_draft
from tests.test_enterprise_ontology_activation import _activate, _active_url, _bind, _chunk, _document, _prepare
from tests.test_enterprise_ontology_activation import activation as activation


@pytest.mark.parametrize(
    ("status", "ready", "expected"),
    [
        ("completed", None, True),
        ("processing", True, True),
        ("processing", "true", True),
        ("processing", "false", False),
        ("processing", "unknown", False),
        ("processing", 1, False),
        ("failed", True, True),
        ("pending", None, False),
        ("processing", False, False),
        ("failed", False, False),
        ("quarantined", None, False),
    ],
)
def test_prepared_count_must_match_readable_pipeline_and_activation(activation, status, ready, expected):
    db, client, dataset, workspace = activation
    version = publish_version(db, workspace, expected_revision=1, account_id="reviewer")
    doc = _document(db, dataset)
    doc.status = "completed"
    chunk = _chunk(db, doc, 0, "approved")
    _prepare(db, doc, version, "approved", [chunk])
    assert _activate(client, dataset, version).status_code == 200
    doc.status = status
    if ready is not None:
        doc.doc_metadata = {**doc.doc_metadata, "active_pipeline_ready": ready}
    db.commit()
    response = client.get(_active_url(dataset)).json()
    assert response["published_document_count"] == 1
    rows = list(
        documents.iter_readable_evidence(
            db,
            tenant_id=dataset.tenant_id,
            account_id="reviewer",
            dataset_ids=[dataset.id],
            version_id=version.id,
            document_ids=[doc.id],
        )
    )
    assert (response["prepared_document_count"], len(rows)) == (int(expected), int(expected))
    assert _activate(client, dataset, version).status_code == (200 if expected else 409)
    assert active_version_id(db, dataset.tenant_id, dataset.id) == version.id


def test_partial_pipeline_does_not_spend_model_work_or_activate(activation, monkeypatch):
    db, client, dataset, workspace = activation
    version = publish_version(db, workspace, expected_revision=1, account_id="reviewer")
    doc = _document(db, dataset)
    doc.status = "processing"
    _chunk(db, doc, 0, "approved")
    db.commit()
    calls = []

    class Model:
        async def aclose(self):
            pass

    async def create():
        return Model()

    async def extract(_definition, chunks, *, llm_client):
        calls.extend(c.id for c in chunks)
        return [ChunkPreview(document_id=c.document_id, chunk_id=c.id, page=None) for c in chunks]

    monkeypatch.setattr(binding_jobs, "create_llm_client", create)
    monkeypatch.setattr(binding_jobs, "preview_ontology_extraction", extract)
    response = _bind(client, dataset, version)
    assert response.status_code == 409
    assert calls == [] and active_version_id(db, dataset.tenant_id, dataset.id) is None
    doc.status = "completed"
    db.commit()
    assert _bind(client, dataset, version).status_code == 200
    assert len(calls) == 1


def test_binding_save_rejects_a_pipeline_that_became_unavailable(activation):
    db, _, dataset, workspace = activation
    version = publish_version(db, workspace, expected_revision=1, account_id="reviewer")
    doc = _document(db, dataset)
    doc.status = "completed"
    chunk = _chunk(db, doc, 0, "approved")
    db.commit()
    with Session(db.get_bind()) as writer:
        writer.get(Document, doc.id).status = "failed"
        writer.commit()
    with pytest.raises(HTTPException) as error:
        documents.save_binding_evidence(
            db,
            tenant_id=dataset.tenant_id,
            account_id="reviewer",
            dataset_id=dataset.id,
            document_id=doc.id,
            version_id=version.id,
            pipeline_hash="approved",
            previews=[ChunkPreview(document_id=doc.id, chunk_id=chunk.id, page=None)],
        )
    assert error.value.status_code == 409


def test_reopen_evidence_uses_the_pipeline_selected_in_a_second_session(activation):
    db, _, dataset, workspace = activation
    version = publish_version(db, workspace, expected_revision=1, account_id="reviewer")
    doc = _document(db, dataset)
    doc.status = "completed"
    old = _chunk(db, doc, 0, "approved")
    new = _chunk(db, doc, 0, "v2")
    _prepare(db, doc, version, "approved", [old])
    _prepare(db, doc, version, "v2", [new])

    def read():
        _, selected, previews = documents.load_document_evidence(
            db, tenant_id=dataset.tenant_id, account_id="reviewer", document_id=doc.id, version_id=version.id
        )
        return selected, [preview.chunk_id for preview in previews]

    assert read() == ("approved", [old.id])
    with Session(db.get_bind()) as writer:
        writer.get(Document, doc.id).doc_metadata = {"active_pipeline_hash": "v2"}
        writer.commit()
    assert read() == ("v2", [new.id])


@pytest.mark.parametrize("mutation", ["page", "position", "reprocessed", "other_chunk", "unchanged"])
def test_graph_edit_targets_the_exact_source_revision_that_the_editor_opened(activation, mutation):
    db, client, dataset, workspace = activation
    metadata = MetaData()
    table = AuditLog.__table__.to_metadata(metadata)
    for column in table.columns:
        if isinstance(column.type, JSONB):
            column.type = JSON()
    metadata.create_all(db.get_bind())
    version = publish_version(db, workspace, expected_revision=1, account_id="reviewer")
    doc = _document(db, dataset)
    first = _chunk(db, doc, 0, "approved")
    second = _chunk(db, doc, 1, "approved")
    _prepare(db, doc, version, "approved", [first, second])
    assert _activate(client, dataset, version).status_code == 200
    path = f"/api/v1/kg/ontologies/datasets/{dataset.id}/documents/{doc.id}/graph"
    view = client.get(path).json()
    assert view["chunk"]["chunk_id"] == str(first.id)
    with Session(db.get_bind()) as writer:
        source = writer.get(DocumentChunk, first.id)
        if mutation == "page":
            source.page_number = 3
        elif mutation == "position":
            source.start_char, source.end_char = 14, 14 + len(source.content)
        elif mutation == "reprocessed":
            documents.invalidate_chunk_evidence(source)
        writer.commit()
    _prepare(db, doc, version, "approved", [first, second])
    target = second if mutation == "other_chunk" else first
    result = client.put(
        f"{path}/{target.id}",
        json={
            "version_id": str(version.id),
            "expected_revision": view["revision"],
            "graph": {"entities": [], "relations": []},
        },
    )
    assert result.status_code == (200 if mutation == "unchanged" else 409), result.text
    assert db.query(AuditLog).filter_by(action="kg.ontology.graph.correct").count() == int(mutation == "unchanged")


@pytest.mark.asyncio
@pytest.mark.parametrize("interruption", ["before_model", "during_model", "next_source_unready", "none"])
async def test_binding_stops_work_when_a_user_activates_another_version(activation, monkeypatch, interruption):
    db, _, dataset, workspace = activation
    original = publish_version(db, workspace, expected_revision=1, account_id="reviewer")
    update_draft(db, workspace, OntologyDefinition.model_validate(workspace.draft), expected_revision=1)
    target = publish_version(db, workspace, expected_revision=2, account_id="reviewer")
    docs = [_document(db, dataset) for _ in range(2)]
    for doc in docs:
        _prepare(db, doc, original, "approved", [_chunk(db, doc, 0, "approved")])
    request = binding_jobs.BindingTarget(dataset.tenant_id, "reviewer", workspace.id, target.id, dataset.id)
    job, _, previous = binding_jobs.start_binding(db, request)
    assert previous is None
    calls = []

    def activate_original():
        with Session(db.get_bind()) as writer:
            switch_dataset_version(
                writer,
                writer.get(Dataset, dataset.id),
                workspace,
                original,
                account_id="reviewer",
            )

    class Model:
        async def aclose(self):
            pass

    async def create():
        return Model()

    async def extract(_definition, chunks, *, llm_client):
        calls.append(chunks[0].document_id)
        if len(calls) == 1:
            if interruption == "during_model":
                activate_original()
            if interruption == "next_source_unready":
                with Session(db.get_bind()) as writer:
                    remaining = next(doc for doc in docs if doc.id != calls[0])
                    writer.get(Document, remaining.id).status = "processing"
                    writer.commit()
        return [ChunkPreview(document_id=c.document_id, chunk_id=c.id, page=None) for c in chunks]

    monkeypatch.setattr(binding_jobs, "create_llm_client", create)
    monkeypatch.setattr(binding_jobs, "preview_ontology_extraction", extract)
    if interruption == "before_model":
        activate_original()
    await binding_jobs.run_binding_job(db.get_bind(), request, job.id, previous)
    db.refresh(job)
    if interruption == "none":
        assert job.state == "succeeded" and job.prepared == 2 and len(calls) == 2
        assert active_version_id(db, dataset.tenant_id, dataset.id) == target.id
        return
    assert job.state == "failed"
    expected = 1 if interruption == "next_source_unready" else 0
    assert len(calls) == (0 if interruption == "before_model" else 1)
    assert job.prepared == expected
    assert db.query(EnterpriseOntologyDocument).filter_by(version_id=target.id).count() == expected
    assert active_version_id(db, dataset.tenant_id, dataset.id) == (None if expected else original.id)


@pytest.mark.skipif(os.getenv("RAGVIA_ONTOLOGY_POSTGRES") != "1", reason="Needs isolated local PostgreSQL")
@pytest.mark.asyncio
async def test_postgres_reactivation_during_extraction_invalidates_the_old_attempt(monkeypatch, record_property):
    from scripts.perf.pstack_ontology_chain_bench import ACTOR, TENANT
    from scripts.perf.pstack_ontology_evidence_bench import DATASET, POLICY, VERSION, WORKSPACE, seed
    from scripts.perf.pstack_wave5_bench import isolated_database

    with isolated_database("ragvia-local-preview-postgres-recovery", 55590) as (engine, cleanup):
        seed(engine, 2)
        EnterpriseOntologyBindingJob.__table__.create(engine)
        with Session(engine, expire_on_commit=False) as db:
            workspace = db.get(EnterpriseOntology, WORKSPACE)
            update_draft(db, workspace, OntologyDefinition.model_validate(workspace.draft), expected_revision=1)
            target = publish_version(db, workspace, expected_revision=2, account_id=ACTOR)
            source = db.get(Document, POLICY)
            source.status = "processing"
            for flag, expected in [(False, 1), ("false", 1), (1, 1), ("true", 2), (True, 2)]:
                source.doc_metadata = {**source.doc_metadata, "active_pipeline_ready": flag}
                db.commit()
                assert documents.dataset_evidence_coverage(
                    db, tenant_id=TENANT, dataset_id=DATASET, version_id=VERSION
                ) == (2, expected)
            request = binding_jobs.BindingTarget(TENANT, ACTOR, WORKSPACE, target.id, DATASET)
            job, started, previous = binding_jobs.start_binding(db, request)
            assert started and previous[0] == VERSION
        calls = []

        class Model:
            async def aclose(self):
                pass

        async def create():
            return Model()

        async def extract(_definition, chunks, *, llm_client):
            calls.append(chunks[0].document_id)
            assert engine.pool.checkedout() == 0
            with Session(engine) as writer:
                switch_dataset_version(
                    writer,
                    writer.get(Dataset, DATASET),
                    writer.get(EnterpriseOntology, WORKSPACE),
                    writer.get(EnterpriseOntologyVersion, VERSION),
                    account_id=ACTOR,
                )
            return [ChunkPreview(document_id=c.document_id, chunk_id=c.id, page=c.page_number) for c in chunks]

        monkeypatch.setattr(binding_jobs, "create_llm_client", create)
        monkeypatch.setattr(binding_jobs, "preview_ontology_extraction", extract)
        await binding_jobs.run_binding_job(engine, request, job.id, previous)
        with Session(engine) as db:
            receipt = binding_jobs.read_binding_job(db, request, job.id)
            record_property("model_calls_total", len(calls))
            record_property("persisted_after_reactivation", receipt.prepared)
            assert (receipt.state, receipt.prepared, len(calls)) == ("failed", 0, 1)
            assert db.query(EnterpriseOntologyDocument).filter_by(version_id=target.id).count() == 0
            assert active_version_id(db, TENANT, DATASET) == VERSION
        assert engine.pool.checkedout() == 0
    assert cleanup["dropped"] and cleanup["remaining"] == 0
