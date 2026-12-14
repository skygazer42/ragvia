"""Dataset binding must survive a disconnected browser and preserve the previous version."""

import asyncio
from datetime import UTC, datetime, timedelta
from uuid import uuid4

import pytest
from fastapi import BackgroundTasks
from sqlalchemy.orm import Session

from app.models.datasets.records import Dataset
from app.models.documents.records import Document
from app.models.identity.workspaces import TenantMember
from app.models.knowledge_graph.enterprise_ontology import EnterpriseOntologyBindingJob, EnterpriseOntologyDocument
from app.rag.kg.enterprise_ontology import binding_jobs
from app.rag.kg.enterprise_ontology.definition import DocumentMetadataField
from app.rag.kg.enterprise_ontology.documents import ManualGraph, content_hash, save_document_evidence, stored_previews
from app.rag.kg.enterprise_ontology.metadata import document_metadata_candidate
from app.rag.kg.enterprise_ontology.preview import ChunkPreview, chunk_source_hash
from app.rag.kg.enterprise_ontology.versions import publish_version
from app.rag.kg.extraction.evidence import EvidenceSpan
from tests.test_enterprise_ontology_activation import _active_url, _chunk, _document
from tests.test_enterprise_ontology_activation import activation as activation


def test_binding_start_returns_before_work_and_duplicate_clicks_reattach(activation, monkeypatch):
    db, client, dataset, workspace = activation
    version = publish_version(db, workspace, expected_revision=1, account_id="reviewer")
    url = f"/api/v1/kg/ontologies/{workspace.id}/versions/{version.id}/datasets/{dataset.id}/bind-jobs"
    scheduled = []
    monkeypatch.setattr(BackgroundTasks, "add_task", lambda self, *args: scheduled.append(args))
    response = client.post(url)
    assert response.status_code == 202, response.text
    job = response.json()
    assert job["state"] == "running"
    assert client.get(_active_url(dataset)).json()["version_id"] is None
    assert client.post(url).json()["id"] == job["id"]
    assert len(scheduled) == 1
    sync = client.post(url.removesuffix("-jobs"))
    assert sync.status_code == 409
    assert client.get(_active_url(dataset)).json()["version_id"] is None
    assert client.get(url + "/" + job["id"]).json()["state"] == "running"
    assert client.get(url + "/" + str(uuid4())).status_code == 404


def test_retry_prepares_only_unfinished_documents(activation, monkeypatch):
    db, client, dataset, workspace = activation
    version = publish_version(db, workspace, expected_revision=1, account_id="reviewer")
    url = f"/api/v1/kg/ontologies/{workspace.id}/versions/{version.id}/datasets/{dataset.id}/bind-jobs"
    for _ in range(2):
        _chunk(db, _document(db, dataset), 0, "approved")
    db.commit()
    seen = []

    class Model:
        async def aclose(self):
            pass

    async def create_client():
        return Model()

    async def extract(definition, chunks, *, llm_client):
        seen.append(chunks[0].document_id)
        if len(seen) == 2:
            raise ValueError("bad response")
        return [ChunkPreview(document_id=c.document_id, chunk_id=c.id, page=None) for c in chunks]

    monkeypatch.setattr(binding_jobs, "create_llm_client", create_client)
    monkeypatch.setattr(binding_jobs, "preview_ontology_extraction", extract)
    first = client.post(url).json()
    failed = client.get(url + "/" + first["id"]).json()
    assert (failed["state"], failed["total"], failed["prepared"]) == ("failed", 2, 1)
    assert client.get(_active_url(dataset)).json()["version_id"] is None
    second = client.post(url).json()
    done = client.get(url + "/" + second["id"]).json()
    assert (done["state"], done["prepared"], done["reused"]) == ("succeeded", 2, 1)
    assert seen[0] != seen[1] == seen[2]
    assert client.get(_active_url(dataset)).json()["version_id"] == str(version.id)


def test_revoked_publisher_cannot_activate_pending_job(activation):
    db, client, dataset, workspace = activation
    version = publish_version(db, workspace, expected_revision=1, account_id="reviewer")
    target = binding_jobs.BindingTarget(dataset.tenant_id, "reviewer", workspace.id, version.id, dataset.id)
    job, _, previous = binding_jobs.start_binding(db, target)
    db.query(TenantMember).filter_by(user_id="reviewer").update({"role": "normal"})
    db.commit()
    asyncio.run(binding_jobs.run_binding_job(db.get_bind(), target, job.id, previous))
    db.refresh(job)
    assert job.state == "failed"
    assert client.get(_active_url(dataset)).json()["version_id"] is None


def test_expired_worker_must_not_revive_a_job_after_clients_saw_a_conflict(activation):
    db, client, dataset, workspace = activation
    version = publish_version(db, workspace, expected_revision=1, account_id="reviewer")
    target = binding_jobs.BindingTarget(dataset.tenant_id, "reviewer", workspace.id, version.id, dataset.id)
    job, _, previous = binding_jobs.start_binding(db, target)
    job.updated_at = datetime.now(UTC) - timedelta(hours=1)
    db.commit()
    url = f"/api/v1/kg/ontologies/{workspace.id}/versions/{version.id}/datasets/{dataset.id}/bind-jobs/{job.id}"
    assert client.get(url).status_code == 409
    asyncio.run(binding_jobs.run_binding_job(db.get_bind(), target, job.id, previous))
    assert client.get(_active_url(dataset)).json()["version_id"] is None


def test_replayed_completion_never_reactivates_a_cleared_binding(activation):
    db, client, dataset, workspace = activation
    version = publish_version(db, workspace, expected_revision=1, account_id="reviewer")
    target = binding_jobs.BindingTarget(dataset.tenant_id, "reviewer", workspace.id, version.id, dataset.id)
    job, _, previous = binding_jobs.start_binding(db, target)
    asyncio.run(binding_jobs.run_binding_job(db.get_bind(), target, job.id, previous))
    assert client.get(_active_url(dataset)).json()["version_id"] == str(version.id)
    assert client.delete(_active_url(dataset)).status_code == 200
    asyncio.run(binding_jobs.run_binding_job(db.get_bind(), target, job.id, previous))
    assert client.get(_active_url(dataset)).json()["version_id"] is None
    db.refresh(job)
    assert job.state == "succeeded"


@pytest.mark.parametrize("failure", ["cancel", "invalid"])
def test_interrupted_synchronous_bind_releases_its_claim_before_retry(activation, monkeypatch, failure):
    db, client, dataset, workspace = activation
    version = publish_version(db, workspace, expected_revision=1, account_id="reviewer")
    document = _document(db, dataset)
    _chunk(db, document, 0, "approved")
    db.commit()
    target = binding_jobs.BindingTarget(dataset.tenant_id, "reviewer", workspace.id, version.id, dataset.id)
    closed = []

    class Model:
        async def aclose(self):
            closed.append(True)

    async def create_client():
        return Model()

    async def extract(_definition, chunks, *, llm_client):
        if failure == "cancel":
            raise asyncio.CancelledError
        raise ValueError("invalid model result")

    monkeypatch.setattr(binding_jobs, "create_llm_client", create_client)
    monkeypatch.setattr(binding_jobs, "preview_ontology_extraction", extract)
    if failure == "cancel":
        with pytest.raises(asyncio.CancelledError):
            asyncio.run(binding_jobs.bind_dataset(db, target))
    else:
        url = f"/api/v1/kg/ontologies/{workspace.id}/versions/{version.id}/datasets/{dataset.id}/bind"
        assert client.post(url).status_code == 502
    assert closed == [True]
    assert client.get(_active_url(dataset)).json()["version_id"] is None
    receipt = db.get(EnterpriseOntologyBindingJob, dataset.id, populate_existing=True)
    assert receipt.state == "failed" and receipt.prepared == 0
    failed_id = receipt.id
    retry, launch, _ = binding_jobs.start_binding(db, target)
    assert launch and retry.id != failed_id


@pytest.mark.parametrize("interruption", ["expired", "unbound"])
def test_interrupted_extraction_cannot_save_or_activate(activation, monkeypatch, interruption):
    db, client, dataset, workspace = activation
    version = publish_version(db, workspace, expected_revision=1, account_id="reviewer")
    _chunk(db, _document(db, dataset), 0, "approved")
    db.commit()
    target = binding_jobs.BindingTarget(dataset.tenant_id, "reviewer", workspace.id, version.id, dataset.id)
    job, _, previous = binding_jobs.start_binding(db, target)

    class Client:
        async def aclose(self):
            pass

    async def create_client():
        return Client()

    async def delayed_extract(definition, chunks, *, llm_client):
        if interruption == "unbound":
            assert client.delete(_active_url(dataset)).status_code == 200
        else:
            job.updated_at = datetime.now(UTC) - timedelta(hours=1)
            db.commit()
        return [ChunkPreview(document_id=c.document_id, chunk_id=c.id, page=None) for c in chunks]

    monkeypatch.setattr(binding_jobs, "create_llm_client", create_client)
    monkeypatch.setattr(binding_jobs, "preview_ontology_extraction", delayed_extract)
    asyncio.run(binding_jobs.run_binding_job(db.get_bind(), target, job.id, previous))
    assert db.query(EnterpriseOntologyDocument).count() == 0
    assert client.get(_active_url(dataset)).json()["version_id"] is None
    if interruption == "unbound":
        db.refresh(job)
        assert job.state == "failed" and job.prepared == 0


@pytest.mark.parametrize("endpoint", ["bind", "bind-jobs"])
@pytest.mark.parametrize("change", ["disabled", "archived", "moved", "pipeline", "unpublished", "access"])
def test_binding_rechecks_source_after_model_returns(activation, monkeypatch, change, endpoint):
    db, client, dataset, workspace = activation
    version = publish_version(db, workspace, expected_revision=1, account_id="reviewer")
    document = _document(db, dataset)
    _chunk(db, document, 0, "approved")
    db.commit()
    url = f"/api/v1/kg/ontologies/{workspace.id}/versions/{version.id}/datasets/{dataset.id}/{endpoint}"

    class Model:
        async def aclose(self):
            pass

    async def create_client():
        return Model()

    async def extract(definition, chunks, *, llm_client):
        with Session(db.get_bind()) as writer:
            current = writer.get(Document, document.id)
            if change == "moved":
                new = Dataset(tenant_id=dataset.tenant_id, owner_id="reviewer", name="destination")
                writer.add(new)
                writer.flush()
                current.dataset_id = new.id
            elif change == "pipeline":
                current.doc_metadata = {"active_pipeline_hash": "replacement"}
            elif change == "unpublished":
                current.publication_status = "draft"
            elif change == "access":
                current.access_mode, current.owner_id = "only_me", "other"
            else:
                setattr(current, change + "_at", datetime.now(UTC))
            writer.commit()
        return [
            ChunkPreview(document_id=c.document_id, chunk_id=c.id, page=c.page_number, source_hash=chunk_source_hash(c))
            for c in chunks
        ]

    monkeypatch.setattr(binding_jobs, "create_llm_client", create_client)
    monkeypatch.setattr(binding_jobs, "preview_ontology_extraction", extract)
    response = client.post(url)
    assert db.query(EnterpriseOntologyDocument).count() == 0
    if endpoint == "bind-jobs":
        assert response.status_code == 202
        job = client.get(url + "/" + response.json()["id"]).json()
        assert (job["state"], job["prepared"]) == ("failed", 0)
    else:
        assert response.status_code == (403 if change == "access" else 409)
    assert client.get(_active_url(dataset)).json()["version_id"] is None


@pytest.mark.parametrize("endpoint", ["bind", "bind-jobs"])
def test_binding_only_reextracts_changed_chunks_and_keeps_order(activation, monkeypatch, endpoint):
    db, client, dataset, workspace = activation
    version = publish_version(db, workspace, expected_revision=1, account_id="reviewer")
    document = _document(db, dataset)
    chunks = [_chunk(db, document, i, "approved") for i in range(1024)]
    db.flush()
    initial_time = datetime(2026, 1, 1, tzinfo=UTC)
    previews = [
        ChunkPreview(
            document_id=c.document_id,
            chunk_id=c.id,
            page=c.page_number,
            source_hash=chunk_source_hash(c),
            extracted_at=initial_time,
        )
        for c in chunks
    ]
    row = save_document_evidence(
        db,
        tenant_id=dataset.tenant_id,
        document=document,
        version_id=version.id,
        pipeline_hash="approved",
        previews=previews,
    )
    reviewed = stored_previews(row)[0]
    first_text = chunks[0].content
    reviewed.manual_graph = ManualGraph(
        content_hash=content_hash(first_text), edited_by="reviewer", edited_at=initial_time, entities=[], relations=[]
    )
    confirmation = document_metadata_candidate(
        DocumentMetadataField(type="string", method="manual"),
        field="reference",
        chunk_id=chunks[0].id,
        page=None,
        raw=first_text,
        evidence=EvidenceSpan(quote=first_text, start_char=0, end_char=len(first_text), source="quote"),
    )
    confirmation.confirmed_by, confirmation.confirmed_at = "reviewer", initial_time
    reviewed.metadata_candidates = [confirmation]
    row.chunks = [reviewed.model_dump(mode="json"), *row.chunks[1:]]
    before = row.chunks
    chunks[13].content = "修订后的时限为 24 小时。"
    db.commit()
    seen = []

    class Model:
        async def aclose(self):
            pass

    async def create_client():
        return Model()

    async def extract(definition, selected, *, llm_client):
        seen.extend(c.id for c in selected)
        return [
            ChunkPreview(
                document_id=c.document_id,
                chunk_id=c.id,
                page=c.page_number,
                source_hash=chunk_source_hash(c),
                extracted_at=datetime.now(UTC),
            )
            for c in selected
        ]

    monkeypatch.setattr(binding_jobs, "create_llm_client", create_client)
    monkeypatch.setattr(binding_jobs, "preview_ontology_extraction", extract)
    url = f"/api/v1/kg/ontologies/{workspace.id}/versions/{version.id}/datasets/{dataset.id}/{endpoint}"
    response = client.post(url)
    assert response.is_success, response.text
    assert len(seen) == 1
    assert seen == [chunks[13].id]
    db.refresh(row)
    assert [item["chunk_id"] for item in row.chunks] == [str(chunk.id) for chunk in chunks]
    assert row.chunks[13]["source_hash"] == chunk_source_hash(chunks[13])
    assert all(item == before[i] for i, item in enumerate(row.chunks) if i != 13)
    assert client.get(_active_url(dataset)).json()["version_id"] == str(version.id)
    assert client.post(url).is_success
    assert seen == [chunks[13].id]
