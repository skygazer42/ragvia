"""Opt-in checks against a disposable database in the existing local PostgreSQL container."""

import asyncio
import os
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from threading import Barrier

import pytest
from sqlalchemy import event, update
from sqlalchemy.orm import Session

from app.api.v1.knowledge_graph import enterprise_ontology as routes
from app.models.datasets.access import DatasetPermissionEnum
from app.models.datasets.records import Dataset
from app.models.documents.records import Document, DocumentChunk
from app.models.knowledge_graph.enterprise_ontology import (
    EnterpriseOntologyBindingJob,
    EnterpriseOntologyDataset,
    EnterpriseOntologyDocument,
    EnterpriseOntologyVersion,
)
from app.rag.kg.enterprise_ontology import binding_jobs, consumption
from app.rag.kg.enterprise_ontology.definition import OntologyDefinition
from app.rag.kg.enterprise_ontology.documents import content_hash, iter_readable_evidence
from app.rag.kg.enterprise_ontology.preview import ChunkPreview, chunk_source_hash
from scripts.perf.pstack_ontology_chain_bench import ACTOR, TENANT
from scripts.perf.pstack_ontology_evidence_bench import CHUNK, DATASET, OBSERVED, POLICY, VERSION, WORKSPACE, seed
from scripts.perf.pstack_wave5_bench import isolated_database

pytestmark = pytest.mark.skipif(
    os.environ.get("RAGVIA_ONTOLOGY_POSTGRES") != "1",
    reason="Set RAGVIA_ONTOLOGY_POSTGRES=1 for the disposable PostgreSQL checks",
)


@pytest.fixture
def pg_engine():
    with isolated_database("ragvia-local-preview-postgres-recovery", 55590) as (engine, cleanup):
        seed(engine, 521)
        EnterpriseOntologyBindingJob.__table__.create(engine)
        yield engine
        assert engine.pool.checkedout() == 0
    assert cleanup["dropped"] and cleanup["remaining"] == 0


def test_streaming_citations_reach_the_second_page_and_refresh_sources(pg_engine):
    with Session(pg_engine, expire_on_commit=False) as db:
        documents = iter_readable_evidence(
            db, tenant_id=TENANT, account_id=ACTOR, dataset_ids=[DATASET], version_id=VERSION, document_ids=None
        )
        assert len({item.document.id for item in documents}) == 521
        definition = OntologyDefinition.model_validate(db.get(EnterpriseOntologyVersion, VERSION).definition)
        request = consumption.OntologyQuestion(question="核对设备 E-102 依据", dataset_ids=[DATASET])
        plan = consumption.QuestionPlan(object_type="equipment", business_key="E-102", include_documents=True)

        def read():
            citations, errors = consumption.read_ontology_citations(
                db,
                tenant_id=TENANT,
                account_id=ACTOR,
                version_id=VERSION,
                request=request,
                plan=plan,
                definition=definition,
                observed_at=OBSERVED,
            )
            assert not errors
            return [cite.chunk_id for cite in citations]

        assert read() == [CHUNK]
        with Session(pg_engine) as writer:
            writer.get(Document, POLICY).disabled_at = datetime.now(UTC)
            writer.commit()
        assert read() == []


def test_ask_releases_connection_for_planning_and_rechecks_read_scope(pg_engine, monkeypatch):
    checked_out = []

    class Planner:
        async def chat_with_schema(self, *_args, **_kwargs):
            checked_out.append(pg_engine.pool.checkedout())
            with Session(pg_engine) as writer:
                writer.get(Dataset, DATASET).permission = DatasetPermissionEnum.ONLY_ME
                writer.commit()
            return {"object_type": "equipment", "business_key": "E-102", "include_documents": True}

        async def aclose(self):
            checked_out.append(pg_engine.pool.checkedout())

    async def create_client():
        checked_out.append(pg_engine.pool.checkedout())
        return Planner()

    monkeypatch.setattr(routes, "create_llm_client", create_client)
    with Session(pg_engine, expire_on_commit=False) as db:
        request = consumption.OntologyQuestion(question="请核实设备 E-102 的原文。", observed_at=OBSERVED)
        answer = asyncio.run(routes.ask_dataset_ontology_route(DATASET, request, db, TENANT, ACTOR))
        assert answer.citations == [] and "知识库不可读" in answer.unavailable
        assert checked_out == [0, 0, 0]


@pytest.mark.parametrize("scoped", [False, True])
def test_sparse_object_reads_keep_manual_corrections_and_skip_unrelated_chunks(pg_engine, scoped):
    with Session(pg_engine) as db:
        row = db.get(EnterpriseOntologyDocument, (VERSION, POLICY, "legacy"))
        [record] = row.chunks
        manual = {
            "entities": record["entities"],
            "relations": [],
            "edited_by": ACTOR,
            "edited_at": OBSERVED.isoformat(),
            "content_hash": content_hash(db.get(DocumentChunk, CHUNK).content),
        }
        row.chunks = [{**record, "entities": [], "manual_graph": manual}]
        db.commit()
        definition = OntologyDefinition.model_validate(db.get(EnterpriseOntologyVersion, VERSION).definition)
        selection = [POLICY, *[item.id for item in db.query(Document.id).filter(Document.id != POLICY).limit(250)]]
        request = consumption.OntologyQuestion(
            question="查设备 E-102", dataset_ids=[DATASET], document_ids=selection if scoped else None
        )
        queries = []

        def count(_conn, _cursor, statement, *_args):
            if statement.lstrip().startswith("SELECT document_chunks.id") and "FROM document_chunks" in statement:
                queries.append(statement)

        event.listen(pg_engine, "before_cursor_execute", count)
        try:
            citations, errors = consumption.read_ontology_citations(
                db,
                tenant_id=TENANT,
                account_id=ACTOR,
                version_id=VERSION,
                request=request,
                plan=consumption.QuestionPlan(object_type="equipment", business_key="E-102", include_documents=True),
                definition=definition,
                observed_at=OBSERVED,
            )
        finally:
            event.remove(pg_engine, "before_cursor_execute", count)
        assert not errors
        assert [item.chunk_id for item in citations] == [CHUNK]
        assert len(queries) == 1


def test_unscoped_lookup_does_not_read_every_device_payload(pg_engine):
    with Session(pg_engine, expire_on_commit=False) as db:
        definition = OntologyDefinition.model_validate(db.get(EnterpriseOntologyVersion, VERSION).definition)
        scope = dict(
            tenant_id=TENANT, account_id=ACTOR, version_id=VERSION, definition=definition, observed_at=OBSERVED
        )
        for row in db.query(EnterpriseOntologyDocument).filter(EnterpriseOntologyDocument.document_id != POLICY):
            [payload] = row.chunks
            quote = "巡检已记录，状态正常。"
            row.chunks = [
                {
                    **payload,
                    "entities": [
                        {
                            "id": "other",
                            "name": "巡检",
                            "object_type": "equipment",
                            "evidence": {"quote": quote, "start_char": 0, "end_char": len(quote), "source": "quote"},
                        }
                    ],
                }
            ]
        db.commit()
        neighbor = db.query(DocumentChunk).filter(DocumentChunk.id != CHUNK).first()
        neighbor.content = "设备 E-1024 和 E-0102 不属于该计划。"
        db.commit()
        db.expunge(neighbor)

        def read(key):
            citations, errors = consumption.read_ontology_citations(
                db,
                **scope,
                request=consumption.OntologyQuestion(question=f"查询 {key}", dataset_ids=[DATASET]),
                plan=consumption.QuestionPlan(object_type="equipment", business_key=key, include_documents=True),
            )
            assert errors == []
            return [c.chunk_id for c in citations]

        loaded = []

        def track(_session, instance):
            if isinstance(instance, DocumentChunk):
                loaded.append(instance.id)

        event.listen(db, "loaded_as_persistent", track)
        try:
            assert read("e-102") == [CHUNK]
            assert loaded == [CHUNK]
            loaded.clear()
            assert read("E-991122") == []
            assert loaded == []
            assert read("E-10") == []
            assert read("102") == []
            db.execute(
                update(DocumentChunk).where(DocumentChunk.id == CHUNK).values(content="设备 E-102，内容已更新。")
            )
            db.commit()
            assert read("E-102") == []
        finally:
            event.remove(db, "loaded_as_persistent", track)


def test_concurrent_binding_claims_and_source_change_during_extraction(pg_engine, monkeypatch):
    target = binding_jobs.BindingTarget(TENANT, ACTOR, WORKSPACE, VERSION, DATASET)
    with Session(pg_engine) as writer:
        writer.get(DocumentChunk, CHUNK).content = "新版本的维保说明"
        original = writer.get(EnterpriseOntologyDocument, (VERSION, POLICY, "legacy")).chunks
        activation_time = writer.get(EnterpriseOntologyDataset, DATASET).updated_at
        writer.commit()

    start = Barrier(6, timeout=20)

    def claim(_index):
        with Session(pg_engine, expire_on_commit=False) as db:
            start.wait()
            job, launch, previous = binding_jobs.start_binding(db, target)
            return job.id, launch, previous

    with ThreadPoolExecutor(max_workers=start.parties) as pool:
        claims = list(pool.map(claim, range(start.parties)))
    assert len({job_id for job_id, _, _ in claims}) == 1
    [(job_id, _, previous)] = [item for item in claims if item[1]]
    assert previous == (VERSION, activation_time)
    events = []

    class Model:
        async def aclose(self):
            events.append("closed")

    async def create_client():
        return Model()

    async def extract(_definition, chunks, *, llm_client):
        assert pg_engine.pool.checkedout() == 0
        [chunk] = chunks
        assert chunk.id == CHUNK
        events.append("extracted")
        with Session(pg_engine) as writer:
            writer.get(Document, POLICY).publication_status = "draft"
            writer.commit()
        return [
            ChunkPreview(
                document_id=POLICY,
                chunk_id=CHUNK,
                page=chunk.page_number,
                source_hash=chunk_source_hash(chunk),
                extracted_at=datetime.now(UTC),
            )
        ]

    monkeypatch.setattr(binding_jobs, "create_llm_client", create_client)
    monkeypatch.setattr(binding_jobs, "preview_ontology_extraction", extract)
    asyncio.run(binding_jobs.run_binding_job(pg_engine, target, job_id, previous))
    assert events == ["extracted", "closed"]
    with Session(pg_engine) as db:
        receipt = binding_jobs.read_binding_job(db, target, job_id)
        assert (receipt.state, receipt.prepared, receipt.reused, receipt.total) == ("failed", 520, 520, 521)
        assert db.get(EnterpriseOntologyDocument, (VERSION, POLICY, "legacy")).chunks == original
        assert db.get(EnterpriseOntologyDataset, DATASET).updated_at == activation_time


def test_synchronous_binding_releases_the_pool_while_awaiting_the_model(pg_engine, monkeypatch):
    with Session(pg_engine) as writer:
        writer.get(DocumentChunk, CHUNK).content = "更新后的周期"
        writer.commit()
    held = []

    class Client:
        async def aclose(self):
            pass

    async def create_client():
        held.append(pg_engine.pool.checkedout())
        return Client()

    async def extract(_definition, chunks, *, llm_client):
        [chunk] = chunks
        held.append(pg_engine.pool.checkedout())
        return [
            ChunkPreview(
                document_id=POLICY,
                chunk_id=chunk.id,
                page=chunk.page_number,
                extracted_at=datetime.now(UTC),
                source_hash=chunk_source_hash(chunk),
            )
        ]

    monkeypatch.setattr(binding_jobs, "create_llm_client", create_client)
    monkeypatch.setattr(binding_jobs, "preview_ontology_extraction", extract)
    with Session(pg_engine, expire_on_commit=False) as db:
        result = asyncio.run(routes.bind_dataset_route(WORKSPACE, VERSION, DATASET, db, TENANT, ACTOR))
    assert (result.newly_prepared_count, result.already_prepared_count) == (1, 520)
    assert result.prepared_document_count == 521
    assert held == [0, 0]
