"""Wave 4 behavior/query bounds; Docker-backed checks require explicit opt-in."""

import asyncio
import json
import os
import subprocess
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from pathlib import Path

import httpx
import pytest
from fastapi import FastAPI, HTTPException
from langgraph.checkpoint.base import empty_checkpoint
from sqlalchemy import create_engine, event
from sqlalchemy.orm import Session

from scripts.perf.pstack_wave4_bench import (
    ACTOR,
    DATASET,
    OTHER_DATASET,
    OTHER_TENANT,
    SOURCE,
    TARGET,
    TENANT,
    VERSION,
    fixture_id,
    prepare_database,
)


@pytest.fixture
def database():
    engine = create_engine("sqlite://")
    fixture = prepare_database(engine, documents=12, graph_rows=64)
    try:
        with Session(engine) as db:
            yield db, fixture
    finally:
        engine.dispose()


def select_counter(db):
    statements = []
    event.listen(db.bind, "before_cursor_execute",
                 lambda _c, _cu, sql, *_args: statements.append(sql))
    return statements


def test_ontology_coverage_batches_selected_versions_and_ignores_disabled_historical_chunks(database):
    from app.rag.kg.enterprise_ontology.documents import dataset_evidence_coverage

    db, _ = database
    statements = select_counter(db)
    assert dataset_evidence_coverage(db, tenant_id=TENANT, dataset_id=DATASET, version_id=VERSION) == (12, 6)
    assert sum(sql.startswith("SELECT") for sql in statements) <= 3


def test_ontology_preparation_keeps_acl_order_and_bounded_queries(database):
    from app.models.documents.records import Document
    from app.rag.kg.enterprise_ontology.documents import list_unprepared_dataset_documents

    db, _ = database
    private = db.get(Document, fixture_id(1001))
    private.access_mode, private.owner_id = "only_me", "another-reader"
    unknown = db.get(Document, fixture_id(1003))
    unknown.access_mode = "unknown-mode"
    db.flush()
    statements = select_counter(db)
    pending, prepared = list_unprepared_dataset_documents(
        db, tenant_id=TENANT, dataset_id=DATASET, version_id=VERSION, account_id=ACTOR)
    assert prepared == 6
    assert [doc.id for doc, _, _ in pending] == [fixture_id(1000 + index) for index in (5, 7, 9, 11)]
    assert all([chunk.chunk_index for chunk in chunks] == [0, 1, 2, 3] for _, _, chunks in pending)
    assert sum(sql.startswith("SELECT") for sql in statements) <= 10
    with pytest.raises(HTTPException) as denied:
        list_unprepared_dataset_documents(
            db, tenant_id=TENANT, dataset_id=DATASET, version_id=VERSION, account_id="not-a-member")
    assert denied.value.status_code == 403


@pytest.mark.parametrize("changed_scope", ["tenant", "dataset", "preview_document", "version", "pipeline"])
def test_ontology_coverage_does_not_reuse_out_of_scope_or_stale_evidence(database, changed_scope):
    from app.models.documents.records import Document
    from app.models.knowledge_graph.enterprise_ontology import EnterpriseOntologyDocument
    from app.rag.kg.enterprise_ontology.documents import dataset_evidence_coverage

    db, _ = database
    evidence = db.get(EnterpriseOntologyDocument, (VERSION, fixture_id(1000), "v1"))
    if changed_scope == "tenant":
        evidence.tenant_id = OTHER_TENANT
    elif changed_scope == "dataset":
        evidence.dataset_id = OTHER_DATASET
    elif changed_scope == "preview_document":
        evidence.chunks = [{**row, "document_id": str(fixture_id(9999))} for row in evidence.chunks]
    elif changed_scope == "version":
        evidence.version_id = fixture_id(9999)
    else:
        db.get(Document, fixture_id(1000)).doc_metadata = {"active_pipeline_hash": "replacement"}
    db.flush()
    assert dataset_evidence_coverage(db, tenant_id=TENANT, dataset_id=DATASET, version_id=VERSION) == (12, 5)


def test_ontology_lifecycle_empty_scope_no_version_and_rollback(database):
    from app.models.documents.records import Document
    from app.rag.kg.enterprise_ontology.documents import dataset_evidence_coverage, list_unprepared_dataset_documents

    db, _ = database
    db.get(Document, fixture_id(1000)).archived_at = datetime.now(UTC)
    db.get(Document, fixture_id(1002)).publication_status = "draft"
    db.get(Document, fixture_id(1004)).tenant_id = OTHER_TENANT
    db.get(Document, fixture_id(1004)).dataset_id = OTHER_DATASET
    db.flush()
    assert dataset_evidence_coverage(db, tenant_id=TENANT, dataset_id=DATASET, version_id=VERSION) == (9, 3)
    assert dataset_evidence_coverage(db, tenant_id=TENANT, dataset_id=DATASET, version_id=None) == (9, 0)
    assert dataset_evidence_coverage(db, tenant_id=TENANT, dataset_id=OTHER_DATASET, version_id=VERSION) == (0, 0)
    assert list_unprepared_dataset_documents(
        db, tenant_id=TENANT, dataset_id=OTHER_DATASET, version_id=VERSION) == ([], 0)
    db.rollback()
    assert dataset_evidence_coverage(db, tenant_id=TENANT, dataset_id=DATASET, version_id=VERSION) == (12, 6)


def test_ontology_coverage_ignores_malformed_historical_evidence_but_surfaces_current_corruption(database):
    from pydantic import ValidationError

    from app.models.knowledge_graph.enterprise_ontology import EnterpriseOntologyDocument
    from app.rag.kg.enterprise_ontology.documents import dataset_evidence_coverage

    db, _ = database
    db.add(EnterpriseOntologyDocument(tenant_id=TENANT, dataset_id=DATASET, version_id=VERSION,
                                      document_id=fixture_id(1000), pipeline_hash="historical", chunks=[{}]))
    db.flush()
    assert dataset_evidence_coverage(db, tenant_id=TENANT, dataset_id=DATASET, version_id=VERSION) == (12, 6)
    db.get(EnterpriseOntologyDocument, (VERSION, fixture_id(1000), "v1")).chunks = [{}]
    db.flush()
    with pytest.raises(ValidationError):
        dataset_evidence_coverage(db, tenant_id=TENANT, dataset_id=DATASET, version_id=VERSION)


def test_ontology_coverage_propagates_database_failures(database, monkeypatch):
    from app.rag.kg.enterprise_ontology.documents import dataset_evidence_coverage

    db, _ = database

    def failed_read(*_args, **_kwargs):
        raise RuntimeError("fixture storage failure")

    monkeypatch.setattr(db, "execute", failed_read)
    with pytest.raises(RuntimeError, match="fixture storage failure"):
        dataset_evidence_coverage(db, tenant_id=TENANT, dataset_id=DATASET, version_id=VERSION)


def test_ontology_status_route_keeps_real_jwt_membership_and_tenant_checks(tmp_path, monkeypatch):
    from app.api.v1.knowledge_graph.enterprise_ontology import router
    from app.infrastructure.config import settings
    from app.infrastructure.database.connection import get_db
    from app.infrastructure.security.jwt_tokens import create_access_token

    monkeypatch.setattr(settings, "AUTH_MODE", "jwt")
    engine = create_engine("sqlite:///" + str(tmp_path / "jwt.sqlite"))
    prepare_database(engine, documents=12, graph_rows=9)
    application = FastAPI()
    application.include_router(router, prefix="/ontologies")

    def request_session():
        with Session(engine) as db:
            yield db

    application.dependency_overrides[get_db] = request_session

    async def requests():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=application),
                                     base_url="http://asgi.local") as client:
            path = f"/ontologies/datasets/{DATASET}/active"
            assert (await client.get(path)).status_code == 401
            for account, tenant, expected in ((ACTOR, OTHER_TENANT, 404), ("not-a-member", TENANT, 403),
                                               (ACTOR, TENANT, 200)):
                token, _ = create_access_token(account, tenant_id=str(tenant))
                response = await client.get(path, headers={"Authorization": f"Bearer {token}",
                                                          "X-Tenant-ID": str(tenant)})
                assert response.status_code == expected
                if expected == 200:
                    assert response.json()["prepared_document_count"] == 6

    try:
        asyncio.run(requests())
    finally:
        engine.dispose()


def test_ontology_batches_large_scopes_without_changing_results():
    from app.rag.kg.enterprise_ontology.documents import dataset_evidence_coverage

    engine = create_engine("sqlite://")
    try:
        prepare_database(engine, documents=501, graph_rows=9)
        with Session(engine) as db:
            statements = select_counter(db)
            assert dataset_evidence_coverage(db, tenant_id=TENANT, dataset_id=DATASET,
                                             version_id=VERSION) == (501, 251)
            assert sum(sql.startswith("SELECT") for sql in statements) <= 5
    finally:
        engine.dispose()


@pytest.mark.parametrize("kind", ["merge", "split"])
def test_undo_selects_only_requested_rows_keeps_tenant_scope_and_rolls_back(database, kind):
    from app.api.v1.knowledge_graph.routes_support import undo
    from app.models.knowledge_graph.entities import KgEventEntity, KgRelation

    db, fixture = database
    loaded = Counter()
    event.listen(db, "loaded_as_persistent", lambda _db, row: loaded.update([type(row).__name__]))
    restored = undo._restore_updated_assocs(db, KgEventEntity, entity_id=SOURCE, assoc_ids=fixture["assoc_ids"])
    if kind == "merge":
        relations = undo._restore_updated_relations(
            db, KgRelation, tenant_id=TENANT, source_id=SOURCE, target_id=TARGET,
            relation_ids=fixture["relation_ids"])
    else:
        relations = undo._restore_split_relations(
            db, KgRelation, tenant_id=TENANT, original_id=SOURCE, new_id=TARGET,
            moved_relation_ids=fixture["relation_ids"])
    assert (restored, relations) == (8, 8)
    assert loaded["KgEventEntity"] == loaded["KgRelation"] == 8
    db.flush()
    foreign = db.get(KgRelation, fixture_id(200063))
    assert foreign.tenant_id == OTHER_TENANT and foreign.subject_entity_id == TARGET
    db.rollback()
    assert db.get(KgEventEntity, fixture_id(300000)).entity_id == TARGET
    assert db.get(KgRelation, fixture_id(200000)).subject_entity_id == TARGET


def test_undo_keeps_empty_malformed_and_noncanonical_payload_semantics(database):
    from app.api.v1.knowledge_graph.routes_support import undo
    from app.models.knowledge_graph.entities import KgEventEntity, KgRelation

    db, _ = database
    noncanonical = {"invalid", str(fixture_id(200000)).upper(), fixture_id(200001).hex}
    assert undo._restore_updated_relations(db, KgRelation, tenant_id=TENANT, source_id=SOURCE,
                                           target_id=TARGET, relation_ids=noncanonical) == 0
    assert undo._restore_updated_assocs(db, KgEventEntity, entity_id=SOURCE, assoc_ids={"invalid"}) == 0
    assert undo._restore_updated_assocs(db, KgEventEntity, entity_id=SOURCE, assoc_ids=set()) == 0
    assert undo._restore_split_relations(db, KgRelation, tenant_id=TENANT, original_id=SOURCE,
                                         new_id=TARGET, moved_relation_ids=set()) == 0


def test_undo_flush_failure_is_owned_by_the_callers_transaction(database):
    from app.api.v1.knowledge_graph.routes_support import undo
    from app.models.knowledge_graph.entities import KgRelation

    db, fixture = database
    assert undo._restore_updated_relations(db, KgRelation, tenant_id=TENANT, source_id=SOURCE,
                                           target_id=TARGET, relation_ids=fixture["relation_ids"]) == 8

    def failed_flush(*_args):
        raise RuntimeError("fixture write failure")

    event.listen(db, "before_flush", failed_flush)
    with pytest.raises(RuntimeError, match="fixture write failure"):
        db.flush()
    event.remove(db, "before_flush", failed_flush)
    db.rollback()
    assert db.get(KgRelation, fixture_id(200000)).subject_entity_id == TARGET


def checkpoint(saver, thread, namespace, identifier, metadata):
    value = dict(empty_checkpoint())
    value["id"] = identifier
    return saver.put({"configurable": {"thread_id": thread, "checkpoint_ns": namespace}}, value, metadata, {})


def test_checkpoint_history_loads_only_the_needed_rows_and_closes_cursor(tmp_path):
    from app.rag.runtime.checkpoints.sqlite import SqliteSaver

    saver = SqliteSaver(str(tmp_path / "history.sqlite"))
    try:
        for index in range(100):
            latest = checkpoint(saver, "reader", "primary", f"cp-{index:03}", {"index": index})
        saver.put_writes(latest, [("answer", "value")], task_id="task")
        queries = []
        saver._get_conn().set_trace_callback(queries.append)
        calls = []
        original = saver.serde.loads_typed

        def loaded(value):
            calls.append(value[0])
            return original(value)

        saver.serde.loads_typed = loaded
        result = list(saver.list({"configurable": {"thread_id": "reader", "checkpoint_ns": "primary"}}, limit=2))
        assert [row.metadata["index"] for row in result] == [99, 98]
        assert result[0].pending_writes == [("task", "answer", "value")]
        assert len(calls) == 5  # Two metadata/checkpoint pairs plus one pending write.
        history = [sql for sql in queries if "checkpoint_blob" in sql]
        assert len(history) == 1 and "LIMIT 2" in history[0]
        iterator = saver.list(latest)
        assert next(iterator).metadata["index"] == 99
        iterator.close()
        saver.delete_thread("reader")
        assert list(saver.list(latest)) == []
    finally:
        saver.close()


def test_checkpoint_history_observes_writes_committed_between_yields(tmp_path):
    from app.rag.runtime.checkpoints.sqlite import SqliteSaver

    saver = SqliteSaver(str(tmp_path / "concurrent.sqlite"))
    try:
        configs = [checkpoint(saver, "reader", "primary", f"cp-{index}", {}) for index in range(3)]
        history = saver.list({"configurable": {"thread_id": "reader", "checkpoint_ns": "primary"}}, limit=3)
        assert next(history).checkpoint["id"] == "cp-2"
        with ThreadPoolExecutor(max_workers=1) as pool:
            pool.submit(saver.put_writes, configs[1], [("answer", "committed later")], "task").result()
        middle = next(history)
        assert middle.checkpoint["id"] == "cp-1"
        assert middle.pending_writes == [("task", "answer", "committed later")]
        history.close()
    finally:
        saver.close()


@pytest.mark.parametrize("limit", [None, 1, 2, 0, -1])
def test_checkpoint_filters_before_id_namespace_and_global_limit_keep_order(tmp_path, limit):
    from app.rag.runtime.checkpoints.sqlite import SqliteSaver

    saver = SqliteSaver(str(tmp_path / "filters.sqlite"))
    try:
        for namespace in ("a", "b"):
            for index in range(5):
                checkpoint(saver, "reader", namespace, f"cp-{index}", {"keep": index % 2 == 0})
        checkpoint(saver, "foreign", "a", "cp-9", {"keep": True})
        config = {"configurable": {"thread_id": "reader"}}
        before = {"configurable": {"thread_id": "reader", "checkpoint_id": "cp-4"}}
        result = list(saver.list(config, filter={"keep": True}, before=before, limit=limit))
        expected = [("a", "cp-2"), ("a", "cp-0"), ("b", "cp-2"), ("b", "cp-0")]
        if limit is not None:
            expected = expected[:max(0, limit)]
        assert [(row.config["configurable"]["checkpoint_ns"], row.checkpoint["id"]) for row in result] == expected
        explicit = list(saver.list({"configurable": {"thread_id": "reader", "checkpoint_ns": "b",
                                                     "checkpoint_id": "cp-2"}}, before=before))
        assert [(row.checkpoint["id"], row.metadata["keep"]) for row in explicit] == [("cp-2", True)]
    finally:
        saver.close()


@pytest.mark.skipif(os.getenv("MIMIRQ_WAVE4_LIVE_TESTS") != "1", reason="Opt-in isolated local Docker probe")
def test_wave4_live_postgres_query_bounds_and_cleanup(tmp_path):
    root = Path(__file__).resolve().parents[1]
    target = tmp_path / "wave4.json"
    completed = subprocess.run([sys.executable, "-X", "utf8", str(root / "scripts/perf/pstack_wave4_bench.py"),
                                "--stack", "--documents", "16", "--graph-rows", "64", "--output", str(target)],
                               cwd=root, capture_output=True, timeout=180)
    assert completed.returncode == 0, "Isolated live worker failed; credential-bearing output is suppressed"
    report = json.loads(target.read_text(encoding="utf-8"))
    assert report["cleanup_verified"] and report["environment"]["postgresql"][0] == 16
    for sample in report["cases"]["ontology_coverage"]["samples"]:
        assert sample["counts"]["SELECT"] <= 3
