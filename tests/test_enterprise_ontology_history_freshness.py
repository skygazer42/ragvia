import os
from datetime import UTC, datetime
from types import SimpleNamespace
from uuid import uuid4

import pytest
from sqlalchemy import event, select
from sqlalchemy.orm import Session

from app.models.datasets.records import Dataset
from app.models.documents.records import Document, DocumentChunk
from app.rag.kg.enterprise_ontology import consumption
from app.rag.kg.enterprise_ontology.definition import OntologyDefinition
from app.rag.kg.enterprise_ontology.documents import (
    load_policy_sources,
    review_document_metadata,
    save_document_evidence,
)
from app.rag.kg.enterprise_ontology.metadata import DocumentMetadataReview, ManualMetadataValue, PolicyObservation
from app.rag.kg.enterprise_ontology.preview import ChunkPreview
from app.rag.kg.enterprise_ontology.queries import NamedQueryResult
from app.rag.kg.enterprise_ontology.versions import publish_version
from app.services.chat import enterprise_ontology as chat
from tests.test_enterprise_ontology_activation import _chunk, _document
from tests.test_enterprise_ontology_activation import activation as activation
from tests.test_enterprise_ontology_fusion import query_definition


def _policy_query(activation, monkeypatch, *, metadata=None, reviewed=False, status="completed"):
    db, _, dataset, workspace = activation
    policy = _document(db, dataset)
    policy.status = status
    policy.doc_metadata = {**policy.doc_metadata, **(metadata or {})}
    source = _chunk(db, policy, 0, "approved")
    source.content = "订单按开票日期计入总额。"
    source.page_number = 1
    table = _document(db, dataset)
    table.status = "completed"
    db.commit()
    definition = query_definition("fixture").model_copy(update={"ontology": workspace.code})
    definition.named_queries["total"].sources = [policy.id]
    if reviewed:
        payload = definition.model_dump(by_alias=True)
        payload["document_metadata"] = {"effective_at": {"type": "date", "method": "manual"}}
        definition = OntologyDefinition.model_validate(payload)
    version = publish_version(db, workspace, expected_revision=1, account_id="reviewer", frozen_definition=definition)
    result = NamedQueryResult(
        query="total",
        label="订单总额",
        description="合计",
        parameters={},
        columns=["amount"],
        rows=[[20]],
        complete=True,
        document_ids=[table.id],
        asset_ids=["fixture"],
        sql="SELECT SUM(amount) FROM orders",
    )
    monkeypatch.setattr(consumption, "run_named_query", lambda *_a, **_kw: result)
    scope = {"tenant_id": dataset.tenant_id, "account_id": "reviewer"}

    def ask(*, as_of=None, confirmed=False):
        question = f"截至 {as_of}，" if as_of else ""
        question += "订单总额是多少？" + ("只引用已生效的制度。" if confirmed else "")
        query = consumption.OntologyQuestion(
            question=question, dataset_ids=[dataset.id], observed_at=datetime(2026, 11, 15, tzinfo=UTC)
        )
        answer = consumption.execute_question_plan(
            db,
            **scope,
            definition=definition,
            version_id=version.id,
            request=query,
            plan=consumption.QuestionPlan(query_ids=["total"], as_of=as_of),
            require_active=False,
        )
        assert answer.queries == [result] and answer.citations == []
        return chat.build_ontology_evidence(
            db,
            **scope,
            dataset_ids=[dataset.id],
            document_ids=None,
            turn=chat.OntologyChatTurn(answer=answer, query=query),
        )

    return policy, source, definition, version, ask


def _save_answer(evidence, source):
    assert any(doc.page_content == source.content for doc in evidence.documents)
    text = "订单按开票日期计入，总额为 20 元。"
    content, citations, metadata = chat.protect_fused_answer(
        text, [], {**evidence.metrics, "generation_context": {"policy": source.content}}
    )
    return SimpleNamespace(
        id=uuid4(),
        role="assistant",
        message_metadata=metadata,
        content=content,
        citations=citations,
        created_at=datetime.now(UTC),
    )


@pytest.mark.parametrize(
    "mutation",
    ["text", "page", "disable_chunk", "pipeline", "move", "replace", "rename", "legacy", "expire", "reprocess"],
)
def test_history_rechecks_policy_used_alongside_a_still_valid_table_result(activation, monkeypatch, mutation):
    db, _, dataset, _ = activation
    policy, source, _, _, ask = _policy_query(activation, monkeypatch)
    scope = {"tenant_id": dataset.tenant_id, "account_id": "reviewer"}
    saved = _save_answer(ask(), source)
    assert chat.visible_ontology_message(db, **scope, message=saved).content == "订单按开票日期计入，总额为 20 元。"
    with Session(db.get_bind()) as writer:
        chunk = writer.get(DocumentChunk, source.id)
        document = writer.get(Document, policy.id)
        if mutation in {"text", "legacy"}:
            chunk.content = "订单按收款日期计入总额。"
        elif mutation == "page":
            chunk.page_number = 2
        elif mutation == "disable_chunk":
            chunk.disabled_at = datetime.now(UTC)
        elif mutation == "pipeline":
            _chunk(writer, document, 0, "v2").content = chunk.content
            document.doc_metadata = {"active_pipeline_hash": "v2"}
        elif mutation == "move":
            other = Dataset(tenant_id=dataset.tenant_id, owner_id="reviewer", name="different")
            writer.add(other)
            writer.flush()
            document.dataset_id = other.id
        elif mutation == "replace":
            chunk.disabled_at = datetime.now(UTC)
            substitute = _chunk(writer, document, 1, "approved")
            substitute.content, substitute.page_number = chunk.content, chunk.page_number
        elif mutation == "rename":
            document.filename = "renamed.pdf"
        elif mutation == "expire":
            document.doc_metadata = {**document.doc_metadata, "expires_at": "2026-11-15"}
        elif mutation == "reprocess":
            document.status = "processing"
        writer.commit()
    if mutation == "legacy":
        del saved.message_metadata["ontology_fusion"]["policy_fingerprints"]
    reopened = chat.visible_ontology_message(db, **scope, message=saved)
    assert reopened.content == "原查询的证据或访问范围已有变化，可重新查询。"
    assert reopened.citations == []
    assert "generation_context" not in reopened.message_metadata


@pytest.mark.parametrize(
    ("metadata", "as_of", "confirmed", "allowed"),
    [
        ({"expires_at": "2026-11-15"}, None, False, False),
        ({"effective_at": "2026-11-16"}, None, False, False),
        ({"effective_at": "2026-11-15"}, None, True, True),
        ({}, None, True, False),
        ({}, None, False, True),
        ({"effective_at": "2026-11-11"}, "2026-11-10", False, False),
        ({"expires_at": "2026-11-11"}, "2026-11-10", False, True),
        ({"expires_at": "2026-11-10T08:00:00+08:00"}, "2026-11-10", False, False),
        ({"effective_at": "2026-11-16", "expires_at": "2026-11-14"}, None, False, False),
        ({"effective_at": "2026-11-15", "expires_at": "2026-11-15"}, None, False, False),
        ({"effective_at": "2026-11-01", "expires_at": "invalid"}, None, True, False),
    ],
)
def test_query_requires_policy_at_the_question_time(activation, monkeypatch, metadata, as_of, confirmed, allowed):
    _, source, _, _, ask = _policy_query(activation, monkeypatch, metadata=metadata)
    evidence = ask(as_of=as_of, confirmed=confirmed)
    assert evidence.metrics["ontology_used"] is allowed
    if allowed:
        assert any(doc.page_content == source.content for doc in evidence.documents)
    else:
        assert evidence.documents == [] and evidence.context == {}
        assert evidence.metrics["ontology_unavailable"] == ["订单总额：缺少可引用的制度来源"]


def test_policy_replay_checks_the_original_observation_and_only_relevant_metadata(activation, monkeypatch):
    db, _, dataset, _ = activation
    policy, source, _, _, ask = _policy_query(
        activation, monkeypatch, metadata={"effective_at": "2026-11-01", "expires_at": "2026-11-11"}
    )
    saved = _save_answer(ask(as_of="2026-11-10", confirmed=True), source)
    scope = {"tenant_id": dataset.tenant_id, "account_id": "reviewer"}
    policy.doc_metadata = {**policy.doc_metadata, "note": "updated independently"}
    db.commit()
    assert chat.visible_ontology_message(db, **scope, message=saved).content == "订单按开票日期计入，总额为 20 元。"
    policy.doc_metadata = {**policy.doc_metadata, "effective_at": "2026-11-02"}
    db.commit()
    assert (
        chat.visible_ontology_message(db, **scope, message=saved).content
        == "原查询的证据或访问范围已有变化，可重新查询。"
    )


def test_query_and_history_use_reviewed_policy_dates_even_outside_first_four_chunks(activation, monkeypatch):
    db, _, dataset, _ = activation
    policy, source, definition, version, ask = _policy_query(
        activation, monkeypatch, metadata={"effective_at": "2000-01-01"}, reviewed=True
    )
    for index in range(1, 4):
        _chunk(db, policy, index, "approved")
    dates = _chunk(db, policy, 4, "approved")
    dates.content = "2026-11-01 2026-11-16"
    db.commit()
    save_document_evidence(
        db,
        tenant_id=dataset.tenant_id,
        document=policy,
        version_id=version.id,
        pipeline_hash="approved",
        previews=[ChunkPreview(document_id=policy.id, chunk_id=dates.id, page=None)],
    )
    scope = {"tenant_id": dataset.tenant_id, "account_id": "reviewer"}

    def review(start):
        review_document_metadata(
            db,
            **scope,
            document_id=policy.id,
            definition=definition,
            version_id=version.id,
            request=DocumentMetadataReview(
                field="effective_at",
                manual_values=[ManualMetadataValue(chunk_id=dates.id, start_char=start, end_char=start + 10)],
            ),
        )

    assert ask(confirmed=True).documents == []
    review(0)
    evidence = ask(confirmed=True)
    assert all(doc.page_content != dates.content for doc in evidence.documents)
    saved = _save_answer(evidence, source)
    assert chat.visible_ontology_message(db, **scope, message=saved).content == "订单按开票日期计入，总额为 20 元。"
    review(11)
    assert ask().documents == []
    assert (
        chat.visible_ontology_message(db, **scope, message=saved).content
        == "原查询的证据或访问范围已有变化，可重新查询。"
    )


def test_document_only_history_does_not_reopen_a_structured_relation(activation, monkeypatch):
    db, _, dataset, workspace = activation
    payload = query_definition("fixture").model_dump(mode="json", by_alias=True)
    payload["ontology"] = workspace.code
    payload["relations"] = {"linked": {"from": "orders", "to": "orders", "cardinality": "many_to_one"}}
    payload["relation_bindings"] = {"linked": {"source_columns": ["number"], "target_columns": ["number"]}}
    definition = OntologyDefinition.model_validate(payload)
    version = publish_version(db, workspace, expected_revision=1, account_id="reviewer", frozen_definition=definition)
    scope = {"tenant_id": dataset.tenant_id, "account_id": "reviewer"}
    query = consumption.OntologyQuestion(question="查询 PO-1 对应的订单", dataset_ids=[dataset.id])
    plan = consumption.QuestionPlan(object_type="orders", business_key="PO-1", relation_id="linked")
    monkeypatch.setattr(consumption, "read_related_objects", lambda *_a, **_kw: pytest.fail("unexpected table read"))
    answer = consumption.execute_question_plan(
        db,
        **scope,
        version_id=version.id,
        definition=definition,
        request=query,
        plan=plan,
        require_active=False,
        documents_only=True,
    )
    turn = chat.OntologyChatTurn(answer=answer, query=query, documents_only=True)
    saved = SimpleNamespace(
        id=uuid4(), role="assistant", message_metadata=turn.receipt_metadata, created_at=datetime.now(UTC)
    )
    assert chat.visible_ontology_message(db, **scope, message=saved).content == answer.answer


def test_policy_batch_limits_each_source_preserves_order_and_ignores_unused_edits(activation):
    db, _, dataset, _ = activation
    policies = [_document(db, dataset) for _ in range(15)]
    version_id = uuid4()
    definition = query_definition("fixture")
    observation = PolicyObservation(datetime.now(UTC), confirmed_only=False)
    for index, policy in enumerate(policies):
        policy.status = "completed"
        for offset in reversed(range(7)):
            chunk = _chunk(db, policy, offset, "approved")
            chunk.content = f"policy {index} / {offset}"
            if offset == 0:
                chunk.disabled_at = datetime.now(UTC)
        _chunk(db, policy, 0, "historical")
    policies[1].access_mode = "only_me"
    policies[1].owner_id = "someone-else"
    policies[2].disabled_at = datetime.now(UTC)
    policies[3].publication_status = "draft"
    policies[4].archived_at = datetime.now(UTC)
    db.commit()
    statements = []
    engine = db.get_bind()

    def record(_conn, _cursor, statement, *_):
        if statement.lstrip().startswith("SELECT"):
            statements.append(statement)

    def load(docs):
        statements.clear()
        return load_policy_sources(
            db,
            tenant_id=dataset.tenant_id,
            account_id="reviewer",
            dataset_ids=[dataset.id],
            source_ids={doc.id for doc in docs},
            version_id=version_id,
            definition=definition,
            observation=observation,
        )

    event.listen(engine, "before_cursor_execute", record)
    try:
        first = load(policies[:1])[policies[0].id].fingerprint()
        single_count = len(statements)
        sources = load(policies)
        assert len(statements) == single_count
    finally:
        event.remove(engine, "before_cursor_execute", record)
    assert set(sources) == {doc.id for i, doc in enumerate(policies) if i not in (1, 2, 3, 4)}
    for source in sources.values():
        assert [chunk.chunk_index for chunk in source.chunks] == [1, 2, 3, 4]
        assert all(chunk.doc_metadata["pipeline_hash"] == "approved" for chunk in source.chunks)
    unused = db.query(DocumentChunk).filter_by(document_id=policies[0].id, chunk_index=5).one()
    unused.content = "not part of the answer"
    db.commit()
    assert load(policies)[policies[0].id].fingerprint() == first


@pytest.mark.skipif(os.getenv("RAGVIA_ONTOLOGY_POSTGRES") != "1", reason="Needs isolated local PostgreSQL")
def test_postgres_policy_batch_rechecks_persisted_dates_and_current_chunks(record_property):
    from app.models.knowledge_graph.enterprise_ontology import EnterpriseOntologyVersion
    from scripts.perf.pstack_ontology_chain_bench import ACTOR, TENANT
    from scripts.perf.pstack_ontology_evidence_bench import CHUNK, DATASET, OBSERVED, POLICY, VERSION, seed
    from scripts.perf.pstack_wave5_bench import isolated_database

    with isolated_database("ragvia-local-preview-postgres-recovery", 55590) as (engine, cleanup):
        seed(engine, 120)
        with Session(engine, expire_on_commit=False) as db:
            definition = OntologyDefinition.model_validate(db.get(EnterpriseOntologyVersion, VERSION).definition)
            ids = set(db.scalars(select(Document.id)))
            assert len(ids) == 120
            statements = []

            def track(_conn, _cursor, sql, *_args):
                if sql.lstrip().startswith("SELECT"):
                    statements.append(sql)

            def read(selected):
                statements.clear()
                return load_policy_sources(
                    db,
                    tenant_id=TENANT,
                    account_id=ACTOR,
                    dataset_ids=[DATASET],
                    source_ids=selected,
                    definition=definition,
                    version_id=VERSION,
                    observation=PolicyObservation(OBSERVED, False),
                )

            event.listen(engine, "before_cursor_execute", track)
            try:
                previous = read({POLICY})[POLICY]
                fingerprint = previous.fingerprint()
                single = len(statements)
                sources = read(ids)
                assert set(sources) == ids
                record_property("one_policy_selects", single)
                record_property("batch_policy_selects", len(statements))
                assert len(statements) == single
                with Session(engine) as writer:
                    document = writer.get(Document, POLICY)
                    document.doc_metadata = {**document.doc_metadata, "expires_at": OBSERVED.isoformat()}
                    writer.commit()
                assert POLICY not in read(ids)
                with Session(engine) as writer:
                    writer.get(Document, POLICY).doc_metadata = {"effective_at": "2025-01-01"}
                    writer.get(DocumentChunk, CHUNK).content = "维保周期改为每周。"
                    writer.commit()
                fresh = read(ids)[POLICY]
                assert fresh.chunks[0].content == "维保周期改为每周。"
                assert fresh.fingerprint() != fingerprint
            finally:
                event.remove(engine, "before_cursor_execute", track)
        assert engine.pool.checkedout() == 0
    assert cleanup["dropped"] and cleanup["remaining"] == 0
