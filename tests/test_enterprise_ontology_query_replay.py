"""Replay saved queries against the current versions of registered tables."""

from copy import deepcopy
from datetime import UTC, datetime
from types import SimpleNamespace
from uuid import uuid4

import pytest
from fastapi import HTTPException

from app.rag.kg.enterprise_ontology import consumption
from app.rag.kg.enterprise_ontology.definition import OntologyDefinition
from app.rag.kg.enterprise_ontology.queries import run_named_query
from app.services.chat import enterprise_ontology as chat
from tests.test_enterprise_ontology_multi_assets import registered_sources as registered_sources


@pytest.fixture
def saved_query(registered_sources, monkeypatch):
    source = registered_sources
    source.opt_in()
    source.freeze()
    payload = source.definition.model_dump(mode="json", by_alias=True)
    payload["named_queries"] = {
        "order_total": {
            "label": "订单总额",
            "description": "按登记明细求和",
            "objects": ["order"],
            "sql": 'SELECT SUM(amount) FROM "order"',
        }
    }
    definition = OntologyDefinition.model_validate(payload)
    version = SimpleNamespace(id=uuid4(), ontology_id=uuid4(), definition=payload)
    monkeypatch.setattr(chat, "published_version", lambda *_: version)
    monkeypatch.setattr(chat, "active_version_id", lambda *_: version.id)
    scope = {"tenant_id": source.tenant_id, "account_id": "reader"}
    question = consumption.OntologyQuestion(question="查询订单总额", dataset_ids=[source.dataset.id])

    def ask():
        return consumption.execute_question_plan(
            source.db,
            **scope,
            definition=definition,
            version_id=version.id,
            request=question,
            require_active=False,
            plan=consumption.QuestionPlan(
                query_ids=["order_total"], include_object=True, object_type="order", business_key="A"
            ),
        )

    answer = ask()
    assert answer.queries[0].rows == [[37]] and answer.object.attributes["amount"] == 10
    turn = chat.OntologyChatTurn(answer=answer, query=question)
    evidence = chat.build_ontology_evidence(
        source.db, **scope, dataset_ids=question.dataset_ids, document_ids=None, turn=turn
    )
    _, _, protected = chat.protect_fused_answer(
        "总额为 37 元。", [], {**evidence.metrics, "generation_context": {"summary": "37 元"}}
    )

    def read(metadata):
        record = SimpleNamespace(id=uuid4(), role="assistant", message_metadata=metadata, created_at=datetime.now(UTC))
        return chat.visible_ontology_message(source.db, **scope, message=record)

    def change_schema():
        second = source.documents[1]
        metadata = deepcopy(second.doc_metadata)
        metadata["table_store"]["tables"][0]["columns"][1]["dtype"] = "object"
        second.doc_metadata = metadata
        source.db.commit()
        with pytest.raises(HTTPException) as error:
            run_named_query(source.db, **scope, definition=definition, query_id="order_total", parameters={})
        assert error.value.status_code == 409

    return SimpleNamespace(
        ask=ask,
        read=read,
        change_schema=change_schema,
        plain=turn.receipt_metadata,
        fused=protected,
    )


@pytest.mark.parametrize("mode", ["plain", "fused"])
def test_drifted_table_does_not_break_the_conversation_or_show_an_old_value(saved_query, mode):
    metadata = getattr(saved_query, mode)
    expected = "总额为 37 元。" if mode == "fused" else "10"
    assert expected in saved_query.read(metadata).content
    saved_query.change_schema()
    changed = saved_query.read(metadata)
    assert changed.content == "原查询的证据或访问范围已有变化，可重新查询。"
    assert not changed.citations and "generation_context" not in changed.message_metadata


def test_drifted_named_query_reports_an_actionable_data_gap(saved_query):
    saved_query.change_schema()
    current = saved_query.ask()
    assert current.queries == []
    assert any("订单总额" in issue and "绑定" in issue for issue in current.unavailable)


def test_provider_failure_during_a_named_query_remains_an_error(saved_query, monkeypatch):
    def unavailable(*args, **kwargs):
        raise HTTPException(status_code=503, detail="source offline")

    monkeypatch.setattr(consumption, "run_named_query", unavailable)
    with pytest.raises(HTTPException) as failure:
        saved_query.ask()
    assert failure.value.status_code == 503


@pytest.mark.parametrize("change", ["schema", "duplicate", "none"])
def test_a_changed_batch_never_presents_an_earlier_row_as_current_and_keeps_an_independent_query(
    registered_sources, monkeypatch, change
):
    source = registered_sources
    original = source.freeze().asset_revision
    source.opt_in()
    source.definition.bindings[0].asset_revision = None
    source.freeze()
    payload = source.definition.model_dump(mode="json", by_alias=True)
    payload["object_types"]["first_sheet"] = payload["object_types"]["order"]
    payload["bindings"].append(
        {
            **payload["bindings"][0],
            "object_type": "first_sheet",
            "additional_asset_ids": [],
            "asset_revision": original,
        }
    )
    payload["named_queries"] = {
        "batch": {
            "label": "逐笔金额",
            "description": "订单金额",
            "objects": ["order"],
            "parameters": {"code": {"type": "string"}},
            "sql": 'SELECT amount FROM "order" WHERE id = :code',
        },
        "independent": {
            "label": "主表金额",
            "description": "主表合计",
            "objects": ["first_sheet"],
            "sql": "SELECT SUM(amount) FROM first_sheet",
        },
    }
    definition = OntologyDefinition.model_validate(payload)

    def run_then_change(db, **options):
        result = run_named_query(db, **options)
        if result.parameters.get("code") == "A":
            assert result.rows == [[10]]
            if change == "schema":
                second = source.documents[1]
                metadata = deepcopy(second.doc_metadata)
                metadata["table_store"]["tables"][0]["columns"][1]["dtype"] = "object"
                second.doc_metadata = metadata
                db.commit()
            elif change == "duplicate":
                source.replay(identity="C")
        return result

    monkeypatch.setattr(consumption, "run_named_query", run_then_change)
    answer = consumption.execute_question_plan(
        source.db,
        definition=definition,
        tenant_id=source.tenant_id,
        account_id="reader",
        version_id=uuid4(),
        request=consumption.OntologyQuestion(question="核对订单 A、C 和主表总额。"),
        plan=consumption.QuestionPlan(
            query_ids=["batch", "independent"],
            query_parameters={"batch": [{"code": "A"}, {"code": "C"}]},
        ),
    )
    if change == "none":
        assert [result.rows for result in answer.queries] == [[[10]], [[7]], [[30]]]
        assert not answer.unavailable
    else:
        assert [(result.query, result.rows) for result in answer.queries] == [("independent", [[30]])]
        assert len(answer.unavailable) == 1 and "逐笔金额" in answer.unavailable[0]
