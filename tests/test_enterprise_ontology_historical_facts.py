"""Historical questions must not silently use today's structured facts."""

from datetime import UTC, datetime
from uuid import uuid4

import pytest

from app.rag.kg.enterprise_ontology import consumption
from app.rag.kg.enterprise_ontology.definition import OntologyDefinition
from app.rag.kg.enterprise_ontology.documents import save_document_evidence
from app.rag.kg.enterprise_ontology.preview import ChunkPreview
from app.rag.kg.enterprise_ontology.versions import publish_version
from tests.test_enterprise_ontology_activation import _chunk, _document
from tests.test_enterprise_ontology_activation import activation as activation
from tests.test_enterprise_ontology_fusion import query_definition
from tests.test_enterprise_ontology_multi_assets import registered_sources as registered_sources

_OBSERVED = datetime(2026, 11, 4, tzinfo=UTC)
_NOW = datetime(2026, 11, 17, tzinfo=UTC)


def _ask(source, plan):
    return consumption.execute_question_plan(
        source.db,
        tenant_id=source.tenant_id,
        account_id="reader",
        version_id=uuid4(),
        definition=source.definition,
        request=consumption.OntologyQuestion(
            question="截至 2026-11-04，订单 A 是否超限，当时的金额和同一客户的订单分别是什么？",
            observed_at=_NOW,
        ),
        plan=plan,
    )


@pytest.mark.parametrize("snapshot", [None, _NOW, _OBSERVED])
@pytest.mark.parametrize("kind", ["rule", "object", "related", "query", "object_name"])
def test_as_of_checks_the_snapshot_of_each_structured_source(registered_sources, kind, snapshot):
    source = registered_sources
    payload = source.definition.model_dump(mode="json", by_alias=True)
    payload["named_queries"] = {
        "total": {
            "label": "总额",
            "description": "总额",
            "objects": ["order"],
            "sql": 'SELECT SUM(amount) FROM "order"',
        }
    }
    payload["object_types"]["order"]["display_property"] = "customer"
    source.definition = OntologyDefinition.model_validate(payload)
    source.definition.bindings[0].snapshot_observed_at = snapshot
    plan = consumption.QuestionPlan(object_type="order", business_key="A", as_of="2026-11-04")
    if kind == "rule":
        plan.rule_id = "over_limit"
    elif kind == "related":
        plan.relation_id = "same_customer"
    elif kind == "query":
        plan.query_ids = ["total"]
    elif kind == "object_name":
        plan.object_name, plan.business_key = "G", None
    else:
        plan.include_object = True
    answer = _ask(source, plan)
    if snapshot != _OBSERVED:
        assert answer.unavailable == ["缺少对应观察时点的历史状态"]
        assert answer.object is None and answer.related is None and answer.rule is None
        assert not answer.queries and not answer.object_choices
    elif kind == "rule":
        assert answer.rule.outcome == "false"
        [function] = answer.rule.functions
        assert function.query.historical_state and function.query.observed_at == _OBSERVED
    elif kind == "related":
        assert {item.key["id"] for item in answer.related.objects} == {"A", "B"}
    elif kind == "query":
        assert answer.queries[0].rows == [[30]]
    elif kind == "object_name":
        assert {item.key["id"] for item in answer.object_choices} == {"A", "B"}
    else:
        assert answer.object.attributes["amount"] == 10


def test_historical_rule_does_not_use_a_current_function_from_another_binding(registered_sources):
    source = registered_sources
    payload = source.definition.model_dump(mode="json", by_alias=True)
    payload["object_types"]["ledger"] = payload["object_types"]["order"]
    payload["bindings"].append({**payload["bindings"][0], "object_type": "ledger"})
    payload["metrics"]["revenue"]["object_type"] = "ledger"
    payload["metrics"]["revenue"]["timezone"] = "Asia/Shanghai"
    source.definition = OntologyDefinition.model_validate(payload)
    observation = datetime(2026, 11, 3, 16, tzinfo=UTC)
    source.definition.bindings[0].snapshot_observed_at = observation
    plan = consumption.QuestionPlan(object_type="order", business_key="A", as_of="2026-11-04", rule_id="over_limit")
    answer = _ask(source, plan)
    assert answer.rule.outcome == "unknown" and answer.rule.observed_at == observation
    assert answer.rule.functions[0].value is None
    assert answer.rule.functions[0].reason == "historical_state_unavailable"
    assert answer.unavailable == ["缺少对应观察时点的历史状态"]
    source.definition.bindings[1].snapshot_observed_at = observation
    verified = _ask(source, plan)
    assert verified.rule.outcome == "false" and verified.rule.functions[0].value == 30
    assert verified.unavailable == []


@pytest.mark.parametrize("by_name", [True, False])
def test_missing_structured_snapshot_preserves_independent_policy_and_reports_one_gap(activation, by_name):
    db, _, dataset, workspace = activation
    policy = _document(db, dataset)
    policy.status = "completed"
    policy.doc_metadata = {**policy.doc_metadata, "effective_at": "2026-11-01"}
    chunk = _chunk(db, policy, 0, "approved")
    chunk.content = "退款需在七日内提交申请。"
    db.commit()
    payload = query_definition("orders").model_dump(by_alias=True)
    payload["ontology"] = workspace.code
    payload["concepts"] = {"refund": {"label": "退款", "description": "退款要求", "sources": [policy.id]}}
    payload["object_types"]["orders"]["display_property"] = "id"
    definition = OntologyDefinition.model_validate(payload)
    version = publish_version(db, workspace, expected_revision=1, account_id="reviewer", frozen_definition=definition)
    save_document_evidence(
        db,
        tenant_id=dataset.tenant_id,
        document=policy,
        version_id=version.id,
        pipeline_hash="approved",
        previews=[ChunkPreview(document_id=policy.id, chunk_id=chunk.id, page=None)],
    )
    answer = consumption.execute_question_plan(
        db,
        tenant_id=dataset.tenant_id,
        account_id="reviewer",
        version_id=version.id,
        definition=definition,
        require_active=False,
        request=consumption.OntologyQuestion(
            question="截至 2026-11-04，订单 A 的信息、金额和当时已生效的退款要求？",
            dataset_ids=[dataset.id],
            observed_at=_NOW,
        ),
        plan=consumption.QuestionPlan(
            object_type="orders",
            object_name="A" if by_name else None,
            business_key=None if by_name else "A",
            include_object=True,
            query_ids=["total"],
            concept_ids=["refund"],
            as_of="2026-11-04",
        ),
    )
    assert answer.object is None and not answer.queries
    assert [item.evidence.quote for item in answer.citations] == [chunk.content]
    assert chunk.content in answer.answer
    assert answer.unavailable == ["缺少对应观察时点的历史状态"]
