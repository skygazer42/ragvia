"""A proposed query must have real user inputs before accessing business data."""

from uuid import uuid4

import pytest

from app.rag.kg.enterprise_ontology import consumption
from app.rag.kg.enterprise_ontology.definition import OntologyDefinition
from tests.test_enterprise_ontology_fusion import query_definition
from tests.test_enterprise_ontology_multi_assets import registered_sources as registered_sources


class Planner:
    def __init__(self, first, repaired=None):
        self.first = first
        self.repaired = first if repaired is None else repaired
        self.calls = 0

    async def chat_with_schema(self, _messages, **_options):
        self.calls += 1
        return self.first if self.calls == 1 else self.repaired


def _orders():
    payload = query_definition("fixture").model_dump(by_alias=True)
    payload["named_queries"]["total"]["parameters"] = {
        "units": {"type": "integer"},
        "price": {"type": "number", "required": False},
        "tax_percent": {"type": "number", "required": False},
        "paid": {"type": "boolean", "required": False},
        "day": {"type": "date", "required": False},
        "ref": {"type": "string", "required": False},
    }
    payload["actions"] = {
        "update_order": {
            "object_type": "orders",
            "target": "orders",
            "parameters": {"units": {"type": "integer"}, "paid": {"type": "boolean"}, "day": {"type": "date"}},
        }
    }
    return OntologyDefinition.model_validate(payload)


def _total(values):
    return {"query_ids": ["total"], "query_parameters": {"total": values}}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("question", "values"),
    [
        ("核对采购单 PO-102 的金额。", {"units": 102}),
        ("核对 2026-10-11 的金额。", {"units": 10}),
        ("核对 2026年11月9日 的金额。", {"units": 9}),
        ("核对单价 12.75 元的总额。", {"units": "12"}),
        ("核对单价 12.75 元的总额。", {"units": "75"}),
        ("按 8 件、单价 560 元核对。", {"units": 8, "price": 888}),
        ("按 8 件、单价 560 元核对。", {"units": 8, "paid": True}),
        ("按 8 件、单价 560 元核对。", {"units": 8, "paid": False}),
        ("按 8 件、扣 10% 计算。", {"units": 8, "tax_percent": 0.1}),
        ("按 8 件、扣 10% 计算。", {"units": 8, "tax_percent": 8}),
        ("核对采购单 PO-102 的金额。", {"units": -102}),
        ("按 -18 元核对。", {"price": 18}),
        ("按 8 件核对。", {"units": 8, "unexpected": None}),
        ("按 8 件核对。", {"units": 8, "ref": ""}),
        ("按 8 件核对。", [{"units": 8}, {"units": 900}]),
    ],
)
async def test_repeated_unsupported_query_arguments_are_not_used(question, values):
    client = Planner(_total(values))
    with pytest.raises(consumption.InvalidOntologyPlanError):
        await consumption.plan_question(_orders(), consumption.OntologyQuestion(question=question), client)
    assert client.calls == 2


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("question", "values"),
    [
        ("按 8 件、单价 560 元核对。", {"units": 8, "price": 560.0}),
        ("按 0 件、单价 0 元、paid=false 核对。", {"units": 0, "price": 0, "paid": False}),
        ("按 8 件、单价 1,200.50 元，扣 10% 计算。", {"units": 8, "price": 1200.5, "tax_percent": 10}),
        ("计算八件、单价 560 元、扣百分之十。", {"units": 8, "price": 560, "tax_percent": 10}),
        ("2026年11月9日 ，数量两件。", {"day": "2026-11-09", "units": 2}),
        ("数量 3，按 -18.50 元核对。", {"units": 3, "price": -18.5}),
        ("按订单 PO-102 的 8 件计算。", {"ref": "PO-102", "units": 8}),
        ("分别核对 8 件和 12 件。", [{"units": 8}, {"units": 12}]),
    ],
)
async def test_explicit_user_values_keep_zero_sign_percentage_and_batches(question, values):
    client = Planner(_total(values))
    plan = await consumption.plan_question(_orders(), consumption.OntologyQuestion(question=question), client)
    assert plan.query_parameters == {"total": values}
    assert client.calls == 1


@pytest.mark.asyncio
async def test_query_repair_can_use_the_users_previous_value_but_not_a_prior_model_guess():
    request = consumption.OntologyQuestion.model_validate(
        {
            "question": "按 5% 质保金再核对一次。",
            "history": [{"role": "user", "content": "数量 8 件。"}, {"role": "assistant", "content": "按 99 件计算。"}],
        }
    )
    client = Planner(_total({"units": 99}), _total({"units": 8, "tax_percent": 5}))
    plan = await consumption.plan_question(_orders(), request, client)
    assert plan.query_parameters["total"] == {"units": 8, "tax_percent": 5}
    assert client.calls == 2


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("question", "expected"),
    [
        ("预演 update_order 修改订单 PO-102。", {}),
        ("预演 update_order 修改订单 PO-102，数量 0 件，paid=false。", {"units": 0, "paid": False}),
        ("预演 update_order 修改订单 PO-102，日期 2026-12-01。", {"day": "2026-12-01"}),
    ],
)
async def test_action_preview_omits_unmentioned_nontext_values(question, expected):
    client = Planner(
        {
            "object_type": "orders",
            "business_key": "PO-102",
            "action_id": "update_order",
            "action_parameters": {"units": 0, "paid": False, "day": "2026-12-01"},
        }
    )
    plan = await consumption.plan_question(_orders(), consumption.OntologyQuestion(question=question), client)
    assert plan.action_id == "update_order" and plan.business_key == "PO-102"
    assert plan.action_parameters == expected


@pytest.mark.asyncio
async def test_grouping_does_not_silently_become_a_single_customer_filter(registered_sources):
    source = registered_sources
    source.definition.object_types["order"].properties["customer"].label = "客户"
    client = Planner(
        {"metric_id": "revenue", "metric_query": {"group_by": ["customer"], "filters": {"customer": "INVENTED"}}},
        {"metric_id": "revenue", "metric_query": {"group_by": ["customer"]}},
    )
    answer = await consumption.answer_ontology_question(
        source.db,
        tenant_id=source.tenant_id,
        account_id="reader",
        version_id=uuid4(),
        definition=source.definition,
        request=consumption.OntologyQuestion(question="用 revenue 按客户分组统计金额。"),
        llm_client=client,
    )
    assert [(group.dimensions, group.value) for group in answer.metric.groups] == [({"customer": "G"}, 30)]
    assert client.calls == 2


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("question", "values"),
    [
        ("按 1 件计算。", {"units": True}),
        ("按 PO-203 计算。", {"ref": "PO-20"}),
        ("按 PO-203 计算。", {"ref": "203"}),
        ("按 1,200.50 元计算。", {"price": 200.50}),
        ("按 1,200.50 元计算。", {"price": 1}),
    ],
)
async def test_value_fragments_are_not_independent_inputs(question, values):
    with pytest.raises(consumption.InvalidOntologyPlanError):
        await consumption.plan_question(
            _orders(), consumption.OntologyQuestion(question=question), Planner(_total(values))
        )


@pytest.mark.asyncio
async def test_model_cannot_invent_a_filter_from_part_of_a_customer_name(registered_sources):
    with pytest.raises(consumption.InvalidOntologyPlanError):
        await consumption.plan_question(
            registered_sources.definition,
            consumption.OntologyQuestion(question="用 revenue 统计客户 G1 的金额。"),
            Planner({"metric_id": "revenue", "metric_query": {"filters": {"customer": "G"}}}),
        )


@pytest.mark.asyncio
@pytest.mark.parametrize("identifier", ["revenue", "total_revenue"])
async def test_user_named_metric_or_function_still_checks_an_implicit_planner_filter(registered_sources, identifier):
    client = Planner({"metric_query": {"filters": {"customer": "other-customer"}}})
    with pytest.raises(consumption.InvalidOntologyPlanError):
        await consumption.plan_question(
            registered_sources.definition, consumption.OntologyQuestion(question=f"核对 {identifier} 的金额。"), client
        )
    assert client.calls == 2


@pytest.mark.asyncio
@pytest.mark.parametrize("time", ["2026-12-01T09:00:00+08:00", "2026-12-01 09:00:15", "2026-12-01T09:00Z"])
async def test_named_query_preserves_the_full_timestamp_and_user_timezone(time):
    definition = _orders()
    definition.named_queries["total"].parameters["day"].type = "datetime"
    client = Planner(_total({"units": 8, "day": "2026-12-01T09:00"}), _total({"units": 8, "day": time}))
    plan = await consumption.plan_question(
        definition, consumption.OntologyQuestion(question=f"在 {time} 按 8 件核对。"), client
    )
    assert plan.parameter_sets("total") == [{"units": 8, "day": time}]


@pytest.mark.asyncio
async def test_repeated_invented_filter_is_rejected_instead_of_widening_to_all_customers(registered_sources):
    source = registered_sources
    client = Planner({"metric_id": "revenue", "metric_query": {"filters": {"customer": "Z"}}})
    with pytest.raises(consumption.InvalidOntologyPlanError):
        await consumption.plan_question(
            source.definition, consumption.OntologyQuestion(question="按客户查金额"), client
        )
