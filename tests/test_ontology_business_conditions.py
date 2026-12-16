"""Ask the platform, then compare the scoped result with the registered rows."""

from datetime import UTC, datetime
from uuid import uuid4

import pytest
from pydantic import ValidationError

from app.rag.kg.enterprise_ontology import consumption
from app.rag.kg.enterprise_ontology.metrics import MetricQuery
from tests.test_enterprise_ontology_multi_assets import registered_sources as registered_sources
from tests.test_enterprise_ontology_question_planning import PlanClient


def orders(source):
    source.opt_in()
    source.freeze()
    props = source.definition.object_types["order"].properties
    props["amount"].label = "金额"
    props["customer"].label = "客户"
    metric = source.definition.metrics["revenue"]
    metric.allowed_filters = ["id", "amount", "customer", "threshold"]
    metric.label = "订单总额"
    return source


async def ask(source, question, payload, history=()):
    return await consumption.answer_ontology_question(
        source.db,
        definition=source.definition,
        tenant_id=source.tenant_id,
        account_id="reader",
        version_id=uuid4(),
        request=consumption.OntologyQuestion.model_validate(
            {
                "question": question,
                "history": [{"role": "user", "content": message} for message in history],
                "observed_at": datetime(2026, 11, 23, tzinfo=UTC),
            }
        ),
        llm_client=PlanClient(payload),
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("question", "expected"),
    [
        ("查询客户 G、金额至少 10 元且金额低于 20 元的订单总额", 10),
        ("查询金额大于 10 元的订单总额", 20),
        ("查询金额不低于 10 元的订单总额", 30),
        ("查询金额小于等于 10 元的订单总额", 17),
        ("查询金额不等于 10 元的订单总额", 27),
        ("查询 amount >= 10 且 amount < 20 的订单总额", 10),
        ("查询金额在 8 到 20 之间的订单总额", 30),
    ],
)
async def test_explicit_limits_survive_an_underspecified_plan(registered_sources, question, expected):
    source = orders(registered_sources)
    answer = await ask(source, question, {"metric_id": "revenue"})
    assert answer.metric.complete and answer.metric.value == expected
    assert answer.metric.query.conditions


@pytest.mark.asyncio
async def test_multiple_turns_narrow_then_replace_one_condition_and_clear_on_reset(registered_sources):
    source = orders(registered_sources)
    first = "本月客户 G 的订单总额，金额至少 10 元。"
    second = "改为金额大于 10 元呢？"
    reply = await ask(source, second, {"metric_id": "revenue"}, [first])
    assert reply.metric.value == 20
    assert reply.metric.query.start == datetime(2026, 11, 1, tzinfo=UTC)
    assert reply.metric.query.filters["customer"] == "G"
    third = await ask(source, "还是客户 G，再加上金额小于 12 元呢？", {"metric_id": "revenue"}, [first])
    assert third.metric.value == 10
    reset = await ask(source, "重新查询所有客户的订单总额，不限时间。", {"metric_id": "revenue"}, [first, second])
    assert reset.metric.value == 37 and reset.metric.query.start is None
    unrelated = await ask(source, "查询订单总额。", {"metric_id": "revenue"}, [first, second])
    assert unrelated.metric.value == 37 and unrelated.metric.query.start is None


@pytest.mark.asyncio
async def test_model_cannot_invert_a_user_cutoff_or_drop_an_explicit_condition(registered_sources):
    source = orders(registered_sources)
    answer = await ask(
        source,
        "统计金额至少 10 元的订单总额",
        {
            "metric_id": "revenue",
            "metric_query": {"conditions": [{"field": "amount", "operator": "lt", "values": [10]}]},
        },
    )
    assert answer.metric.value == 30


@pytest.mark.asyncio
async def test_reject_invented_condition_before_read(registered_sources):
    source = orders(registered_sources)
    with pytest.raises(consumption.InvalidOntologyPlanError):
        await ask(
            source,
            "统计订单总额，和上月对比。",
            {
                "metric_id": "revenue",
                "metric_query": {"conditions": [{"field": "amount", "operator": "gt", "values": [900]}]},
            },
        )


def test_scoped_predicates_keep_same_field_alternatives_and_conjunction(registered_sources):
    source = orders(registered_sources)
    conditions = [
        {"field": "id", "operator": "in", "values": ["A", "C"]},
        {"field": "amount", "operator": "ge", "values": [8]},
    ]
    query = MetricQuery.model_validate({"filters": {"customer": "G"}, "conditions": conditions})
    assert source.metric(query).value == 10
    assert (
        source.metric(
            MetricQuery.model_validate({"conditions": [{"field": "id", "operator": "not_in", "values": ["A", "C"]}]})
        ).value
        == 20
    )
    with pytest.raises(ValueError):
        source.metric(
            MetricQuery.model_validate(
                {"conditions": [{"field": "ordered_at", "operator": "ge", "values": ["2026-01-01"]}]}
            )
        )
    with pytest.raises(ValidationError):
        MetricQuery.model_validate({"conditions": [{"field": "amount", "operator": "gt", "values": [10, 20]}]})


@pytest.mark.asyncio
async def test_cross_field_disjunction_is_not_mistaken_for_a_conjunction(registered_sources):
    source = orders(registered_sources)
    with pytest.raises(consumption.InvalidOntologyPlanError):
        await ask(source, "查询金额大于 10 元或者客户为 G 的订单总额", {"metric_id": "revenue"})


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("question", "expected"),
    [
        ("查询客户 G、金额至少 10 元且低于 20 元的订单总额", 10),
        ("查询金额大于 7 且不超过 10 的订单总额", 10),
        ("查询金额大于 7 且不超过 20，排除 id 为 B 的订单总额", 10),
        ("查 id 为 A 或 C 且金额至少 8 元的订单总额", 10),
        ("查客户 G 且 id 为 A 或 C 的订单总额", 17),
        ("查金额不少于 10 元的订单总额", 30),
        ("查金额至少 0.001 万元的订单总额", 30),
        ("查金额 10 元以上且不足 20 元的订单总额", 10),
        ("查询金额至少 10 元且低于 10 元的订单总额", None),
    ],
)
async def test_business_constraints_allow_a_shared_field_name(registered_sources, question, expected):
    source = orders(registered_sources)
    answer = await ask(source, question, {"metric_id": "revenue"})
    assert answer.metric.complete and answer.metric.value == expected


@pytest.mark.asyncio
async def test_follow_up_replaces_only_the_named_filter_and_respects_cleared_dimensions(registered_sources):
    source = orders(registered_sources)
    previous = "客户 G 的订单总额，金额至少 10 元。"
    reply = await ask(source, "只看金额低于 20 元的呢？", {"metric_id": "revenue"}, [previous])
    assert reply.metric.value == 17 and reply.metric.query.filters["customer"] == "G"
    reply = await ask(source, "改为不限金额，其他条件不变。", {"metric_id": "revenue"}, [previous])
    assert reply.metric.value == 37 and not reply.metric.query.conditions
    assert reply.metric.query.filters == {"customer": "G"}
    reply = await ask(source, "再加上低于 20 元呢？", {"metric_id": "revenue"}, [previous])
    assert reply.metric.value == 10


@pytest.mark.asyncio
async def test_follow_up_honors_the_last_explicit_window(registered_sources):
    source = orders(registered_sources)
    reply = await ask(
        source,
        "那金额至少 8 元呢？",
        {"metric_id": "revenue"},
        ["请查本月的订单总额。", "改为查询 2026-11-01 至 2026-11-01 的订单总额。"],
    )
    assert reply.metric.value == 10
    assert reply.metric.query.end == datetime(2026, 11, 2, tzinfo=UTC)


@pytest.mark.asyncio
async def test_shared_conditions_cannot_disappear_on_one_of_two_requested_metrics(registered_sources):
    source = orders(registered_sources)
    source.definition.metrics["volume"] = source.definition.metrics["revenue"].model_copy(
        update={"allowed_filters": ["customer"], "aggregate": "count", "label": "订单量"}
    )
    with pytest.raises(consumption.InvalidOntologyPlanError):
        await ask(source, "查询金额至少 10 元的订单总额和订单量", {"metric_ids": ["revenue", "volume"]})


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "stale",
    [
        {"filters": {"amount": 10}},
        {"conditions": [{"field": "amount", "operator": "ge", "values": [10]}]},
    ],
)
async def test_an_explicit_clear_cannot_be_undone_by_a_stale_model_filter(registered_sources, stale):
    source = orders(registered_sources)
    reply = await ask(
        source,
        "不限金额，其他条件不变。",
        {"metric_id": "revenue", "metric_query": stale},
        ["客户 G 的订单总额，金额至少 10 元。"],
    )
    assert reply.metric.value == 37
    assert reply.metric.query.filters == {"customer": "G"}
    assert reply.metric.query.conditions == []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("金额至少十元且小于二十元", 10),
        ("金额等于 0.001 万元", 10),
        ("金额 0.001 到 0.002 万元", 30),
        ("金额超过 0.01 千元", 20),
    ],
)
async def test_numeric_units_use_the_user_specified_scale(registered_sources, text, expected):
    source = orders(registered_sources)
    reply = await ask(source, f"查{text}的订单总额", {"metric_id": "revenue"})
    assert reply.metric.value == expected


@pytest.mark.asyncio
@pytest.mark.parametrize("text", ["金额大于 10%", "金额超过 10 万亿", "金额大于 10 且低于未知数值"])
async def test_unresolved_numeric_constraints_never_turn_into_a_broader_total(registered_sources, text):
    source = orders(registered_sources)
    with pytest.raises(consumption.InvalidOntologyPlanError):
        await ask(source, f"查询{text}的订单总额", {"metric_id": "revenue"})


@pytest.mark.asyncio
async def test_complete_business_questions_execute_without_waiting_for_a_model(registered_sources):
    source = orders(registered_sources)
    client = PlanClient({"metric_id": "revenue"})
    first = "请查客户 G 的订单总额，金额至少 10 元。"
    follow = "再加上金额低于 20 元呢？"
    for question, history, expected in [
        ("查询客户 G、金额至少 10 元且低于 20 元的订单总额", [], 10),
        (follow, [first], 10),
        ("不限金额，其他条件不变。", [first, follow], 37),
        ("查询 id 为 A 或 C 且金额至少 8 元的订单总额", [], 10),
        ("查询本月客户 G 的订单总额。", [], 37),
    ]:
        result = await consumption.answer_ontology_question(
            source.db,
            definition=source.definition,
            tenant_id=source.tenant_id,
            account_id="reader",
            version_id=uuid4(),
            llm_client=client,
            request=consumption.OntologyQuestion(
                question=question,
                history=[{"role": "user", "content": text} for text in history],
                observed_at=datetime(2026, 11, 23, tzinfo=UTC),
            ),
        )
        assert result.metric.value == expected
        assert result.unavailable == []
    assert client.calls == 0


@pytest.mark.asyncio
async def test_direct_planning_requires_every_clause_and_a_unique_metric(registered_sources):
    source = orders(registered_sources)
    for question in [
        "查询客户 G 的订单总额和原始凭证。",
        "查询客户 G 的订单总额，按未知维度分组。",
        "查询客户 G 的已发货订单总额。",
        "查询客户 G 的订单总额，不含退货。",
        "查询客户 G 的订单总额，和上月对比。",
        "查询客户 G 的订单总额，按制度判断是否合规。",
    ]:
        client = PlanClient({"metric_id": "revenue"})
        await consumption.plan_question(source.definition, consumption.OntologyQuestion(question=question), client)
        assert client.calls == 1
    source.definition.metrics["net"] = source.definition.metrics["revenue"].model_copy()
    client = PlanClient({"metric_candidates": ["net", "revenue"]})
    plan = await consumption.plan_question(
        source.definition, consumption.OntologyQuestion(question="查询客户 G 的订单总额"), client
    )
    assert client.calls == 1 and plan.metric_candidates == ["net", "revenue"]


@pytest.mark.asyncio
async def test_disallowed_amount_range_is_not_dropped_by_a_partial_model_plan(registered_sources):
    source = orders(registered_sources)
    source.definition.metrics["revenue"].allowed_filters = ["customer"]
    with pytest.raises(consumption.InvalidOntologyPlanError):
        await ask(source, "查询客户 G 且金额大于 10 元的订单总额", {"metric_id": "revenue"})


@pytest.mark.asyncio
async def test_change_object_in_a_followup_does_not_reuse_an_old_key_filter(registered_sources):
    source = orders(registered_sources)
    source.definition.object_types["order"].key_prefix = "OD-"
    client = PlanClient(
        {
            "metric_id": "revenue",
            "object_type": "order",
            "business_key": "OD-1",
            "metric_query": {"filters": {"id": "OD-1", "customer": "G"}},
        }
    )
    plan = await consumption.plan_question(
        source.definition,
        consumption.OntologyQuestion(
            question="换成 OD-2 呢？",
            history=[{"role": "user", "content": "查询客户 G 的 OD-1 订单总额。"}],
        ),
        client,
    )
    assert plan.business_key == "OD-2"
    assert plan.metric_query.filters == {"customer": "G"}


@pytest.mark.asyncio
async def test_unrelated_explicit_key_filter_does_not_override_a_named_object(registered_sources):
    source = orders(registered_sources)
    source.definition.object_types["order"].key_prefix = "OD-"
    client = PlanClient(
        {
            "metric_id": "revenue",
            "object_type": "order",
            "business_key": "OD-1",
            "metric_query": {"filters": {"id": "OD-1"}},
        }
    )
    plan = await consumption.plan_question(
        source.definition,
        consumption.OntologyQuestion(question="查询 OD-2 的订单总额，同时 id 为 OD-1。"),
        client,
    )
    assert plan.metric_query.filters == {"id": "OD-1"}
