"""Totals and time ranges derived independently from the three-row order ledger."""

from datetime import UTC, datetime
from uuid import uuid4

import pytest

from app.rag.kg.enterprise_ontology import consumption
from tests.test_enterprise_ontology_multi_assets import registered_sources as registered_sources
from tests.test_enterprise_ontology_question_planning import PlanClient
from tests.test_enterprise_ontology_question_planning import planning_definition as planning_definition
from tests.test_enterprise_ontology_question_planning import planning_source as planning_source
from tests.test_ontology_business_conditions import ask, orders

pytestmark = pytest.mark.asyncio


@pytest.mark.parametrize(
    ("question", "expected"),
    [
        ("查询排除金额大于 10 元的订单总额", 17),
        ("查剔除金额至少 10 元的订单总额", 7),
        ("统计不含金额为 10 元的订单总额", 27),
        ("查客户 G 且金额大于 7 元、小于 20 元的订单总额", 10),
        ("查询金额在 10 到 20 元之间且不含 20 元的订单总额", 10),
        ("查询金额不小于 10 元且小于 20 元的订单总额", 10),
        ("查金额 > 7 元且 < 20 元的订单总额", 10),
        ("查询金额为 10 或 20 元的订单总额", 30),
        ("查 id 不等于 B 的订单总额", 17),
        ("查 id 不是 B 的订单总额", 17),
        ("查 id 为 A、C 的订单总额", 17),
        ("查 id 为 A 或 C，排除金额为 7 元的订单总额", 10),
        ("查金额为 10 到 20 元的订单总额", 30),
        ("查金额介于 10 和 20 元之间的订单总额", 30),
        ("查金额低于 10.00 元的订单总额", 7),
    ],
)
async def test_explicit_ledger_filters_override_partial_model_plans(registered_sources, question, expected):
    result = await ask(orders(registered_sources), question, {"metric_id": "revenue"})
    assert result.metric is not None and result.metric.complete
    assert result.metric.value == expected, result.metric.query


@pytest.mark.parametrize(
    "clause",
    ["金额超过 1,00 元", "金额大于 10k", "金额为 10%", "金额高于 1.5.5 元", "金额不少于 10 元但低于未知数"],
)
async def test_partial_number_or_invalid_clause_never_becomes_a_total(registered_sources, clause):
    with pytest.raises(consumption.InvalidOntologyPlanError):
        await ask(orders(registered_sources), "查" + clause + "的订单总额", {"metric_id": "revenue"})


@pytest.mark.parametrize(
    ("follow", "expected"),
    [
        ("且金额低于 20 元。", 10),
        ("并且低于 20 元。", 10),
        ("加上低于 20 元。", 10),
        ("再排除 id 为 B 的订单。", 10),
        ("改成小于 20 元呢？", 17),
    ],
)
async def test_followup_distinguishes_adding_from_replacing_a_bound(registered_sources, follow, expected):
    result = await ask(
        orders(registered_sources),
        follow,
        {"metric_id": "revenue"},
        ["查询客户 G、金额至少 10 元的订单总额"],
    )
    assert result.metric.value == expected
    assert result.metric.query.filters["customer"] == "G"


@pytest.mark.parametrize(
    ("period", "start", "end", "expected"),
    [
        ("上个月", "2026-10-01", "2026-11-01", None),
        ("上周", "2026-11-16", "2026-11-23", None),
        ("昨天", "2026-11-22", "2026-11-23", None),
        ("2026年11月", "2026-11-01", "2026-12-01", 37),
        ("2026年11月2日", "2026-11-02", "2026-11-03", 20),
        ("2026-11-03", "2026-11-03", "2026-11-04", 7),
    ],
)
async def test_user_calendar_range_wins_over_an_invented_window(registered_sources, period, start, end, expected):
    result = await ask(
        orders(registered_sources),
        f"查{period}的订单总额",
        {"metric_id": "revenue", "metric_query": {"start": "2026-11-01T00:00:00Z", "end": "2026-11-02T00:00:00Z"}},
    )
    assert result.metric is not None and result.metric.complete
    assert result.metric.query.start == datetime.fromisoformat(start).replace(tzinfo=UTC)
    assert result.metric.query.end == datetime.fromisoformat(end).replace(tzinfo=UTC)
    assert result.metric.value == expected


@pytest.mark.parametrize(
    ("text", "history", "expected"),
    [
        ("核算客户 G 的 revenue，排除 id 为 B 的订单。", [], 17),
        ("再加上金额低于 20 元呢？", ["请核对客户 G 的 revenue，金额至少 10 元。"], 10),
        ("查客户 G 的订单总额，金额在 10 到 20 元之间。", [], 30),
    ],
)
async def test_complete_catalogue_questions_do_not_require_model_inference(registered_sources, text, history, expected):
    source = orders(registered_sources)
    result = await consumption.answer_ontology_question(
        source.db,
        definition=source.definition,
        tenant_id=source.tenant_id,
        account_id="reader",
        version_id=uuid4(),
        request=consumption.OntologyQuestion(
            question=text, history=[{"role": "user", "content": value} for value in history]
        ),
        llm_client=PlanClient(),
    )
    assert result.metric.value == expected and not result.unavailable


@pytest.mark.parametrize("aggregate", ["平均每笔金额", "最高金额", "最低金额", "订单有多少笔"])
async def test_missing_aggregate_does_not_turn_into_a_sum(registered_sources, aggregate):
    source = orders(registered_sources)
    result = await ask(source, f"查询客户 G 的{aggregate}。", {"metric_id": "revenue"})
    assert result.metric is None and result.unavailable
    assert "37" not in result.answer


async def test_explicit_group_dimension_survives_an_omitted_model_field(registered_sources):
    source = orders(registered_sources)
    result = await ask(source, "按客户分组统计订单总额。", {"metric_id": "revenue"})
    assert [(row.dimensions, row.value) for row in result.metric.groups] == [({"customer": "G"}, 37)]


async def test_unavailable_group_is_not_replaced_by_a_global_total(registered_sources):
    source = orders(registered_sources)
    result = await ask(source, "按门店分组统计订单总额。", {"metric_id": "revenue"})
    assert result.metric is None and result.unavailable and "分组" in result.answer


async def test_new_group_replaces_previous_group_and_can_be_cancelled(registered_sources):
    source = orders(registered_sources)
    source.definition.metrics["revenue"].dimensions.append("id")
    old = "按客户分组统计订单总额"
    new = "改为按 id 分组呢？"
    payload = {"metric_id": "revenue", "metric_query": {"group_by": ["customer"]}}
    grouped = await ask(source, new, payload, [old])
    assert grouped.metric.query.group_by == ["id"]
    assert {g.dimensions["id"]: g.value for g in grouped.metric.groups} == {"A": 10, "B": 20, "C": 7}
    total = await ask(source, "取消分组，只看总额。", payload, [old, new])
    assert total.metric.groups is None and total.metric.value == 37


async def test_short_model_task_only_selects_a_metric_and_platform_calculates_the_result(registered_sources):
    source = orders(registered_sources)
    source.definition.metrics["volume"] = source.definition.metrics["revenue"].model_copy(
        update={"label": "订单笔数", "aggregate": "count", "property": "id"}
    )

    class Selector:
        async def chat_with_schema(self, messages, *, response_schema, **_kwargs):
            assert set(response_schema["properties"]) == {"metric_id"}
            assert response_schema["properties"]["metric_id"]["enum"] == ["revenue"]
            assert "customer" not in messages[0].content and "amount" not in messages[0].content
            assert "G" not in messages[-1].content and "10" not in messages[-1].content
            return {"metric_id": "revenue"}

    answer = await consumption.answer_ontology_question(
        source.db,
        tenant_id=source.tenant_id,
        account_id="reader",
        definition=source.definition,
        version_id=uuid4(),
        request=consumption.OntologyQuestion(question="请帮我把客户 G 的订单加总一下，金额至少 10 元且低于 20 元。"),
        llm_client=Selector(),
    )
    assert answer.metric.value == 10 and answer.metric.complete
    assert answer.metric.query.filters == {"customer": "G"}


@pytest.mark.parametrize(
    "bad",
    [
        {"metric_id": "unknown"},
        {"metric_id": "revenue", "action_id": "edit"},
        {"metric_id": "revenue", "metric_query": {"filters": {"customer": "B"}}},
    ],
)
async def test_short_model_cannot_invent_filters_or_trigger_other_capabilities(registered_sources, bad):
    with pytest.raises(consumption.InvalidOntologyPlanError):
        await ask(orders(registered_sources), "请把客户 G 的订单加总一下，金额大于 7 元。", bad)


@pytest.mark.parametrize(
    "question", ["查客户 G 的订单总额，金额为 1 到未知数元。", "查询金额在 8 到 10% 之间的订单总额"]
)
async def test_incomplete_range_does_not_become_a_single_cutoff(registered_sources, question):
    with pytest.raises(consumption.InvalidOntologyPlanError):
        await ask(orders(registered_sources), question, {"metric_id": "revenue"})


async def test_mismatched_model_group_does_not_substitute_a_different_dimension(registered_sources):
    result = await ask(
        orders(registered_sources),
        "请按门店分组汇总订单总额。",
        {"metric_id": "revenue", "metric_query": {"group_by": ["customer"]}},
    )
    assert result.metric is None and "分组" in result.answer


@pytest.mark.parametrize("label, aliases", [(None, []), ("采购单位", []), (None, ["客户"]), ("采购单位", ["客户"])])
async def test_dimension_vocabulary_requires_the_declared_name_or_alias(registered_sources, label, aliases):
    source = orders(registered_sources)
    source.definition.object_types["order"].properties["customer"].label = label
    source.definition.object_types["order"].properties["customer"].aliases = aliases
    payload = {"metric_id": "revenue", "metric_query": {"group_by": ["customer"]}}
    result = await ask(source, "按客户分组统计订单总额。", payload)
    if aliases:
        assert [(g.dimensions, g.value) for g in result.metric.groups] == [({"customer": "G"}, 37)]
    else:
        assert result.metric is None and result.unavailable
    unrelated = await ask(source, "按门店分组统计订单总额。", payload)
    assert unrelated.metric is None and unrelated.unavailable


async def test_multiple_explicit_measures_do_not_shrink_to_only_the_count(registered_sources):
    source = orders(registered_sources)
    source.definition.metrics["volume"] = source.definition.metrics["revenue"].model_copy(
        update={"label": "订单笔数", "aggregate": "count", "property": "id"}
    )
    result = await ask(
        source,
        "查询客户 G 的订单总额，另外有多少笔订单？",
        {"metric_ids": ["revenue", "volume"]},
    )
    assert {item.metric: item.value for item in result.metrics} == {"revenue": 37, "volume": 3}
    assert not result.unavailable


@pytest.mark.parametrize("selection", [{"metric_id": "open_amount"}, {"function_id": "sum_open_amount"}])
async def test_followup_changes_the_subject_key_for_related_work_orders(planning_source, selection):
    definition, _ = planning_source
    payload = {
        **selection,
        "object_type": "equipment",
        "business_key": "E-103",
        "metric_query": {"filters": {"equipment_id": "E-103"}},
    }
    result = await consumption.answer_ontology_question(
        None,
        tenant_id=uuid4(),
        account_id="reader",
        definition=definition,
        version_id=uuid4(),
        request=consumption.OntologyQuestion(
            question="换成设备 E-102 呢？",
            history=[{"role": "user", "content": "设备 E-103 的未完成工单金额是多少？"}],
        ),
        llm_client=PlanClient(payload),
    )
    metric = result.metric if "metric_id" in selection else result.function.result
    assert metric.value == 30 and metric.query.filters == {"equipment_id": "E-102"}
    assert not result.unavailable


async def test_followup_date_window_keeps_the_prior_explicit_equipment(planning_source):
    definition, _ = planning_source
    definition.metrics["open_amount"].time_property = "due_at"
    result = await consumption.answer_ontology_question(
        None,
        tenant_id=uuid4(),
        account_id="reader",
        definition=definition,
        version_id=uuid4(),
        request=consumption.OntologyQuestion(
            question="那 2026年11月 呢？",
            history=[{"role": "user", "content": "查设备 E-102 的未完成工单金额。"}],
        ),
        llm_client=PlanClient({"metric_id": "open_amount"}),
    )
    assert result.metric.value == 10 and result.metric.query.filters == {"equipment_id": "E-102"}


@pytest.mark.parametrize("period", ["上个月", "昨天"])
async def test_relative_dates_span_local_month_and_dst_boundaries(registered_sources, period):
    source = orders(registered_sources)
    source.definition.metrics["revenue"].timezone = "America/Los_Angeles"
    result = await consumption.answer_ontology_question(
        source.db,
        tenant_id=source.tenant_id,
        account_id="reader",
        definition=source.definition,
        version_id=uuid4(),
        request=consumption.OntologyQuestion(
            question=f"{period}的订单总额", observed_at=datetime(2026, 11, 2, 20, tzinfo=UTC)
        ),
        llm_client=PlanClient({"metric_id": "revenue"}),
    )
    if period == "昨天":
        assert result.metric.value == 20
        assert result.metric.query.start.isoformat() == "2026-11-01T00:00:00-07:00"
        assert result.metric.query.end.isoformat() == "2026-11-02T00:00:00-08:00"
    else:
        assert result.metric.value == 10
        assert result.metric.query.start.isoformat() == "2026-10-01T00:00:00-07:00"
