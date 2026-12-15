"""Changing the requested measure must not erase the earlier business scope."""

from datetime import UTC, datetime

import pytest

from app.rag.kg.enterprise_ontology.consumption import InvalidOntologyPlanError
from tests.test_enterprise_ontology_multi_assets import registered_sources as registered_sources
from tests.test_ontology_business_conditions import ask, orders

pytestmark = pytest.mark.asyncio


@pytest.fixture
def ledger(registered_sources):
    source = orders(registered_sources)
    metrics = source.definition.metrics
    metrics["peak_amount"] = metrics["revenue"].model_copy(
        deep=True, update={"label": "最高单笔金额", "aggregate": "max"}
    )
    return source


@pytest.mark.parametrize(
    ("question", "selection"),
    [
        ("那最高单笔金额呢？", {"metric_ids": ["revenue", "peak_amount"]}),
        ("换成最高单笔金额。", {"metric_id": "revenue", "metric_ids": ["peak_amount"]}),
        ("改为 peak_amount 呢？", {"metric_ids": ["peak_amount", "revenue"]}),
        ("只看最高单笔金额", {"metric_id": "peak_amount", "metric_ids": ["revenue"]}),
    ],
)
async def test_switch_returns_only_the_current_measure_with_prior_scope(ledger, question, selection):
    answer = await ask(
        ledger,
        question,
        {**selection, "metric_period": "current_month", "metric_query": {"filters": {"customer": "G"}}},
        ["统计本月客户 G 的订单总额。"],
    )
    readings = [*answer.metrics, *([answer.metric] if answer.metric else [])]
    assert [(r.metric, r.value) for r in readings] == [("peak_amount", 20)]
    assert readings[0].query.filters == {"customer": "G"}
    assert readings[0].query.start == datetime(2026, 11, 1, tzinfo=UTC)
    assert "订单总额" not in answer.answer
    assert not answer.unavailable


async def test_metric_switch_keeps_prior_numeric_bounds_and_group(ledger):
    answer = await ask(
        ledger,
        "那最高单笔金额呢？",
        {"metric_ids": ["revenue", "peak_amount"]},
        ["按客户分组统计金额低于 20 元的订单总额。"],
    )
    readings = [*answer.metrics, *([answer.metric] if answer.metric else [])]
    assert len(readings) == 1
    assert readings[0].metric == "peak_amount"
    assert [(g.dimensions, g.value) for g in readings[0].groups] == [({"customer": "G"}, 10)]


@pytest.mark.parametrize(
    "question",
    ["那订单总额和最高单笔金额呢？", "再加上最高单笔金额呢？", "同时列出最高单笔金额。", "那只看客户 G 呢？"],
)
async def test_additive_or_scope_only_followup_keeps_both_metrics(ledger, question):
    result = await ask(
        ledger,
        question,
        {"metric_ids": ["revenue", "peak_amount"]},
        ["查询本月的订单总额和最高单笔金额。" if "只看" in question else "查询本月的订单总额。"],
    )
    assert {r.metric: r.value for r in result.metrics} == {"revenue": 37, "peak_amount": 20}
    assert all(r.query.start == datetime(2026, 11, 1, tzinfo=UTC) for r in result.metrics)
    assert not result.unavailable


async def test_ambiguous_metric_name_still_requires_a_choice(ledger):
    ledger.definition.metrics["other_peak"] = ledger.definition.metrics["peak_amount"].model_copy(deep=True)
    answer = await ask(
        ledger,
        "那最高单笔金额呢？",
        {"metric_candidates": ["peak_amount", "other_peak"]},
        ["统计本月客户 G 的订单总额。"],
    )
    assert not answer.metric and not answer.metrics
    assert set(answer.metric_choices) == {"peak_amount", "other_peak"}


@pytest.mark.parametrize(("field", "clause"), [("amount", "金额低于 20 元"), ("customer", "客户 G")])
@pytest.mark.parametrize("selection", [{"metric_ids": ["revenue", "peak_amount"]}, {"metric_id": "peak_amount"}])
async def test_metric_switch_cannot_silently_lose_an_unsupported_filter(ledger, field, clause, selection):
    ledger.definition.metrics["peak_amount"].allowed_filters.remove(field)
    with pytest.raises(InvalidOntologyPlanError):
        await ask(
            ledger,
            "那最高单笔金额呢？",
            selection,
            [f"查询{clause}的订单总额。"],
        )


async def test_metric_switch_cannot_hide_unknown_catalogue_entries(ledger):
    with pytest.raises(InvalidOntologyPlanError):
        await ask(
            ledger,
            "那最高单笔金额呢？",
            {"metric_ids": ["unknown", "peak_amount"]},
            ["统计本月客户 G 的订单总额。"],
        )


@pytest.mark.parametrize("grouped", [False, True])
async def test_one_customer_filter_only_groups_when_requested(ledger, grouped):
    first = ("按客户分组，" if grouped else "") + "查金额至少 10 元的订单总额。"
    answer = await ask(
        ledger,
        "换成客户 G 呢？",
        {"metric_ids": ["revenue"], "metric_query": {"group_by": ["customer"]}},
        [first, "其中客户 H 的呢？"],
    )
    [reading] = answer.metrics
    assert reading.complete and reading.query.filters == {"customer": "G"}
    if grouped:
        assert [(row.dimensions, row.value) for row in reading.groups] == [({"customer": "G"}, 30)]
    else:
        assert reading.groups is None
        assert reading.value == 30
