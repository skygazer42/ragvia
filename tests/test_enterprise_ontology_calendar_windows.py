"""End-to-end calendar windows for published metrics, functions and follow-ups."""

import sqlite3
from datetime import UTC, datetime
from uuid import uuid4
from zoneinfo import ZoneInfo

import pytest

from app.rag.kg.enterprise_ontology import consumption
from app.rag.kg.enterprise_ontology.metrics import MetricQuery, compile_snapshot_metric
from tests.test_enterprise_ontology_question_planning import PlanClient
from tests.test_enterprise_ontology_question_planning import planning_definition as planning_definition
from tests.test_enterprise_ontology_question_planning import planning_source as planning_source


async def _answer(definition, question, payload, *, previous=None):
    request = consumption.OntologyQuestion.model_validate(
        {
            "question": question,
            "observed_at": datetime(2026, 11, 23, 12, tzinfo=UTC),
            "history": [{"role": "user", "content": previous}] if previous else [],
        }
    )
    return await consumption.answer_ontology_question(
        None,
        tenant_id=uuid4(),
        account_id="reader",
        version_id=uuid4(),
        definition=definition,
        request=request,
        llm_client=PlanClient(payload),
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "dates",
    [
        "2026-11-20 至 2026-11-20",
        "2026年11月20日到2026年11月20日",
        "2026/11/20 至 2026/11/20",
    ],
)
@pytest.mark.parametrize("model_window", [None, {"start": "2026-12-01T00:00:00Z", "end": "2027-01-01T00:00:00Z"}])
async def test_all_metrics_honor_the_same_requested_calendar_days_in_their_own_timezones(
    planning_source, dates, model_window
):
    definition, _ = planning_source
    definition.metrics["open_amount"].time_property = "due_at"
    definition.metrics["open_amount"].timezone = "Asia/Shanghai"
    definition.metrics["overdue_count"].timezone = "America/Los_Angeles"
    result = await _answer(
        definition,
        f"查设备 E-102 在 {dates} 的未完成工单金额和逾期工单数。",
        {"metric_ids": ["open_amount", "overdue_count"], "metric_query": model_window},
    )
    assert result.unavailable == []
    amounts = {item.metric: item for item in result.metrics}
    assert amounts["open_amount"].value == 10
    assert amounts["overdue_count"].value == 0
    assert amounts["open_amount"].query.start.isoformat() == "2026-11-20T00:00:00+08:00"
    assert amounts["overdue_count"].query.end.isoformat() == "2026-11-21T00:00:00-08:00"


@pytest.mark.asyncio
@pytest.mark.parametrize("selection", [{"metric_id": "open_amount"}, {"function_id": "sum_open_amount"}])
async def test_unrequested_comparison_cannot_replace_an_explicit_day_window(planning_source, selection):
    definition, _ = planning_source
    definition.metrics["open_amount"].time_property = "due_at"
    result = await _answer(
        definition,
        "查询设备 E-102 在 2026-11-20 至 2026-11-20 的未完成工单金额。",
        {
            **selection,
            "metric_query": {
                "start": "2026-12-01T00:00:00Z",
                "end": "2027-01-01T00:00:00Z",
                "comparison": {"start": "2026-09-01T00:00:00Z", "end": "2026-10-01T00:00:00Z"},
            },
        },
    )
    metric = result.metric if result.metric is not None else result.function.result
    assert result.unavailable == []
    assert metric.value == 10 and metric.comparison is None
    assert metric.query.start.date().isoformat() == "2026-11-20"


@pytest.mark.asyncio
@pytest.mark.parametrize("time_hint", [None, {"start": "2026-12-01T00:00:00Z", "end": "2027-01-01T00:00:00Z"}])
async def test_this_month_is_computed_from_the_request_not_an_arbitrary_model_timestamp(planning_source, time_hint):
    definition, _ = planning_source
    definition.metrics["open_amount"].time_property = "due_at"
    definition.metrics["open_amount"].timezone = "America/Los_Angeles"
    result = await _answer(
        definition,
        "查设备 E-102 本月的未完成工单金额。",
        {"metric_id": "open_amount", "metric_query": time_hint},
    )
    assert result.unavailable == []
    assert result.metric.value == 10
    assert result.metric.query.start.isoformat() == "2026-11-01T00:00:00-07:00"
    assert result.metric.query.end.isoformat() == "2026-12-01T00:00:00-08:00"


@pytest.mark.asyncio
async def test_an_explicit_all_time_request_drops_the_previous_month(planning_source):
    definition, _ = planning_source
    result = await _answer(
        definition,
        "改为查询设备 E-102 的未完成工单金额，不限时间。",
        {"metric_id": "open_amount", "metric_period": "current_month"},
        previous="查本月逾期工单数。",
    )
    assert not result.unavailable and result.metric.value == 30
    assert result.metric.query.start is result.metric.query.end is None


@pytest.mark.asyncio
async def test_unavailable_multiple_metrics_are_explained_once_each(planning_source):
    definition, _ = planning_source
    result = await _answer(
        definition,
        "查设备 E-102 在 2026-11-19 至 2026-11-20 的未完成工单金额和逾期工单数。",
        {"metric_ids": ["open_amount", "overdue_count"]},
    )
    assert len(result.metrics) == 1 and result.metrics[0].value == 1
    assert len(result.unavailable) == 1 and result.answer.count(result.unavailable[0]) == 1


@pytest.mark.parametrize("dialect", ["sqlite", "mysql"])
@pytest.mark.parametrize("zone", ["America/Los_Angeles", "Asia/Shanghai", "UTC"])
@pytest.mark.parametrize("before", [False, True])
def test_date_properties_stay_on_the_business_calendar_day(planning_definition, dialect, zone, before):
    definition = planning_definition
    definition.object_types["work_order"].properties["due_at"].type = "date"
    metric = definition.metrics["open_amount"]
    metric.time_property = "due_at"
    metric.timezone = zone
    metric.before_observation = before
    local = ZoneInfo(zone)
    if before:
        query = MetricQuery(observed_at=datetime(2026, 11, 1, 15, 30, tzinfo=local).astimezone(UTC))
    else:
        query = MetricQuery(
            start=datetime(2026, 11, 1, tzinfo=local).astimezone(UTC),
            end=datetime(2026, 11, 2, tzinfo=local).astimezone(UTC),
        )
    sql, parameters = compile_snapshot_metric(
        definition, "open_amount", "orders", query, account_id="reader", dialect=dialect
    )
    with sqlite3.connect(":memory:") as db:
        db.execute("CREATE TABLE orders(deadline DATE, amount REAL, state TEXT, visible_to TEXT)")
        db.executemany(
            "INSERT INTO orders VALUES (?, ?, 'OPEN', 'reader')",
            [("2026-10-31", 40), ("2026-11-01", 10), ("2026-11-02", 20)],
        )
        [value] = db.execute(sql.replace("%s", "?"), parameters).fetchone()
    assert value == (40 if before else 10)
