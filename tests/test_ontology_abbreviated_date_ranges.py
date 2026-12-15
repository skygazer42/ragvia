"""Replay calendar ranges through planning and real, isolated metric SQL."""

import sqlite3
from contextlib import closing
from datetime import UTC, datetime
from types import SimpleNamespace
from uuid import uuid4

import pytest

from app.rag.kg.enterprise_ontology import consumption, metrics
from app.rag.kg.enterprise_ontology.definition import OntologyDefinition
from tests.test_enterprise_ontology_question_planning import PlanClient

_OBSERVED_AT = datetime(2026, 12, 15, tzinfo=UTC)
_RECORDED_WINDOW = {"start": "2026-11-03T00:00:00Z", "end": "2026-11-11T00:00:00Z"}


@pytest.fixture
def date_ledger(monkeypatch):
    definition = OntologyDefinition.model_validate(
        {
            "schema_version": 1,
            "ontology": "calendar_orders",
            "object_types": {
                "order": {
                    "key": ["id"],
                    "properties": {"id": "string", "created_at": "datetime", "amount": "number", "status": "string"},
                }
            },
            "bindings": [
                {
                    "object_type": "order",
                    "role": "primary",
                    "asset_id": "ops.orders",
                    "identity_columns": ["id"],
                    "row_access_column": "visible_to",
                    "columns": {"id": "id", "created_at": "created_at", "amount": "amount", "status": "status"},
                }
            ],
            "metrics": {
                "total": {
                    "object_type": "order",
                    "property": "amount",
                    "aggregate": "sum",
                    "time_property": "created_at",
                    "required_filters": {"status": "OPEN"},
                    "label": "订单总额",
                }
            },
        }
    )
    with closing(sqlite3.connect(":memory:")) as connection:
        connection.execute("CREATE TABLE orders(id TEXT, created_at TEXT, amount REAL, status TEXT, visible_to TEXT)")
        connection.executemany(
            "INSERT INTO orders VALUES (?, ?, ?, 'OPEN', 'reader')",
            [
                ("before", "2026-11-02T23:59:59+00:00", 1000),
                ("K09", "2026-11-03T00:00:00+00:00", 20),
                ("K10", "2026-11-04T12:00:00+00:00", 31),
                ("K11", "2026-11-06T12:00:00+00:00", 32),
                ("K12", "2026-11-08T12:00:00+00:00", 41),
                ("K13", "2026-11-10T00:00:00+00:00", 43),
                ("K14", "2026-11-10T23:59:59+00:00", 47),
                ("after", "2026-11-11T00:00:00+00:00", 10000),
            ],
        )
        connection.executemany(
            "INSERT INTO orders VALUES (?, '2026-11-05T00:00:00+00:00', ?, ?, ?)",
            [("closed", 100000, "CLOSED", "reader"), ("hidden", 1000000, "OPEN", "other")],
        )
        calls = []

        def snapshot(_db, **_kwargs):
            return (
                SimpleNamespace(dataset_id=uuid4(), updated_at=_OBSERVED_AT),
                SimpleNamespace(table_id="orders", sql_table="orders", truncated=False),
                {"id", "created_at", "amount", "status", "visible_to"},
            )

        def query(**kwargs):
            calls.append(kwargs)
            return {"rows": connection.execute(kwargs["sql"], kwargs["parameters"]).fetchall(), "truncated": False}

        monkeypatch.setattr(metrics, "authorized_snapshot", snapshot)
        monkeypatch.setattr(metrics, "run_table_query", query)
        yield definition, connection, calls


def _execute(definition, request, plan):
    return consumption.execute_question_plan(
        None,
        definition=definition,
        tenant_id=uuid4(),
        account_id="reader",
        version_id=uuid4(),
        request=request,
        plan=plan,
    )


def test_q15_recorded_multi_metric_plan_keeps_both_endpoints(date_ledger):
    definition, _, calls = date_ledger
    request = consumption.OntologyQuestion(
        question="统计 2026 年 11 月 3 日至 11 月 10 日（含首尾两天）的订单总额。", observed_at=_OBSERVED_AT
    )
    result = _execute(
        definition,
        request,
        consumption.QuestionPlan.model_validate({"metric_ids": ["total"], "metric_query": _RECORDED_WINDOW}),
    )
    assert result.unavailable == []
    assert len(result.metrics) == 1
    reading = result.metrics[0]
    assert reading.complete and reading.value == 214
    assert reading.query.start.isoformat() == "2026-11-03T00:00:00+00:00"
    assert reading.query.end.isoformat() == "2026-11-11T00:00:00+00:00"
    assert len(calls) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "dates",
    [
        "2026 年 11 月 3 日至 11 月 10 日",
        "2026年11月3日到10日",
        "2026年11月3日～11月10日",
        "2026-11-03 至 11 月 10 日",
        "2026年11月3日至2026-11-10",
        "2026-11-03 至 2026 年 11 月 10 日",
        "2026/11/03 至 2026/11/10",
        "2026-11-03 through 2026-11-10",
    ],
)
async def test_single_metric_planning_grounds_full_and_abbreviated_ranges(date_ledger, dates):
    definition, _, _ = date_ledger
    request = consumption.OntologyQuestion(question=f"统计 {dates}（含首尾两天）的订单总额。", observed_at=_OBSERVED_AT)
    plan = await consumption.plan_question(
        definition,
        request,
        PlanClient(
            {"metric_id": "total", "metric_query": {"start": "2026-12-01T00:00:00Z", "end": "2027-01-01T00:00:00Z"}}
        ),
    )
    result = _execute(definition, request, plan)
    assert result.unavailable == []
    assert result.metric.complete and result.metric.value == 214
    assert result.metric.query.start.isoformat() == "2026-11-03T00:00:00+00:00"
    assert result.metric.query.end.isoformat() == "2026-11-11T00:00:00+00:00"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "dates",
    [
        "2026年11月10日至11月3日",
        "2026年11月10日至3日",
        "2026年11月3日至11月31日",
        "2026年11月3日至31日",
        "2026年11月3日至13月1日",
        "2026年12月30日至1月2日",
        "2026-11-10 至 2026-11-03",
    ],
)
async def test_invalid_or_reversed_endpoints_never_become_a_single_day(date_ledger, dates):
    definition, _, calls = date_ledger
    with pytest.raises(consumption.InvalidOntologyPlanError):
        await consumption.plan_question(
            definition,
            consumption.OntologyQuestion(question=f"统计 {dates} 的订单总额。", observed_at=_OBSERVED_AT),
            PlanClient({"metric_id": "total", "metric_query": _RECORDED_WINDOW}),
        )
    assert calls == []


@pytest.mark.parametrize(
    ("zone", "dates", "start", "end"),
    [
        ("Asia/Shanghai", "2026年11月3日至10日", "2026-11-03T00:00:00+08:00", "2026-11-11T00:00:00+08:00"),
        ("America/New_York", "2026年11月1日至2日", "2026-11-01T00:00:00-04:00", "2026-11-03T00:00:00-05:00"),
        ("UTC", "2026年10月30日至11月2日", "2026-10-30T00:00:00+00:00", "2026-11-03T00:00:00+00:00"),
        ("UTC", "2026年12月30日至2027年1月2日", "2026-12-30T00:00:00+00:00", "2027-01-03T00:00:00+00:00"),
        ("UTC", "2026年11月3日至3日", "2026-11-03T00:00:00+00:00", "2026-11-04T00:00:00+00:00"),
    ],
)
def test_exclusive_end_uses_the_metric_calendar_and_only_explicit_year_carry(date_ledger, zone, dates, start, end):
    definition, connection, _ = date_ledger
    definition.metrics["total"].timezone = zone
    connection.execute("DELETE FROM orders")
    first = datetime.fromisoformat(start).astimezone(UTC)
    after = datetime.fromisoformat(end).astimezone(UTC)
    connection.executemany(
        "INSERT INTO orders VALUES (?, ?, ?, 'OPEN', 'reader')",
        [("first", first.isoformat(), 20), ("after", after.isoformat(), 1000)],
    )
    result = _execute(
        definition,
        consumption.OntologyQuestion(question=f"统计 {dates} 的订单总额。", observed_at=_OBSERVED_AT),
        consumption.QuestionPlan.model_validate({"metric_ids": ["total"], "metric_query": _RECORDED_WINDOW}),
    )
    assert result.unavailable == []
    reading = result.metrics[0]
    assert reading.complete and reading.value == 20
    assert reading.query.start.isoformat() == start
    assert reading.query.end.isoformat() == end
