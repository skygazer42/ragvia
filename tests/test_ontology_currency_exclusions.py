"""Ground colloquial monetary exclusions before calculating authorized ledger totals."""

import sqlite3
from contextlib import closing
from datetime import UTC, datetime

import pytest

from app.rag.kg.enterprise_ontology import consumption
from app.services.tables.store_paths import table_store_path
from tests.test_enterprise_ontology_multi_assets import registered_sources as registered_sources
from tests.test_ontology_business_conditions import ask, orders

pytestmark = pytest.mark.asyncio

_QUESTION = "把不到 30 块的单子去掉，这个月总共卖了多少钱？"


@pytest.fixture
def currency_orders(registered_sources):
    source = registered_sources
    for document in source.documents:
        path = table_store_path(tenant_id=source.tenant_id, dataset_id=source.dataset.id, document_id=document.id)
        with closing(sqlite3.connect(path)) as connection, connection:
            connection.execute("UPDATE sheet_0 SET amount = CASE id WHEN 'A' THEN 29 WHEN 'B' THEN 30 ELSE 40 END")
    path = table_store_path(
        tenant_id=source.tenant_id, dataset_id=source.dataset.id, document_id=source.documents[0].id
    )
    with closing(sqlite3.connect(path)) as connection, connection:
        connection.executemany(
            "INSERT INTO sheet_0 VALUES (?, ?, 'G', 35, ?, ?)",
            [
                ("OLD", 90, "2026-10-31T00:00:00Z", "reader"),
                ("HIDDEN", 500, "2026-11-02T00:00:00Z", "other"),
            ],
        )
    source = orders(source)
    source.definition.object_types["order"].label = "订单"
    source.definition.object_types["order"].aliases = ["单子"]
    amount = source.definition.object_types["order"].properties["amount"]
    amount.unit = "元"
    amount.unit_aliases = ["块", "块钱"]
    source.definition.metrics["revenue"].unit = "元"
    return source


def revenue_plan(operator="ge", value=30):
    return {
        "metric_id": "revenue",
        "metric_query": {"conditions": [{"field": "amount", "operator": operator, "values": [value]}]},
        "metric_period": "current_month",
    }


def assert_total(result, expected, comparisons):
    assert result.metric is not None and result.metric.complete
    assert result.metric.value == expected, result.metric.query
    assert not result.unavailable
    assert [item.model_dump() for item in result.metric.query.conditions] == [
        {"field": "amount", "operator": operator, "values": [value]} for operator, value in comparisons
    ]
    assert result.metric.query.start == datetime(2026, 11, 1, tzinfo=UTC)
    assert result.metric.query.end == datetime(2026, 12, 1, tzinfo=UTC)


@pytest.mark.parametrize(
    "question",
    [
        _QUESTION,
        "把低于30元的单子去掉，这个月总共卖了多少钱？",
        "排除不足 30 元的订单，这个月总共卖了多少钱？",
        "剔除不到30块的订单，这个月总共卖了多少钱？",
        "这个月总共卖了多少钱？把不到30块的单子去掉。",
        "把金额不到 30 块钱的单子去掉，这个月总共卖了多少钱？",
        "去掉低于30元的订单，这个月总共卖了多少钱？",
        "把不到三十块的订单去掉，这个月总共卖了多少钱？",
        "把不到 30 块的 订单 去掉，这个月总共卖了多少钱？",
    ],
)
async def test_colloquial_currency_exclusion_keeps_the_inclusive_boundary(currency_orders, question):
    result = await ask(currency_orders, question, revenue_plan())
    assert_total(result, 70, [("ge", 30)])
    assert result.metric.query.filters == {}


@pytest.mark.parametrize(
    "payload",
    [
        {"metric_id": "revenue"},
        revenue_plan("lt"),
        revenue_plan("ge", 300),
        {"metric_id": "revenue", "metric_query": {"filters": {"amount": 30}}},
    ],
)
async def test_language_controls_missing_inverted_and_stale_model_cutoffs(currency_orders, payload):
    result = await ask(currency_orders, _QUESTION, payload)
    assert_total(result, 70, [("ge", 30)])
    assert result.metric.query.filters == {}


@pytest.mark.parametrize(
    ("clause", "expected", "operator"),
    [
        ("把金额不到30块的单子去掉", 70, "ge"),
        ("排除不到30块的单子去掉", 70, "ge"),
        ("剔除金额低于30元的订单去掉", 70, "ge"),
        ("排除金额不低于30元的订单", 29, "lt"),
        ("金额不到30元的订单", 29, "lt"),
    ],
)
async def test_exclusion_is_applied_once_and_plain_comparisons_keep_their_direction(
    currency_orders, clause, expected, operator
):
    result = await ask(currency_orders, clause + "，这个月总共卖了多少钱？", {"metric_id": "revenue"})
    assert_total(result, expected, [(operator, 30)])


@pytest.mark.parametrize("label", [None, "金额"])
async def test_declared_unit_survives_renaming_the_property_or_label(currency_orders, label):
    obj = currency_orders.definition.object_types["order"]
    obj.properties["amount"].label = label
    if label is not None:
        obj.properties["total"] = obj.properties.pop("amount")
        binding = currency_orders.definition.bindings[0]
        binding.columns["total"] = binding.columns.pop("amount")
        metric = currency_orders.definition.metrics["revenue"]
        metric.property = "total"
        metric.allowed_filters = ["total" if field == "amount" else field for field in metric.allowed_filters]
    result = await ask(currency_orders, _QUESTION, {"metric_id": "revenue"})
    assert result.metric is not None and result.metric.complete and result.metric.value == 70
    assert [(item.field, item.operator, item.values) for item in result.metric.query.conditions] == [
        ("amount" if label is None else "total", "ge", [30])
    ]


@pytest.mark.parametrize("label", ["退款金额", "单价"])
@pytest.mark.parametrize("second_filter_allowed", [True, False])
@pytest.mark.parametrize("payload", [revenue_plan(), {"metric_id": "revenue"}])
async def test_implicit_currency_never_selects_between_monetary_fields(
    currency_orders, second_filter_allowed, payload, label
):
    currency_orders.definition.object_types["order"].properties["threshold"].label = label
    currency_orders.definition.object_types["order"].properties["threshold"].unit = "元"
    currency_orders.definition.object_types["order"].properties["threshold"].unit_aliases = ["块"]
    if not second_filter_allowed:
        currency_orders.definition.metrics["revenue"].allowed_filters.remove("threshold")
    with pytest.raises(consumption.InvalidOntologyPlanError):
        await ask(currency_orders, _QUESTION, payload)


async def test_explicit_amount_is_still_usable_when_another_monetary_field_exists(currency_orders):
    currency_orders.definition.object_types["order"].properties["threshold"].label = "退款金额"
    currency_orders.definition.object_types["order"].properties["threshold"].unit = "元"
    currency_orders.definition.object_types["order"].properties["threshold"].unit_aliases = ["块"]
    result = await ask(currency_orders, "把金额不到30块的单子去掉，这个月总共卖了多少钱？", {"metric_id": "revenue"})
    assert_total(result, 70, [("ge", 30)])


@pytest.mark.parametrize("payload", [revenue_plan(), {"metric_id": "revenue"}])
async def test_currency_exclusion_respects_the_metric_filter_permission(currency_orders, payload):
    currency_orders.definition.metrics["revenue"].allowed_filters.remove("amount")
    with pytest.raises(consumption.InvalidOntologyPlanError):
        await ask(currency_orders, _QUESTION, payload)


@pytest.mark.parametrize("payload", [revenue_plan(), {"metric_id": "revenue"}])
async def test_declared_nonmonetary_meaning_prevents_inference_from_the_field_name(currency_orders, payload):
    prop = currency_orders.definition.object_types["order"].properties["amount"]
    prop.label = "数量"
    prop.unit = "件"
    prop.unit_aliases = []
    currency_orders.definition.metrics["revenue"].unit = None
    with pytest.raises(consumption.InvalidOntologyPlanError):
        await ask(currency_orders, _QUESTION, payload)


@pytest.mark.parametrize("extra", ["comparison", "filter"])
async def test_a_valid_currency_exclusion_does_not_authorize_unrelated_model_predicates(currency_orders, extra):
    payload = revenue_plan()
    if extra == "comparison":
        payload["metric_query"]["conditions"].append({"field": "threshold", "operator": "ge", "values": [30]})
    else:
        payload["metric_query"]["filters"] = {"customer": "Z"}
    with pytest.raises(consumption.InvalidOntologyPlanError):
        await ask(currency_orders, _QUESTION, payload)


@pytest.mark.parametrize(
    "clause",
    [
        "把不到30件的单子去掉",
        "把不到30笔的单子去掉",
        "把不到30%的单子去掉",
        "把不到30块砖的单子去掉",
        "把编号不到30的单子去掉",
        "预算不到30块",
        "运费不到30元的单子去掉",
        "30块预算已记录",
    ],
)
async def test_other_units_and_unrelated_numbers_cannot_authorize_an_amount_filter(currency_orders, clause):
    with pytest.raises(consumption.InvalidOntologyPlanError):
        await ask(currency_orders, clause + "，这个月总共卖了多少钱？", revenue_plan())


@pytest.mark.parametrize(
    ("question", "expected", "comparisons", "customer"),
    [
        ("且金额低于40元呢？", 30, [("ge", 30), ("lt", 40)], True),
        ("再排除不到40块的单子。", 40, [("ge", 30), ("ge", 40)], True),
        ("改成金额至少40元呢？", 40, [("ge", 40)], True),
        ("不限金额，其他条件不变。", 99, [], True),
        ("重新查询本月订单总额。", 99, [], False),
        ("本月订单总额是多少？", 99, [], False),
    ],
)
async def test_currency_exclusions_follow_existing_conversation_scope(
    currency_orders, question, expected, comparisons, customer
):
    result = await ask(currency_orders, question, {"metric_id": "revenue"}, ["客户 G，" + _QUESTION])
    assert_total(result, expected, comparisons)
    assert result.metric.query.filters == ({"customer": "G"} if customer else {})
