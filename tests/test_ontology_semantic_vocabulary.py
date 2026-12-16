"""Equivalent public answers under renamed business schemas and explicit units."""

from datetime import UTC, datetime
from uuid import uuid4

import pytest
from pydantic import ValidationError

from app.rag.kg.enterprise_ontology import consumption
from app.rag.kg.enterprise_ontology.definition import OntologyDefinition, PropertyDefinition
from tests.test_enterprise_ontology_multi_assets import registered_sources as registered_sources
from tests.test_enterprise_ontology_question_planning import PlanClient
from tests.test_ontology_business_conditions import ask, orders


@pytest.fixture
def ledger(registered_sources):
    source = orders(registered_sources)
    obj = source.definition.object_types["order"]
    obj.label = "报表"
    obj.aliases = ["记录"]
    obj.properties["customer"].label = "站点"
    obj.properties["amount"].label = "读数"
    metric = source.definition.metrics["revenue"]
    metric.label = "累计读数"
    metric.unit = "千瓦时"
    return source


def renamed(source):
    data = source.definition.model_dump(mode="json", by_alias=True)
    obj = data["object_types"].pop("order")
    data["object_types"]["meter"] = obj
    binding = data["bindings"][0]
    binding["object_type"] = "meter"
    for old, new in (("customer", "d07"), ("amount", "m18")):
        obj["properties"][new] = obj["properties"].pop(old)
        binding["columns"][new] = binding["columns"].pop(old)
    metric = data["metrics"].pop("revenue")
    metric.update(object_type="meter", property="m18", dimensions=["d07"], allowed_filters=["m18", "d07"])
    data["metrics"]["rolling"] = metric
    for key in ("functions", "rules", "relations", "relation_bindings"):
        data.pop(key, None)
    return data


async def direct(source, question):
    return await consumption.answer_ontology_question(
        source.db,
        tenant_id=source.tenant_id,
        version_id=uuid4(),
        account_id="reader",
        definition=source.definition,
        request=consumption.OntologyQuestion(question=question, observed_at=datetime(2026, 11, 23, tzinfo=UTC)),
        llm_client=PlanClient(),
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "question", ["查一下站点 G 的累计读数。", "请查询站点 G 的累计读数。", "累计读数是多少？", "本月的累计读数是多少？"]
)
async def test_clear_label_and_request_words_do_not_need_inference(ledger, question):
    ledger.definition = OntologyDefinition.model_validate(renamed(ledger))
    answer = await direct(ledger, question)
    assert answer.metric.metric == "rolling" and answer.metric.value == 37
    if "本月" in question:
        assert answer.metric.query.start == datetime(2026, 11, 1, tzinfo=UTC)
    if "站点" in question:
        assert answer.metric.query.filters == {"d07": "G"}


@pytest.mark.asyncio
async def test_portable_aliases_filters_and_grouping(ledger):
    data = renamed(ledger)
    fields = data["object_types"]["meter"]["properties"]
    fields["m18"].update(aliases=["用量"], unit="千瓦时", unit_aliases=["度"])
    fields["d07"].update(aliases=["分区"])
    data["metrics"]["rolling"].update(aliases=["用量合计"])
    ledger.definition = OntologyDefinition.model_validate(data)
    answer = await direct(ledger, "请查询分区 G 的用量合计，用量至少 10 度。")
    assert answer.metric.value == 30
    assert answer.metric.query.filters == {"d07": "G"}
    by_group = await direct(ledger, "按分区分组统计用量合计。")
    assert [(row.dimensions, row.value) for row in by_group.metric.groups] == [({"d07": "G"}, 37)]
    assert (
        "度" in ledger.definition.model_dump(mode="json")["object_types"]["meter"]["properties"]["m18"]["unit_aliases"]
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("unit", ["千瓦时", "升", "件", "米"])
async def test_unambiguous_measurement_exclusion_uses_declared_unit(ledger, unit):
    data = renamed(ledger)
    data["metrics"]["rolling"]["unit"] = unit
    ledger.definition = OntologyDefinition.model_validate(data)
    answer = await ask(ledger, f"把不到10{unit}的记录去掉，累计读数是多少？", {"metric_id": "rolling"})
    assert answer.metric.value == 30
    assert [(p.field, p.operator, p.values) for p in answer.metric.query.conditions] == [("m18", "ge", [10])]


@pytest.mark.asyncio
async def test_unrelated_language_must_not_be_discarded_by_fast_path(ledger):
    for q in ("请不要查询累计读数", "累计读数增长了吗？", "累计读数和另一个未知指标", "比上期多多少累计读数？"):
        client = PlanClient({"metric_candidates": ["revenue"]})
        plan = await consumption.plan_question(ledger.definition, consumption.OntologyQuestion(question=q), client)
        assert client.calls == 1 and not plan.metric_id


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("expression", "expected"),
    [
        ("读数至少10千瓦时", 30),
        ("读数至少10kWh", 30),
        ("读数在7度到10度之间", 17),
        ("读数至少7度且低于20度", 17),
        ("读数10度以上", 30),
        ("读数为7度或20度", 27),
    ],
)
async def test_units_are_distinct_from_numeric_multipliers(ledger, expression, expected):
    prop = ledger.definition.object_types["order"].properties["amount"]
    prop.unit = "千瓦时"
    prop.unit_aliases = ["度", "kWh"]
    answer = await direct(ledger, f"查{expression}的累计读数")
    assert answer.metric.complete and answer.metric.value == expected


@pytest.mark.asyncio
async def test_same_unit_rejects_implicit_filter_but_allows_explicit_label(ledger):
    obj = ledger.definition.object_types["order"]
    obj.properties["threshold"].unit = "千瓦时"
    with pytest.raises(consumption.InvalidOntologyPlanError):
        await ask(ledger, "把不到10千瓦时的记录去掉，累计读数是多少？", {"metric_id": "revenue"})
    exact = await ask(ledger, "把读数不到10千瓦时的记录去掉，累计读数是多少？", {"metric_id": "revenue"})
    assert exact.metric.value == 30


@pytest.mark.asyncio
async def test_unknown_unit_or_unrelated_object_does_not_ground_model_cutoff(ledger):
    for clause in ("不到10公斤的记录", "不到10千瓦时的其他对象"):
        with pytest.raises(consumption.InvalidOntologyPlanError):
            await ask(
                ledger,
                f"把{clause}去掉，累计读数是多少？",
                {
                    "metric_id": "revenue",
                    "metric_query": {"conditions": [{"field": "amount", "operator": "ge", "values": [10]}]},
                },
            )


def test_legacy_serialization_and_unit_contract():
    prop = PropertyDefinition(type="integer")
    assert not {"aliases", "unit", "unit_aliases"}.intersection(prop.model_dump())
    with pytest.raises(ValidationError):
        PropertyDefinition(type="integer", unit_aliases=["件"])
    with pytest.raises(ValidationError):
        PropertyDefinition(type="string", unit="升")


@pytest.mark.asyncio
async def test_relation_dimension_uses_mapped_keys_instead_of_field_spelling(ledger):
    data = renamed(ledger)
    data["object_types"]["location"] = {
        "label": "节点",
        "key": ["pk"],
        "properties": {"pk": "string"},
    }
    data["bindings"].append(
        {
            "role": "primary",
            "asset_id": "region.directory",
            "object_type": "location",
            "columns": {"pk": "opaque"},
            "identity_columns": ["opaque"],
        }
    )
    data["relations"] = {"linked": {"from": "meter", "to": "location", "cardinality": "many_to_one"}}
    data["relation_bindings"] = {"linked": {"source_columns": ["customer"], "target_columns": ["opaque"]}}
    ledger.definition = OntologyDefinition.model_validate(data)
    grouped = await direct(ledger, "按节点分组统计累计读数。")
    assert [(g.dimensions, g.value) for g in grouped.metric.groups] == [({"d07": "G"}, 37)]


@pytest.mark.asyncio
async def test_unrelated_catalogue_entries_are_excluded_from_model_and_rejected_on_return():
    from tests.test_ontology_planning_catalogue_scale import _catalogue

    definition = _catalogue(150)

    class Selector:
        async def chat_with_schema(self, messages, *, response_schema, **kwargs):
            items = response_schema["properties"]["metric_ids"]["items"]["enum"]
            assert "m_20" in items and "m_88" not in items
            assert "Reading88" not in messages[0].content
            return {"metric_id": "m_88"}

    with pytest.raises(consumption.InvalidOntologyPlanError):
        await consumption.plan_question(
            definition, consumption.OntologyQuestion(question="帮我分析 Reading20 的异常趋势"), Selector()
        )
