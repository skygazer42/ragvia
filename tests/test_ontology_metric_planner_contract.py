"""Public query behavior on renamed measurements with no industry conventions."""

import json
from datetime import UTC, datetime
from uuid import uuid4

import pytest

from app.rag.kg.enterprise_ontology import consumption
from app.rag.kg.enterprise_ontology.definition import OntologyDefinition
from tests.test_enterprise_ontology_multi_assets import registered_sources as registered_sources
from tests.test_enterprise_ontology_question_planning import PlanClient
from tests.test_ontology_business_conditions import orders
from tests.test_ontology_semantic_vocabulary import renamed

pytestmark = pytest.mark.asyncio


@pytest.fixture
def observation(registered_sources):
    source = orders(registered_sources)
    data = renamed(source)
    obj = data["object_types"]["meter"]
    obj["label"] = "采样记录"
    obj["properties"]["m18"].update(label="长度", unit="厘米", unit_aliases=["cm"])
    obj["properties"]["d07"].update(label="系列", aliases=["批组"])
    metric = data["metrics"]["rolling"]
    metric.update(label="累计长度", unit="厘米")
    data["metrics"]["p86"] = {**metric, "label": "峰值长度", "aliases": ["长度峰值"], "aggregate": "max"}
    data["metrics"]["z03"] = {**metric, "label": "平均长度", "aggregate": "avg"}
    source.definition = OntologyDefinition.model_validate(data)
    return source


async def answer(source, text, client):
    return await consumption.answer_ontology_question(
        source.db,
        definition=source.definition,
        tenant_id=source.tenant_id,
        account_id="reader",
        version_id=uuid4(),
        request=consumption.OntologyQuestion(question=text, observed_at=datetime(2026, 11, 25, tzinfo=UTC)),
        llm_client=client,
    )


@pytest.mark.parametrize(
    "question",
    [
        "帮我查一下系列 G 的累计长度和峰值长度。",
        "查询累计长度、长度峰值。",
        "请同时统计本月的累计长度和峰值长度。",
    ],
)
async def test_conjunction_of_fully_named_metrics_needs_no_model(observation, question):
    result = await answer(observation, question, PlanClient())
    assert {r.metric: r.value for r in result.metrics} == {"rolling": 37, "p86": 20}
    assert not result.unavailable
    if "系列" in question:
        assert all(r.query.filters == {"d07": "G"} for r in result.metrics)
    if "本月" in question:
        assert all(r.query.start == datetime(2026, 11, 1, tzinfo=UTC) for r in result.metrics)


@pytest.mark.parametrize(
    "text",
    [
        "各批组的累计长度分别是多少？",
        "按系列汇总累计长度。",
        "请把累计长度按批组拆分。",
    ],
)
async def test_declared_dimension_controls_breakdown_without_model(observation, text):
    result = await answer(observation, text, PlanClient())
    assert [(r.dimensions, r.value) for r in result.metric.groups] == [({"d07": "G"}, 37)]
    assert result.metric.query.group_by == ["d07"]


async def test_metric_prompt_has_only_applicable_capabilities(observation):
    class Model:
        async def chat_with_schema(self, messages, *, response_schema, **kw):
            body = messages[0].content
            assert len(body) + len(json.dumps(response_schema, ensure_ascii=False)) < 5000
            assert "relation_path" not in response_schema["properties"]
            assert "action_id" not in response_schema["properties"]
            assert "m18" in body and "厘米" in body and "累计长度" in body and "d07" in body
            assert "sheet_0" not in body and "visible_to" not in body
            return {"metric_id": "rolling"}

    result = await answer(observation, "这些采样记录一共覆盖了多长距离？", Model())
    assert result.metric.value == 37


async def test_no_direct_conjunction_when_one_clause_is_unknown(observation):
    client = PlanClient({"metric_candidates": ["p86", "rolling"]})
    result = await answer(observation, "请查累计长度和未定义的其他测量。", client)
    assert client.calls == 1 and set(result.metric_choices) == {"rolling", "p86"}


async def test_different_scopes_do_not_share_a_generated_conjunction(observation):
    client = PlanClient({"metric_candidates": ["p86", "rolling"]})
    result = await answer(observation, "系列 G 的累计长度和系列 T 的峰值长度。", client)
    assert client.calls == 1 and result.metric is None and not result.metrics


async def test_unknown_ids_still_rejected_by_compact_planner(observation):
    with pytest.raises(consumption.InvalidOntologyPlanError):
        await answer(observation, "帮我估算这些采样记录的长度。", PlanClient({"metric_id": "not_published"}))


@pytest.mark.parametrize(
    ("expression", "metric", "value"),
    [
        ("长度的总和", "rolling", 37),
        ("长度总和", "rolling", 37),
        ("长度的最大值", "p86", 20),
        ("长度均值", "z03", 37 / 3),
    ],
)
async def test_same_property_distinct_aggregations(observation, expression, metric, value):
    result = await answer(observation, "请查询系列 G 的" + expression + "。", PlanClient())
    assert result.metric.metric == metric
    assert result.metric.value == pytest.approx(value)
    assert result.metric.query.filters == {"d07": "G"}


async def test_unqualified_aggregate_does_not_pick_a_restricted_variant(observation):
    observation.definition.metrics["rolling"].required_filters = {"customer": "G"}
    client = PlanClient({"metric_candidates": ["rolling", "p86"]})
    result = await answer(observation, "长度总和是多少？", client)
    assert client.calls == 1 and not result.metric


async def test_duplicate_aggregates_are_not_resolved_by_iteration_order(observation):
    metrics = observation.definition.metrics
    metrics["unclear"] = metrics["rolling"].model_copy(update={"label": "其他长度"})
    result = await answer(observation, "长度总和是多少？", PlanClient({"metric_candidates": ["rolling", "unclear"]}))
    assert set(result.metric_choices) == {"rolling", "unclear"}


async def test_metric_output_scope_is_enforced_even_when_model_ignores_it(observation):
    with pytest.raises(consumption.InvalidOntologyPlanError):
        await answer(
            observation,
            "这些采样记录一共覆盖了多长距离？",
            PlanClient({"metric_id": "rolling", "include_documents": True}),
        )


@pytest.mark.parametrize(("period", "expected"), [("2026年11月1日到2日", 30), ("2026-11-03", 7)])
async def test_known_calendar_and_metric_skip_provider_and_retain_window(observation, period, expected):
    result = await answer(observation, f"查一下{period}系列 G 的累计长度。", PlanClient())
    assert result.metric.value == expected and result.metric.query.filters == {"d07": "G"}
    assert result.metric.query.start and result.metric.query.end
