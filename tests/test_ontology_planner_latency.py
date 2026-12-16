"""Budget and correctness of the model boundary for aggregate-only ontologies."""

import json

import httpx
import pytest

from app.rag.kg.enterprise_ontology import consumption
from app.rag.llm.client import OpenAIChatClient
from tests.test_enterprise_ontology_multi_assets import registered_sources as registered_sources
from tests.test_ontology_metric_planner_contract import answer
from tests.test_ontology_metric_planner_contract import observation as observation


class Capture:
    def __init__(self, payload):
        self.payload = payload
        self.requests = []

    async def chat_with_schema(self, messages, *, response_schema, **kwargs):
        self.requests.append((messages, response_schema))
        return self.payload


@pytest.mark.asyncio
@pytest.mark.parametrize("display", [None, "id"])
async def test_a_display_key_does_not_require_unrelated_capabilities(observation, display):
    root = observation.definition.object_types["meter"]
    root.display_property = display
    client = Capture({"metric_id": "rolling", "metric_query": {"filters": {"d07": "G"}}})
    result = await answer(observation, "系列 G 累积起来有多长？", client)
    assert result.metric.value == 37 and result.metric.query.filters == {"d07": "G"}
    [(messages, schema)] = client.requests
    assert {"metric_id", "metric_ids", "metric_query"} <= schema["properties"].keys()
    assert not {"relation_path", "rule_id", "action_id", "query_ids"} & schema["properties"].keys()
    assert len(messages[0].content) + len(json.dumps(schema, ensure_ascii=False)) < 5000
    assert "visible_to" not in messages[0].content


@pytest.mark.asyncio
async def test_display_names_and_object_lookup_remain_available(observation):
    obj = observation.definition.object_types["meter"]
    obj.display_property = "d07"
    client = Capture({"object_type": "meter", "object_name": "G", "include_object": True})
    result = await answer(observation, "列出名称为 G 的采样记录明细", client)
    assert result.object_choices and len(result.object_choices) == 3
    [(messages, schema)] = client.requests
    assert "object_name" in schema["properties"]
    assert "d07" in messages[0].content


@pytest.mark.asyncio
async def test_numeric_object_key_cannot_become_an_unscoped_aggregate(observation):
    observation.definition.object_types["meter"].display_property = "id"
    client = Capture({"object_type": "meter", "business_key": "A", "include_object": True})
    result = await answer(observation, "列出编号为 A 的采样记录属性。", client)
    assert result.object and result.object.key == {"id": "A"}
    assert "business_key" in client.requests[0][1]["properties"]


@pytest.mark.asyncio
async def test_compact_contract_never_permits_an_unrelated_operation(observation):
    observation.definition.object_types["meter"].display_property = "id"
    invalid = Capture({"metric_id": "rolling", "include_documents": True})
    with pytest.raises(consumption.InvalidOntologyPlanError):
        await answer(observation, "系列 G 累积起来有多长？", invalid)


@pytest.fixture
def categories(observation):
    obj = observation.definition.object_types["meter"]
    obj.display_property = "id"
    obj.properties["d07"].enum = ["G", "H", "Q"]
    return observation


@pytest.mark.asyncio
async def test_categorical_prompt_contains_only_possible_names_and_values(categories):
    client = Capture({"metric_ids": ["rolling"], "metric_query": {"filters": {"d07": "G"}}})
    result = await answer(categories, "G 这一组所有采样记录加起来有多长？", client)
    assert result.metrics[0].value == 37 and result.metrics[0].query.filters == {"d07": "G"}
    [(messages, schema)] = client.requests
    assert len(messages[0].content) + len(json.dumps(schema, ensure_ascii=False)) < 2400
    assert "object_name" not in schema["properties"]
    query = schema["properties"]["metric_query"]["properties"]
    assert set(query) == {"filters", "group_by"}
    assert query["filters"]["properties"]["d07"]["enum"] == ["G"]
    assert query["group_by"]["items"]["enum"] == ["d07"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "supplied",
    [
        {"filters": {"d07": "Q"}},
        {"group_by": ["m18"]},
        {"filters": {"id": "G"}},
        {"conditions": [{"field": "m18", "operator": "lt", "values": [80]}]},
        {"start": "2020-01-01T00:00:00Z"},
    ],
)
async def test_compact_reply_is_scoped_before_execution(categories, supplied):
    with pytest.raises(consumption.InvalidOntologyPlanError):
        await answer(
            categories,
            "G 这一组所有采样记录加起来有多长？",
            Capture({"metric_id": "rolling", "metric_query": supplied}),
        )


@pytest.mark.asyncio
async def test_explicit_record_requests_keep_record_lookup(categories):
    client = Capture({"object_type": "meter", "business_key": "A", "include_object": True})
    result = await answer(categories, "编号 A 的记录详细信息是什么？", client)
    assert result.object.key == {"id": "A"} and not result.metrics
    assert "business_key" in client.requests[0][1]["properties"]


@pytest.mark.asyncio
async def test_omitted_explicit_filter_is_applied_even_when_no_matching_rows(categories):
    result = await answer(categories, "H 这一组所有采样记录加起来有多长？", Capture({"metric_id": "rolling"}))
    assert result.metric.query.filters == {"d07": "H"}
    assert result.metric.value is None


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("text", "amount"),
    [
        ("2026年11月1日到2日，采样记录一共有多长？", 30),
        ("长度至少 10 厘米的采样记录加起来有多长？", 30),
        ("只算系列 G，长度超过 10 厘米的记录一共有多长？", 20),
    ],
)
async def test_known_bounds_use_selection_only_and_keep_user_scope(categories, text, amount):
    client = Capture({"metric_id": "rolling"})
    result = await answer(categories, text, client)
    assert result.metric.value == amount
    query = client.requests[0][1]["properties"]["metric_query"]
    assert "properties" in query and "conditions" not in query["properties"]


@pytest.mark.asyncio
async def test_mixed_operations_do_not_apply_the_first_operation_to_every_measure(categories):
    data = categories.definition.metrics
    data["rolling"].unit = "米"
    data["z03"].unit = "秒"
    result = await answer(categories, "总计多少米，平均用时多少秒？", Capture({"metric_ids": ["rolling", "z03"]}))
    assert not result.unavailable
    assert {x.metric for x in result.metrics} == {"rolling", "z03"}


@pytest.mark.asyncio
async def test_single_requested_operation_cannot_return_an_unrelated_measure(categories):
    result = await answer(categories, "平均多长？", Capture({"metric_ids": ["rolling", "z03"]}))
    assert result.unavailable and all(r.metric != "rolling" for r in result.metrics)


@pytest.mark.asyncio
@pytest.mark.parametrize("note", ["包含1日和2日", "1日和2日都包括", "首尾都算"])
async def test_confirming_inclusive_dates_is_not_a_second_window(categories, note):
    result = await answer(
        categories, f"2026年11月1日到2日采样记录一共多长？{note}。", Capture({"metric_id": "rolling"})
    )
    assert result.metric and result.metric.value == 30


@pytest.mark.asyncio
async def test_unrelated_repeated_dates_never_expand_a_period(categories):
    result = await answer(
        categories, "2026年11月1日到2日的记录加起来多长？包含1日和3日。", Capture({"metric_id": "rolling"})
    )
    assert result.unavailable and result.metric is None


@pytest.mark.asyncio
async def test_cross_period_keeps_baseline_in_short_selection(categories):
    client = Capture({"metric_id": "rolling"})
    result = await answer(categories, "2026年11月2日的记录和11月1日各有多长，相差多少厘米？", client)
    assert result.metric.value == 20
    assert result.metric.comparison.value == 10
    assert "properties" in client.requests[0][1]["properties"]["metric_query"]


@pytest.mark.asyncio
async def test_inherited_category_on_grouping_followup(categories):
    client = Capture({"metric_id": "rolling", "metric_query": {"filters": {"d07": "G"}, "group_by": ["d07"]}})
    plan = await consumption.plan_question(
        categories.definition,
        consumption.OntologyQuestion(
            question="那按系列分组分别有多长？",
            history=[{"role": "user", "content": "系列 G 的采样记录加起来有多长？"}],
        ),
        client,
    )
    assert plan.metric_query.filters == {"d07": "G"} and plan.metric_query.group_by == ["d07"]
    assert "properties" in client.requests[0][1]["properties"]["metric_query"]


@pytest.mark.asyncio
async def test_followup_keeps_category_when_model_only_returns_the_dimension(categories):
    client = Capture({"metric_id": "rolling", "metric_query": {"group_by": ["d07"]}})
    plan = await consumption.plan_question(
        categories.definition,
        consumption.OntologyQuestion(
            question="还是原来那组，按系列分组列出累计数据。",
            history=[{"role": "user", "content": "2026年3月G类的采样记录有多长？"}],
        ),
        client,
    )
    assert plan.metric_query.filters == {"d07": "G"}
    assert plan.metric_query.group_by == ["d07"]
    assert "properties" in client.requests[0][1]["properties"]["metric_query"]


@pytest.mark.asyncio
async def test_reached_threshold_is_inclusive_and_compounds(categories):
    result = await answer(
        categories, "长度达到10厘米、但低于20厘米的记录，一共多长？", Capture({"metric_id": "rolling"})
    )
    assert result.metric.value == 10
    assert [c.operator for c in result.metric.query.conditions] == ["ge", "lt"]


@pytest.mark.asyncio
async def test_unit_as_denominator_is_not_the_requested_aggregate(categories):
    metrics = categories.definition.metrics
    metrics["n"] = metrics["rolling"].model_copy(
        update={"property": "id", "aggregate": "count", "label": "数量", "unit": "次"}
    )
    reply = await answer(categories, "有几次、每次平均测得多少厘米？", Capture({"metric_ids": ["n", "z03"]}))
    assert not reply.unavailable
    assert {m.metric for m in reply.metrics} == {"n", "z03"}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("base", "model", "effort"),
    [
        ("https://open.bigmodel.cn/api/paas/v4", "glm-5.3-flash", "low"),
        ("https://open.bigmodel.cn/api/paas/v4", "other-model", None),
        ("https://fixture.invalid/v1", "glm-5.3-flash", None),
    ],
)
async def test_only_closed_selection_uses_verified_provider_option(categories, base, model, effort):
    payloads = []

    def reply(req):
        payloads.append(json.loads(req.content))
        data = {"metric_id": "rolling", "metric_query": {"filters": {"d07": "G"}}}
        return httpx.Response(
            200,
            json={
                "id": "fixture",
                "object": "chat.completion",
                "created": 1,
                "model": model,
                "choices": [
                    {"index": 0, "message": {"role": "assistant", "content": json.dumps(data)}, "finish_reason": "stop"}
                ],
            },
        )

    transport = httpx.MockTransport(reply)
    with httpx.Client(transport=transport) as sync:
        async with httpx.AsyncClient(transport=transport) as http:
            client = OpenAIChatClient(
                model_config={"model": model, "base_url": base, "api_key": "fixture-not-a-key"},
                http_client=sync,
                http_async_client=http,
            )
            try:
                result = await answer(categories, "G 这一组所有采样记录加起来有多长？", client)
                assert result.metric.value == 37
                assert payloads[0].get("reasoning_effort") == effort
                await answer(categories, "请对系列 G 的长度统计方法做一个说明。", client)
                assert len(payloads) == 2 and "reasoning_effort" not in payloads[1]
            finally:
                await client.aclose()
