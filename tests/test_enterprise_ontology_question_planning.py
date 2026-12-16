import sqlite3
from contextlib import closing
from datetime import UTC, datetime
from types import SimpleNamespace
from uuid import uuid4

import pytest
from fastapi import HTTPException

from app.api.v1.knowledge_graph import enterprise_ontology as ontology_routes
from app.models.identity.workspaces import TenantMember
from app.rag.kg.enterprise_ontology import consumption, metrics, objects
from app.rag.kg.enterprise_ontology.consumption import (
    OntologyQuestion,
    QuestionPlan,
    answer_ontology_question,
    execute_question_plan,
    plan_question,
)
from app.rag.kg.enterprise_ontology.definition import OntologyDefinition, load_ontology_definition
from app.rag.kg.enterprise_ontology.versions import create_ontology, publish_version
from app.rag.llm.models import LLMMessage, LLMRole
from tests.test_enterprise_ontology_activation import activation as activation
from tests.test_enterprise_ontology_definition import MAINTENANCE_YAML

_OBSERVED_AT = datetime(2026, 11, 23, 12, tzinfo=UTC)


class PlanClient:
    def __init__(self, payload=None):
        self.payload = payload
        self.calls = 0

    async def chat_with_schema(self, *_args, **_kwargs):
        self.calls += 1
        assert self.payload is not None, "An exact, unambiguous lookup must not call the model"
        return self.payload


@pytest.fixture
def planning_definition():
    payload = load_ontology_definition(MAINTENANCE_YAML, format="yaml").model_dump(mode="json", by_alias=True)
    payload["object_types"]["equipment"].update(label="设备", key_prefix="E-")
    payload["object_types"]["work_order"]["properties"]["amount"] = "number"
    payload["bindings"][1]["columns"]["amount"] = "amount"
    payload["bindings"][1]["row_access_column"] = "visible_to"
    payload["metrics"] = {
        "open_amount": {
            "object_type": "work_order",
            "property": "amount",
            "aggregate": "sum",
            "allowed_filters": ["equipment_id"],
            "dimensions": ["equipment_id"],
            "required_filters": {"status": "OPEN"},
            "label": "未完成工单金额",
            "unit": "元",
        },
        "overdue_count": {
            "object_type": "work_order",
            "property": "order_id",
            "aggregate": "count_distinct",
            "allowed_filters": ["equipment_id"],
            "dimensions": ["equipment_id"],
            "required_filters": {"status": "OPEN"},
            "time_property": "due_at",
            "before_observation": True,
            "label": "逾期工单数",
        },
    }
    payload["functions"] = {"sum_open_amount": {"metric": "open_amount", "label": "统计未完成金额"}}
    return OntologyDefinition.model_validate(payload)


@pytest.fixture
def planning_source(monkeypatch, planning_definition):
    with closing(sqlite3.connect(":memory:", check_same_thread=False)) as connection:
        connection.execute("CREATE TABLE equipment (id TEXT, name TEXT)")
        connection.execute("INSERT INTO equipment VALUES ('E-102', '消防泵')")
        connection.execute(
            "CREATE TABLE work_orders (id TEXT, asset_id TEXT, deadline TEXT, state TEXT, amount REAL, visible_to TEXT)"
        )
        connection.executemany(
            "INSERT INTO work_orders VALUES (?, ?, ?, ?, ?, ?)",
            [
                ("WO-1", "E-102", "2026-11-20T00:00:00+00:00", "OPEN", 10, "reader"),
                ("WO-2", "E-102", "2026-12-20T00:00:00+00:00", "OPEN", 20, "reader"),
                ("WO-3", "E-102", "2026-11-20T00:00:00+00:00", "CLOSED", 99, "reader"),
                ("WO-4", "E-103", "2026-11-20T00:00:00+00:00", "OPEN", 99, "reader"),
                ("WO-5", "E-102", "2026-11-20T00:00:00+00:00", "OPEN", 99, "other"),
            ],
        )
        calls = []

        def snapshot(_db, *, asset_id, **_kwargs):
            table = "equipment" if asset_id == "ops.equipment" else "work_orders"
            columns = {row[1] for row in connection.execute(f"PRAGMA table_info({table})")}
            return (
                SimpleNamespace(dataset_id=uuid4(), updated_at=_OBSERVED_AT),
                SimpleNamespace(table_id=table, sql_table=table, truncated=False),
                columns,
            )

        def query(**kwargs):
            calls.append(kwargs)
            return {
                "rows": connection.execute(kwargs["sql"], kwargs["parameters"]).fetchall(),
                "truncated": False,
            }

        for module in (objects, metrics):
            monkeypatch.setattr(module, "authorized_snapshot", snapshot)
            monkeypatch.setattr(module, "run_table_query", query)
        yield planning_definition, calls


def test_exact_published_metric_uses_current_membership_without_initializing_a_provider(
    activation, planning_source, monkeypatch
):
    db, client, dataset, other = activation
    definition, calls = planning_source
    db.add(TenantMember(tenant_id=dataset.tenant_id, user_id="reader", role="member"))
    workspace = create_ontology(
        db, dataset.tenant_id, definition.model_copy(update={"ontology": "exact_lookup"}), account_id="reviewer"
    )
    version = publish_version(db, workspace, expected_revision=1, account_id="reviewer")
    monkeypatch.setattr(ontology_routes, "create_llm_client", lambda: pytest.fail("unexpected model initialization"))
    request = {"question": "设备 E-102 的未完成工单金额是多少元？", "observed_at": _OBSERVED_AT.isoformat()}

    def ask(ontology_id, version_id):
        return client.post(
            f"/api/v1/kg/ontologies/{ontology_id}/versions/{version_id}/ask",
            json=request,
            headers={"X-User-ID": "reader"},
        )

    assert ask(other.id, version.id).status_code == 404
    assert ask(uuid4(), version.id).status_code == 404
    assert ask(workspace.id, uuid4()).status_code == 404
    assert not calls
    response = ask(workspace.id, version.id)
    assert response.status_code == 200, response.text
    assert response.json()["metric"]["value"] == 30
    assert response.json()["ontology_version_id"] == str(version.id)
    calls.clear()
    db.query(TenantMember).filter_by(user_id="reader").delete()
    db.commit()
    assert ask(workspace.id, version.id).status_code == 403
    assert not calls


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("question", "metric_id", "value"),
    [
        ("设备 E-102 的未完成工单金额是多少元？", "open_amount", 30),
        ("设备 E-102 的逾期工单数是多少？", "overdue_count", 1),
        ("查询设备 E-102 的 open_amount。", "open_amount", 30),
    ],
)
async def test_exact_catalogue_lookup_executes_real_scoped_aggregate_without_model(
    planning_source, question, metric_id, value
):
    definition, calls = planning_source
    client = PlanClient()
    result = await answer_ontology_question(
        None,
        definition=definition,
        version_id=uuid4(),
        tenant_id=uuid4(),
        account_id="reader",
        request=OntologyQuestion(question=question, observed_at=_OBSERVED_AT),
        llm_client=client,
    )
    assert result.metric.metric == metric_id and result.metric.value == value and result.metric.complete
    assert result.unavailable == [] and client.calls == 0
    assert result.plan.object_type == "equipment" and result.plan.business_key == "E-102"
    assert result.plan.metric_period is None
    assert result.metric.query.start is None and result.metric.query.end is None
    assert result.metric.query.filters == {"equipment_id": "E-102"}
    assert calls[-1]["parameters"][0] == "reader"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "selection",
    [
        {"metric_id": "open_amount"},
        {"metric_ids": ["open_amount", "overdue_count"]},
        {"function_id": "sum_open_amount"},
    ],
)
async def test_unrequested_time_qualifiers_are_removed_without_changing_filters_or_grouping(
    planning_definition, selection
):
    client = PlanClient(
        {
            **selection,
            "metric_period": "current_month",
            "metric_query": {
                "filters": {"equipment_id": "E-102"},
                "group_by": ["equipment_id"],
                "start": "2026-11-01T00:00:00Z",
                "end": "2026-12-01T00:00:00Z",
                "comparison": {"start": "2026-10-01T00:00:00Z", "end": "2026-11-01T00:00:00Z"},
                "historical_state": True,
            },
        }
    )
    selected = next(iter(selection.values()))
    names = "、".join(selected) if isinstance(selected, list) else selected
    question = "请按设备分组核对 E-102 的 " + names
    plan = await plan_question(planning_definition, OntologyQuestion(question=question), client)
    assert plan.metric_period is None and plan.metric_query.start is None and plan.metric_query.end is None
    assert plan.metric_query.comparison is None and not plan.metric_query.historical_state
    assert plan.metric_query.filters == {"equipment_id": "E-102"} and plan.metric_query.group_by == ["equipment_id"]


@pytest.mark.asyncio
async def test_monthly_window_from_user_history_remains_grounded(planning_definition):
    request = OntologyQuestion(
        question="设备 E-102 呢？",
        history=[LLMMessage(role=LLMRole.USER, content="查询本月的逾期工单数。")],
    )
    client = PlanClient({"metric_id": "overdue_count", "metric_period": "current_month"})
    plan = await plan_question(planning_definition, request, client)
    assert plan.metric_period == "current_month" and client.calls == 1


@pytest.mark.asyncio
async def test_grouping_from_user_history_is_preserved_for_a_followup(planning_definition):
    client = PlanClient(
        {
            "metric_id": "overdue_count",
            "metric_query": {"filters": {"equipment_id": "E-102"}, "group_by": ["equipment_id"]},
        }
    )
    request = OntologyQuestion(
        question="设备 E-102 呢？",
        history=[LLMMessage(role=LLMRole.USER, content="逾期工单数按设备分组是多少？")],
    )
    plan = await plan_question(planning_definition, request, client)
    assert plan.metric_query.group_by == ["equipment_id"]


@pytest.mark.asyncio
async def test_a_model_month_cannot_replace_a_different_explicit_date_range(planning_source):
    planning_definition, _ = planning_source
    client = PlanClient({"metric_id": "overdue_count", "metric_period": "current_month"})
    request = OntologyQuestion(question="查询 2026-11-10 至 2026-11-12 的逾期工单数。", observed_at=_OBSERVED_AT)
    result = await answer_ontology_question(
        None,
        definition=planning_definition,
        version_id=uuid4(),
        tenant_id=uuid4(),
        account_id="reader",
        request=request,
        llm_client=client,
    )
    assert result.plan.metric_period is None
    assert result.metric.query.start.date().isoformat() == "2026-11-10"
    assert result.metric.query.end.date().isoformat() == "2026-11-13"
    assert result.metric.complete and result.metric.value == 0


def test_a_period_comparison_without_the_primary_interval_does_not_compare_an_unfiltered_total(
    monkeypatch, planning_definition
):
    def unexpected_read(*_args, **_kwargs):
        pytest.fail("A comparison needs both intervals before reading data")

    monkeypatch.setattr(consumption, "evaluate_snapshot_metric", unexpected_read)
    result = execute_question_plan(
        None,
        definition=planning_definition,
        version_id=uuid4(),
        tenant_id=uuid4(),
        account_id="reader",
        request=OntologyQuestion(question="查询逾期工单数环比。"),
        plan=QuestionPlan.model_validate(
            {
                "metric_id": "overdue_count",
                "metric_query": {"comparison": {"start": "2026-10-01T00:00:00Z", "end": "2026-11-01T00:00:00Z"}},
            }
        ),
    )
    assert result.metric is None and "本期和对比期的起止日期" in result.answer


@pytest.mark.asyncio
@pytest.mark.parametrize("question", ["比较 2026年11月和2026年10月的逾期工单数。", "比较本月和上个月的逾期工单数。"])
async def test_explicit_period_comparison_keeps_its_metric_contract(planning_definition, question):
    window = {
        "start": "2026-11-01T00:00:00Z",
        "end": "2026-12-01T00:00:00Z",
        "comparison": {"start": "2026-10-01T00:00:00Z", "end": "2026-11-01T00:00:00Z"},
    }
    client = PlanClient({"metric_id": "overdue_count", "metric_query": window})
    plan = await plan_question(
        planning_definition,
        OntologyQuestion(question=question, observed_at=_OBSERVED_AT),
        client,
    )
    assert plan.metric_query.start.isoformat() == "2026-11-01T00:00:00+00:00"
    assert plan.metric_query.comparison.start.isoformat() == "2026-10-01T00:00:00+00:00"
    assert client.calls == 1


@pytest.mark.parametrize(
    "selection", [{"metric_ids": ["open_amount", "overdue_count"]}, {"function_id": "sum_open_amount"}]
)
def test_direct_typed_multiple_metrics_and_function_calls_keep_their_real_values(planning_source, selection):
    definition, _calls = planning_source
    result = execute_question_plan(
        None,
        definition=definition,
        version_id=uuid4(),
        tenant_id=uuid4(),
        account_id="reader",
        request=OntologyQuestion(question="查询设备 E-102 的指标。", observed_at=_OBSERVED_AT),
        plan=QuestionPlan(object_type="equipment", business_key="E-102", **selection),
    )
    assert result.unavailable == []
    if "metric_ids" in selection:
        assert [(item.metric, item.value) for item in result.metrics] == [("open_amount", 30), ("overdue_count", 1)]
    else:
        assert result.function.function == "sum_open_amount" and result.function.result.value == 30


@pytest.mark.asyncio
async def test_a_declared_literal_date_filter_does_not_require_a_metric_window(planning_source):
    definition, _calls = planning_source
    definition.metrics["open_amount"].allowed_filters.append("due_at")
    literal = "2026-11-20T00:00:00+00:00"
    result = await answer_ontology_question(
        None,
        definition=definition,
        version_id=uuid4(),
        tenant_id=uuid4(),
        account_id="reader",
        request=OntologyQuestion(question=f"设备 E-102 的 due_at 为 {literal} 的未完成工单金额是多少？"),
        llm_client=PlanClient({"metric_id": "open_amount", "metric_query": {"filters": {"due_at": literal}}}),
    )
    assert result.metric.value == 10 and result.unavailable == []
    assert result.metric.query.start is None and result.metric.query.end is None


@pytest.mark.asyncio
async def test_a_policy_observation_day_remains_a_historical_snapshot_not_a_metric_window(monkeypatch, planning_source):
    definition, _calls = planning_source
    as_of = datetime(2026, 11, 23, tzinfo=UTC)
    definition.bindings[1].snapshot_observed_at = as_of
    monkeypatch.setattr(consumption, "read_ontology_citations", lambda *_args, **_kwargs: ([], []))
    result = await answer_ontology_question(
        None,
        definition=definition,
        version_id=uuid4(),
        tenant_id=uuid4(),
        account_id="reader",
        request=OntologyQuestion(question="2026-11-23当天已生效制度下，设备 E-102 的未完成工单金额是多少？"),
        llm_client=PlanClient({"metric_id": "open_amount"}),
    )
    assert result.metric.value == 30 and result.metric.complete
    assert result.metric.query.historical_state and result.metric.query.observed_at == as_of
    assert result.metric.query.start is None and result.metric.query.end is None
    assert all("时间字段" not in issue for issue in result.unavailable)


@pytest.mark.parametrize(
    "selection",
    [
        {"metric_id": "open_amount"},
        {"metric_ids": ["open_amount"]},
        {"function_id": "sum_open_amount"},
    ],
)
@pytest.mark.parametrize("planned_window", [True, False])
@pytest.mark.parametrize("date", ["本月", "2026-11-10 至 2026-11-12", "2026/11/10 到 2026/11/12"])
def test_unsupported_explicit_time_range_is_actionable_and_never_reads_unfiltered_total(
    monkeypatch, planning_definition, selection, planned_window, date
):
    def unexpected_read(*_args, **_kwargs):
        pytest.fail("An unsupported explicit time range must not read the current total")

    monkeypatch.setattr(consumption, "evaluate_snapshot_metric", unexpected_read)
    monkeypatch.setattr(consumption, "run_function", unexpected_read)
    plan = QuestionPlan(**selection, metric_period="current_month" if planned_window else None)
    result = execute_question_plan(
        None,
        definition=planning_definition,
        version_id=uuid4(),
        tenant_id=uuid4(),
        account_id="reader",
        request=OntologyQuestion(question=f"查询{date}未完成工单金额。", observed_at=_OBSERVED_AT),
        plan=plan,
    )
    assert result.metric is None and result.metrics == [] and result.function is None
    assert result.unavailable and "时间字段" in result.answer and "未完成工单金额" in result.answer
    assert "不限定时间" in result.answer and "指标或数据来源不可用" not in result.answer


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "question",
    [
        "本月设备 E-102 的未完成工单金额是多少元？",
        "2026年11月设备 E-102 的未完成工单金额是多少元？",
        "设备 E-102 的未完成工单金额按设备分组是多少？",
        "设备 E-102 的未完成工单金额和逾期工单数是多少？",
        "设备 E-102 的未完成工单金额是多少元？同时给出依据。",
        "设备 E-102 和设备 E-103 的未完成工单金额是多少元？",
        "设备 E-102 的状态为 OPEN 的未完成工单金额是多少元？",
    ],
)
async def test_additional_specificity_is_not_consumed_by_the_exact_lookup(planning_definition, question):
    client = PlanClient({"metric_id": "open_amount"})
    await plan_question(planning_definition, OntologyQuestion(question=question), client)
    assert client.calls == 1


@pytest.mark.asyncio
async def test_duplicate_labels_remain_with_the_planner(planning_definition):
    planning_definition.metrics["another_amount"] = planning_definition.metrics["open_amount"].model_copy()
    client = PlanClient({"metric_candidates": ["open_amount", "another_amount"]})
    plan = await plan_question(
        planning_definition,
        OntologyQuestion(question="设备 E-102 的未完成工单金额是多少元？"),
        client,
    )
    assert client.calls == 1 and plan.metric_candidates == ["open_amount", "another_amount"]


@pytest.mark.asyncio
async def test_matching_named_query_label_is_not_bypassed_by_the_exact_metric_route(planning_definition):
    payload = planning_definition.model_dump(mode="json", by_alias=True)
    payload["named_queries"] = {
        "amount_query": {
            "label": "未完成工单金额",
            "description": "按设备核对金额",
            "objects": ["work_order"],
            "sql": "SELECT SUM(amount) AS amount FROM work_order WHERE equipment_id = :equipment_id",
            "parameters": {"equipment_id": {"type": "string"}},
        }
    }
    definition = OntologyDefinition.model_validate(payload)
    client = PlanClient(
        {"query_ids": ["amount_query"], "query_parameters": {"amount_query": {"equipment_id": "E-102"}}}
    )
    plan = await plan_question(definition, OntologyQuestion(question="设备 E-102 的未完成工单金额是多少元？"), client)
    assert client.calls == 1 and plan.query_ids == ["amount_query"] and plan.metric_id is None


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "failure", [PermissionError("forbidden"), HTTPException(403, "denied"), FileNotFoundError("gone")]
)
async def test_exact_lookup_does_not_fall_back_after_source_or_permission_failure(
    monkeypatch, planning_definition, failure
):
    def fail_source(*_args, **_kwargs):
        raise failure

    monkeypatch.setattr(consumption, "read_business_object", fail_source)
    client = PlanClient()
    result = await answer_ontology_question(
        None,
        definition=planning_definition,
        version_id=uuid4(),
        tenant_id=uuid4(),
        account_id="reader",
        request=OntologyQuestion(question="设备 E-102 的未完成工单金额是多少元？"),
        llm_client=client,
    )
    assert result.metric is None and result.unavailable == ["指标或数据来源不可用"]
    assert client.calls == 0
