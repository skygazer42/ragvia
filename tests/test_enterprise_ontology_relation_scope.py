"""Relationships and scoped calculations must refer to the same physical rows."""

from datetime import UTC, datetime
from uuid import uuid4

import pytest

from app.rag.kg.enterprise_ontology import consumption
from app.rag.kg.enterprise_ontology.definition import OntologyDefinition
from app.rag.kg.enterprise_ontology.objects import read_related_objects
from tests.test_enterprise_ontology_question_planning import planning_definition as planning_definition
from tests.test_enterprise_ontology_question_planning import planning_source as planning_source


def _ask(definition, **options):
    return consumption.execute_question_plan(
        None,
        definition=definition,
        version_id=uuid4(),
        tenant_id=uuid4(),
        account_id="reader",
        request=consumption.OntologyQuestion(
            question="设备的未完成工单金额及依据", observed_at=datetime(2026, 11, 23, tzinfo=UTC)
        ),
        plan=consumption.QuestionPlan(object_type="equipment", **options),
    )


@pytest.mark.parametrize("selection", ["metric_id", "function_id"])
@pytest.mark.parametrize("by_name", [True, False])
@pytest.mark.parametrize(
    ("equipment_keys", "order_keys", "identifier"),
    [
        ({"E-102": "PUMP-1"}, {}, "PUMP-1"),
        ({"E-102": "E-103"}, {}, "E-103"),
        ({}, {"E-102": "PUMP-1"}, "E-102"),
        ({"E-102": "PUMP-1"}, {"E-102": "PUMP-1", "E-103": "PUMP-1"}, "PUMP-1"),
        ({}, {}, "E-102"),
    ],
)
def test_scoped_amount_and_related_orders_agree_after_key_translation(
    planning_source, equipment_keys, order_keys, identifier, by_name, selection
):
    definition, _ = planning_source
    definition.bindings[0].columns["equipment_id"].values = equipment_keys
    definition.bindings[1].columns["equipment_id"].values = order_keys
    related = read_related_objects(
        None,
        tenant_id=uuid4(),
        account_id="reader",
        definition=definition,
        relation_id="order_for_equipment",
        from_object="equipment",
        key={"equipment_id": identifier},
    )
    open_orders = [item for item in related.objects if item.attributes["status"] == "OPEN"]
    assert sorted(item.attributes["amount"] for item in open_orders) == [10, 20]
    query = {"object_name": "消防泵"} if by_name else {"business_key": identifier}
    query[selection] = "open_amount" if selection == "metric_id" else "sum_open_amount"
    result = _ask(definition, **query)
    metric = result.metric if selection == "metric_id" else result.function.result
    assert metric.complete and metric.value == 30
    assert metric.query.filters == {"equipment_id": identifier}
    serialized = metric.model_dump(mode="json")["query"]
    assert serialized["filters"] == {"equipment_id": identifier}
    assert {"source_key", "relation_type", "relation_field"}.isdisjoint(serialized)
    assert result.plan.business_key == identifier
    assert not result.unavailable


@pytest.mark.parametrize("by_name", [True, False])
def test_two_physical_relationships_need_the_selected_relation_to_disambiguate(planning_source, by_name):
    definition, _ = planning_source
    data = definition.model_dump(by_alias=True)
    data["object_types"]["work_order"]["properties"]["second_id"] = "string"
    data["bindings"][1]["columns"]["second_id"] = "id"
    data["relations"]["also_serves"] = data["relations"]["order_for_equipment"]
    data["relation_bindings"]["also_serves"] = {"source_columns": ["id"], "target_columns": ["id"]}
    data["metrics"]["open_amount"]["allowed_filters"].append("second_id")
    definition = OntologyDefinition.model_validate(data)
    query = {"object_name": "消防泵"} if by_name else {"business_key": "E-102"}
    ambiguous = _ask(definition, **query, metric_id="open_amount")
    assert ambiguous.metric is None and ambiguous.unavailable
    selected = _ask(definition, **query, metric_id="open_amount", relation_id="order_for_equipment")
    assert selected.metric is not None and selected.metric.value == 30
    assert selected.related.complete


def test_conflicting_object_qualifier_cannot_be_replaced_by_the_subject(planning_source):
    definition, _ = planning_source
    answer = _ask(
        definition,
        business_key="E-102",
        metric_id="open_amount",
        metric_query={"filters": {"equipment_id": "E-103"}},
    )
    assert answer.metric is None
    assert answer.unavailable
