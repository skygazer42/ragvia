from uuid import uuid4

import pytest

from app.rag.kg.enterprise_ontology.consumption import InvalidOntologyPlanError, OntologyQuestion, plan_question
from app.rag.kg.enterprise_ontology.definition import OntologyDefinition, load_ontology_definition
from tests.test_enterprise_ontology_definition import MAINTENANCE_YAML


def catalogue():
    payload = load_ontology_definition(MAINTENANCE_YAML, format="yaml").model_dump(mode="json", by_alias=True)
    payload["relations"]["equipment_to_order"] = {"from": "equipment", "to": "work_order", "cardinality": "one_to_many"}
    payload["metrics"] = {"count": {"object_type": "work_order", "property": "order_id", "aggregate": "count"}}
    payload["functions"] = {"count_orders": {"metric": "count"}}
    return OntologyDefinition.model_validate(payload)


class PlanClient:
    def __init__(self, payload):
        self.payload = payload
        self.schemas = []
        self.messages = []

    async def chat_with_schema(self, _messages, *, response_schema, **_kwargs):
        self.messages.extend(_messages)
        self.schemas.append(response_schema)
        return self.payload


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "payload",
    [
        {"relation_path": ["work_order", "equipment"]},
        {"object_type": "missing"},
        {"metric_id": "missing"},
        {"metric_ids": ["missing"]},
        {"metric_candidates": ["missing"]},
        {"function_id": "missing"},
        {"rule_id": "missing"},
        {"action_id": "missing"},
        {"relation_id": "missing"},
        {"query_ids": ["missing"]},
        {"concept_ids": ["missing"]},
        {
            "object_type": "work_order",
            "business_key": "WO-1",
            "relation_path": ["equipment_to_order", "order_for_equipment"],
        },
        {
            "object_type": "work_order",
            "business_key": "WO-1",
            "relation_path": ["order_for_equipment", "order_for_equipment"],
        },
    ],
)
async def test_invalid_catalogue_or_topology_is_rejected_before_execution(payload):
    client = PlanClient(payload)
    with pytest.raises(InvalidOntologyPlanError):
        await plan_question(catalogue(), OntologyQuestion(question="查 WO-1 的关联与数量"), client)
    assert len(client.schemas) == 2


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "payload",
    [
        {"metric_ids": ["count"], "function_id": "count_orders"},
        {"object_type": "equipment", "business_key": "E-1", "relation_id": "order_for_equipment"},
        {
            "object_type": "work_order",
            "business_key": "WO-1",
            "relation_path": ["order_for_equipment", "equipment_to_order"],
        },
    ],
)
async def test_valid_catalogue_paths_and_reverse_single_relation_remain_supported(payload):
    client = PlanClient(payload)
    await plan_question(catalogue(), OntologyQuestion(question="查 WO-1 E-1 的关联与数量"), client)
    assert len(client.schemas) == 1
    properties = client.schemas[0]["properties"]
    assert properties["metric_ids"]["items"]["enum"] == ["count"]
    assert properties["relation_path"]["anyOf"][0]["items"]["enum"] == ["equipment_to_order", "order_for_equipment"]


@pytest.mark.asyncio
async def test_grounded_subject_cannot_turn_an_initially_legal_path_into_an_invalid_plan():
    definition = catalogue()
    definition.object_types["work_order"].key_prefix = "WO-"
    client = PlanClient(
        {
            "object_type": "equipment",
            "business_key": "E-1",
            "relation_path": ["equipment_to_order", "order_for_equipment"],
        }
    )
    with pytest.raises(InvalidOntologyPlanError):
        await plan_question(definition, OntologyQuestion(question="Follow the relation path from WO-1"), client)


@pytest.mark.asyncio
async def test_generated_function_review_provenance_is_not_part_of_the_model_catalogue():
    payload = catalogue().model_dump(mode="json", by_alias=True)
    receipt = uuid4()
    payload["functions"]["count_orders"]["generated_candidate_id"] = str(receipt)
    definition = OntologyDefinition.model_validate(payload)
    client = PlanClient({"function_id": "count_orders"})
    plan = await plan_question(definition, OntologyQuestion(question="Call count_orders."), client)
    assert plan.function_id == "count_orders"
    assert len(client.schemas) == 1
    assert all(str(receipt) not in message.content for message in client.messages)
