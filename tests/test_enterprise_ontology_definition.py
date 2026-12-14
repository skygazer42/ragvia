import json

import pytest
from pydantic import ValidationError

from app.rag.kg.enterprise_ontology.definition import load_ontology_definition, validate_ontology_relation

MAINTENANCE_YAML = """
schema_version: 1
ontology: maintenance
object_types:
  equipment:
    key: [equipment_id]
    properties:
      equipment_id: string
      name: string
  work_order:
    key: [order_id]
    properties:
      order_id: string
      equipment_id: string
      due_at: datetime
      status: {type: string, enum: [OPEN, CLOSED]}
relations:
  order_for_equipment:
    from: work_order
    to: equipment
    cardinality: many_to_one
bindings:
  - object_type: equipment
    role: primary
    asset_id: ops.equipment
    identity_columns: [id]
    columns: {equipment_id: id, name: name}
  - object_type: work_order
    role: primary
    asset_id: ops.work_orders
    identity_columns: [id]
    columns: {order_id: id, equipment_id: asset_id, due_at: deadline, status: state}
relation_bindings:
  order_for_equipment:
    source_columns: [asset_id]
    target_columns: [id]
"""


def test_enterprise_ontology_yaml_and_json_share_the_validated_definition():
    definition = load_ontology_definition(MAINTENANCE_YAML, format="yaml")
    data = definition.model_dump(mode="json", by_alias=True)
    assert load_ontology_definition(json.dumps(data), format="json") == definition
    assert validate_ontology_relation(definition, "order_for_equipment", "work_order", "equipment") is None
    assert validate_ontology_relation(definition, "order_for_equipment", "equipment", "work_order") == (
        "relation_endpoint_type_mismatch"
    )
    assert validate_ontology_relation(definition, "unknown", "work_order", "equipment") == "unknown_relation"


@pytest.mark.parametrize(
    ("before", "after", "message"),
    [
        ("ontology: maintenance", "ontology: maintenance\nontology: other", "Duplicate key"),
        ("equipment_id: string", "equipment_id: invalid", "string"),
        ("    to: equipment", "    to: missing", "Unknown object type"),
        ("target_columns: [id]", "target_columns: [missing]", "Unmapped relation column"),
        ("identity_columns: [id]", "identity_columns: [name]", "Identity columns"),
    ],
)
def test_enterprise_ontology_rejects_invalid_definitions(before, after, message):
    with pytest.raises((ValidationError, ValueError), match=message):
        load_ontology_definition(MAINTENANCE_YAML.replace(before, after, 1), format="yaml")


def test_ontology_rejects_conflicting_rule_conditions():
    rules = """
rules:
  overdue:
    object_type: work_order
    conditions:
      - {property: status, operator: eq, value: OPEN}
      - {property: status, operator: eq, value: CLOSED}
"""
    definition = load_ontology_definition(MAINTENANCE_YAML + rules, format="yaml")
    with pytest.raises(ValueError, match="Contradictory conditions for status in rule overdue"):
        definition.validate_rules_for_publication()


def _rule_definition(kind, comparisons):
    payload = load_ontology_definition(MAINTENANCE_YAML, format="yaml").model_dump(mode="json", by_alias=True)
    payload["object_types"]["work_order"]["properties"]["due_at"] = {"type": kind}
    payload["rules"]["period"] = {
        "object_type": "work_order",
        "conditions": [{"property": "due_at", "operator": operator, **operand} for operator, operand in comparisons],
    }
    return load_ontology_definition(json.dumps(payload), format="json")


@pytest.mark.parametrize(
    ("kind", "bounds", "valid"),
    [
        ("integer", [("gt", 1), ("lt", 2)], False),
        ("number", [("gt", 1), ("lt", 2)], True),
        ("number", [("gt", 1), ("lt", 1.0000000000000002)], False),
        ("number", [("gt", 1), ("le", 1.0000000000000002)], True),
        ("number", [("gt", 1), ("le", 1.0000000000000002), ("ne", 1.0000000000000002)], False),
        ("number", [("gt", 1.7976931348623157e308)], False),
        ("number", [("lt", -1.7976931348623157e308)], False),
        ("integer", [("gt", -2), ("le", -1)], True),
        ("integer", [("ge", 0), ("le", 2), ("ne", 2), ("ne", 0), ("ne", 1)], False),
        ("integer", [("ge", 0), ("le", 2), ("ne", 0), ("ne", 0), ("ne", 2), ("ne", 3)], True),
        ("integer", [("gt", 7), ("ge", 7), ("lt", 9), ("ne", 8)], False),
        ("integer", [("ge", -(10**15)), ("le", 10**15), ("ne", 0)], True),
        ("date", [("gt", "2025-02-28"), ("lt", "2025-03-01")], False),
        ("date", [("gt", "2024-02-28"), ("lt", "2024-03-01")], True),
        ("date", [("gt", "2024-02-28"), ("lt", "2024-03-01"), ("ne", "2024-02-29")], False),
        ("date", [("gt", "9999-12-31")], False),
        ("date", [("lt", "0001-01-01")], False),
        ("datetime", [("gt", "2026-01-01T08:00:00+08:00"), ("lt", "2026-01-01T00:00:00.000001Z")], False),
        ("datetime", [("gt", "2026-01-01T08:00:00+08:00"), ("le", "2026-01-01T00:00:00.000001Z")], True),
    ],
)
def test_publication_needs_at_least_one_value_in_the_declared_domain(kind, bounds, valid):
    definition = _rule_definition(kind, [(op, {"value": value}) for op, value in bounds])
    if valid:
        definition.validate_rules_for_publication()
    else:
        with pytest.raises(ValueError, match="Contradictory conditions for due_at in rule period"):
            definition.validate_rules_for_publication()


@pytest.mark.parametrize("operators", [("lt", "ge"), ("eq", "ne"), ("ge", "le", "ne"), ("lt", "gt")])
def test_publication_rejects_contradictions_relative_to_the_same_observation(operators):
    definition = _rule_definition("datetime", [(op, {"operand": "observed_at"}) for op in operators])
    with pytest.raises(ValueError, match="Contradictory conditions for due_at in rule period"):
        definition.validate_rules_for_publication()


@pytest.mark.parametrize("threshold", ["NaN", "inf", "-Infinity", "1e900"])
def test_non_finite_rule_thresholds_are_rejected_when_loading_the_definition(threshold):
    with pytest.raises(ValueError, match="finite"):
        _rule_definition("number", [("ge", {"value": threshold})])
