"""Rule validation keeps its semantics without rescanning bindings per rule."""

import pytest
from pydantic import ValidationError

from app.rag.kg.enterprise_ontology.definition import OntologyDefinition
from scripts.perf.pstack_ontology_chain_bench import definition_payload


def test_rule_properties_include_enrichment_bindings():
    payload = definition_payload(1, 1)
    payload["object_types"]["object_0"]["properties"]["extra_status"] = "string"
    payload["bindings"].append({"object_type": "object_0", "role": "enrichment", "asset_id": "extra",
                                "identity_columns": ["external_id"], "columns": {"extra_status": "state"}})
    payload["rules"]["rule_0"]["conditions"][0] = {"property": "extra_status", "operator": "eq", "value": "READY"}
    model = OntologyDefinition.model_validate(payload)
    assert model.rules["rule_0"].conditions[0].property == "extra_status"
    assert model.rules["rule_0"].conditions[1].function == "function_0"


@pytest.mark.parametrize(("change", "message"), [
    ("property", "Unbound property"), ("function", "Invalid function operand"),
    ("filter", "Invalid function operand"), ("observed_at", "Invalid operand"),
    ("enum", "declared enumeration"),
])
def test_invalid_rule_dependencies_remain_explicit(change, message):
    payload = definition_payload(1, 1)
    conditions = payload["rules"]["rule_0"]["conditions"]
    if change == "property":
        conditions[0]["property"] = "absent"
    elif change == "function":
        conditions[1]["function"] = "absent"
    elif change == "filter":
        conditions[1]["function_filters"] = {"id": "absent"}
    elif change == "observed_at":
        conditions[1] = {"property": "load", "operator": "gt", "operand": "observed_at"}
    else:
        conditions[0]["value"] = "NOT_DECLARED"
    with pytest.raises(ValidationError, match=message):
        OntologyDefinition.model_validate(payload)


def test_missing_primary_binding_keeps_the_rule_validation_error():
    payload = definition_payload(1, 1)
    payload.update(bindings=[], metrics={}, functions={})
    payload["rules"]["rule_0"]["conditions"] = [{"property": "status", "operator": "eq", "value": "OPEN"}]
    with pytest.raises(ValidationError, match="Unbound property status in rule rule_0"):
        OntologyDefinition.model_validate(payload)


@pytest.mark.parametrize("rule_count", [0, 90])
def test_binding_scan_work_does_not_grow_with_rule_count(rule_count):
    model = OntologyDefinition.model_validate(definition_payload(3, rule_count))
    primary = {binding.object_type: binding for binding in model.bindings if binding.role == "primary"}

    class CountedBindings(list):
        scans = 0

        def __iter__(self):
            self.scans += 1
            return super().__iter__()

    counted = CountedBindings(model.bindings)
    model.bindings = counted
    before = model.model_dump(mode="json", by_alias=True)
    counted.scans = 0
    model._validate_behaviors(primary)
    assert counted.scans <= (1 if rule_count else 0)
    assert model.model_dump(mode="json", by_alias=True) == before
