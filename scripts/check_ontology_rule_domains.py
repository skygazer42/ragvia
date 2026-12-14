"""Compare publication checks with actual rule execution on small, exhaustive domains.

Run from the repository root with python -m scripts.check_ontology_rule_domains.
"""

import json
from datetime import UTC, date, datetime, timedelta
from itertools import combinations_with_replacement
from math import ulp

from app.rag.kg.enterprise_ontology.behaviors import evaluate_rule
from app.rag.kg.enterprise_ontology.definition import Fact, OntologyDefinition, PropertyType, RuleCondition

_NOW = datetime(2026, 1, 1, tzinfo=UTC)


def check_domain(kind: PropertyType, domain: list[Fact]) -> dict[str, int]:
    """Test adjacent values with one witness beyond each extreme literal."""
    model = OntologyDefinition.model_validate(
        {
            "schema_version": 1,
            "ontology": "checks",
            "object_types": {"item": {"key": ["id"], "properties": {"id": "string", "x": kind}}},
            "bindings": [
                {
                    "object_type": "item",
                    "role": "primary",
                    "asset_id": "fixture",
                    "identity_columns": ["id"],
                    "columns": {"id": "id", "x": "x"},
                }
            ],
            "rules": {
                "range": {
                    "object_type": "item",
                    "conditions": [{"property": "x", "operand": "literal", "operator": "eq", "value": str(domain[3])}],
                }
            },
        }
    )
    rule = model.rules["range"]
    predicates = [
        RuleCondition(property="x", operator=op, value=value.isoformat() if isinstance(value, date) else value)
        for op in ("eq", "ne", "lt", "le", "gt", "ge")
        for value in domain[1:-1]
    ]
    accepted = rejected = 0
    for size in range(1, 5):
        for conditions in combinations_with_replacement(predicates, size):
            rule.conditions = list(conditions)
            possible = any(
                evaluate_rule(rule, {"x": value}, _NOW, object_definition=model.object_types["item"]) == "true"
                for value in domain
            )
            try:
                model.validate_rules_for_publication()
            except ValueError as exc:
                if str(exc) != "Contradictory conditions for x in rule range":
                    raise
                rejected += 1
                published = False
            else:
                accepted += 1
                published = True
            if published != possible:
                raise AssertionError((kind, conditions, published, possible))
    return {"allowed": accepted, "rejected": rejected, "differences": 0}


def main() -> None:
    offsets = range(-3, 4)
    results = {
        "integer": check_domain("integer", list(offsets)),
        "float_around_zero": check_domain("number", [i * ulp(0.0) for i in offsets]),
        "float_around_1_5": check_domain("number", [1.5 + i * ulp(1.5) for i in offsets]),
        "leap_day": check_domain("date", [date(2024, 2, 29) + timedelta(days=i) for i in offsets]),
        "microseconds": check_domain("datetime", [_NOW + timedelta(microseconds=i) for i in offsets]),
    }
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
