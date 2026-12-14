"""One rule evaluates each bound function against one set of facts."""

from datetime import UTC, datetime
from decimal import Decimal
from uuid import uuid4

import pytest

from app.rag.kg.enterprise_ontology import behaviors
from app.rag.kg.enterprise_ontology.definition import OntologyDefinition
from tests.test_enterprise_ontology_multi_assets import registered_sources as registered_sources


def _definition(source, *, second_filter="customer", first="lt", second="le"):
    payload = source.definition.model_dump(mode="json", by_alias=True)
    conditions = payload["rules"]["over_limit"]["conditions"]
    conditions[0]["operator"] = first
    conditions.append({**conditions[0], "operator": second, "function_filters": {"customer": second_filter}})
    return OntologyDefinition.model_validate(payload)


def _read(source, definition, *, account="reader"):
    return behaviors.read_rule(
        source.db,
        tenant_id=source.tenant_id,
        account_id=account,
        version_id=uuid4(),
        definition=definition,
        rule_id="over_limit",
        request=behaviors.RuleRequest(key={"id": "A"}, observed_at=datetime(2026, 11, 15, tzinfo=UTC)),
    )


def test_one_rule_does_not_mix_old_and_new_totals_during_an_append(registered_sources, monkeypatch):
    source = registered_sources
    source.opt_in()
    source.freeze()
    definition = _definition(source)
    definition.validate_rules_for_publication()
    evaluate = behaviors.evaluate_snapshot_metric
    totals = []

    def append_after_read(*args, **kwargs):
        result = evaluate(*args, **kwargs)
        totals.append(result.value)
        if len(totals) == 1:
            source.replay(identity="D")
        return result

    monkeypatch.setattr(behaviors, "evaluate_snapshot_metric", append_after_read)
    first = _read(source, definition)
    second = _read(source, definition)
    assert first.outcome == second.outcome == "true"
    assert [item.value for item in first.functions] == [37, 37]
    assert [item.value for item in second.functions] == [44, 44]
    assert totals == [37, 44]


@pytest.mark.parametrize("operators", [("lt", "ge"), ("le", "gt"), ("eq", "ne")])
def test_publication_rejects_impossible_comparisons_to_the_same_function(registered_sources, operators):
    definition = _definition(registered_sources, first=operators[0], second=operators[1])
    with pytest.raises(ValueError, match="Contradictory conditions for threshold in rule over_limit"):
        definition.validate_rules_for_publication()


def test_same_function_with_distinct_bindings_keeps_distinct_results(registered_sources):
    source = registered_sources
    definition = _definition(source, second_filter="id", first="gt", second="le")
    definition.validate_rules_for_publication()
    result = _read(source, definition)
    assert [item.query.filters for item in result.functions] == [{"customer": "G"}, {"customer": "A"}]
    assert result.outcome != "true"


def test_unavailable_function_is_not_retried_inside_the_same_rule(registered_sources, monkeypatch):
    source = registered_sources
    definition = _definition(source, first="gt", second="ge")
    evaluate = behaviors.evaluate_snapshot_metric
    attempts = []

    def unavailable_once(*args, **kwargs):
        attempts.append(kwargs["account_id"])
        if len(attempts) == 1:
            raise PermissionError("source unavailable")
        return evaluate(*args, **kwargs)

    monkeypatch.setattr(behaviors, "evaluate_snapshot_metric", unavailable_once)
    first = _read(source, definition)
    assert first.outcome == "unknown"
    assert first.functions == [] and attempts == ["reader"]
    second = _read(source, definition)
    assert second.outcome == "true" and attempts == ["reader", "reader"]


@pytest.mark.parametrize(
    ("operator", "metric", "expected"),
    [
        ("eq", "0.1", "true"),
        ("gt", "0.1", "false"),
        ("lt", "0.100000000000000001", "true"),
        ("gt", "0.099999999999999999", "true"),
    ],
)
def test_business_decimal_threshold_matches_an_exact_function_value(operator, metric, expected):
    rule = behaviors.RuleDefinition.model_validate(
        {
            "object_type": "order",
            "conditions": [
                {"property": "threshold", "operator": operator, "operand": "function", "function": "total_revenue"}
            ],
        }
    )
    assert (
        behaviors.evaluate_rule(
            rule, {"threshold": 0.1}, datetime(2026, 11, 15, tzinfo=UTC), function_values={0: Decimal(metric)}
        )
        == expected
    )
