"""Offline selection, scope preservation and prompt sizing on synthetic catalogues."""

import json
from uuid import UUID

import pytest

from app.rag.kg.enterprise_ontology.definition import MetricDefinition, OntologyDefinition
from app.rag.kg.enterprise_ontology.planning_catalogue import select_planning_catalogue


def _catalogue_payload(size: int) -> dict:
    objects = {}
    bindings = []
    metrics = {}
    for index in range(size):
        properties = {
            "k9": {"type": "string", "required": True},
            "v2": {"type": "number", "label": "Magnitude"},
            "g6": {"type": "string", "label": "Division"},
            "g7": {"type": "string", "label": "Stratum"},
            "s4": {"type": "string", "enum": ["included", "excluded"]},
            "t8": {"type": "datetime"},
        }
        objects[f"o_{index}"] = {
            "label": f"Entity{index}",
            "key": ["k9"],
            "properties": properties,
        }
        bindings.append(
            {
                "object_type": f"o_{index}",
                "role": "primary",
                "asset_id": f"asset_{index}",
                "row_access_column": "access_scope",
                "identity_columns": ["k9"],
                "columns": {name: f"physical_{name}" if name != "k9" else "k9" for name in properties},
            }
        )
        metrics[f"m_{index}"] = {
            "label": f"Reading{index}",
            "object_type": f"o_{index}",
            "property": "v2",
            "aggregate": "sum",
            "allowed_filters": ["g6", "g7", "v2", "t8"],
            "dimensions": ["g6", "g7"],
            "required_filters": {"s4": "included"},
            "time_property": "t8",
            "before_observation": True,
        }
    return {
        "schema_version": 1,
        "ontology": "synthetic",
        "object_types": objects,
        "bindings": bindings,
        "metrics": metrics,
    }


def _catalogue(size: int = 100) -> OntologyDefinition:
    return OntologyDefinition.model_validate(_catalogue_payload(size))


def _prompt_catalogue(definition: OntologyDefinition) -> dict:
    """The catalogue shape consumed by the planner, excluding SQL and sources."""
    return {
        "object_types": {
            name: {
                "label": obj.label or name,
                "business_key_fields": obj.key,
                "business_key_prefix": obj.key_prefix,
                "display_property": obj.display_property,
                "properties": {
                    field: prop.model_dump(include={"type", "label", "enum"}, exclude_defaults=True)
                    for field, prop in obj.properties.items()
                },
            }
            for name, obj in definition.object_types.items()
        },
        "metrics": {
            name: {
                **metric.model_dump(exclude={"required_filters"}, exclude_defaults=True),
                "dimension_labels": {
                    field: definition.object_types[metric.object_type].properties[field].label or field
                    for field in metric.dimensions
                },
            }
            for name, metric in definition.metrics.items()
        },
        "named_queries": {
            name: query.model_dump(exclude={"sql", "sources"}, exclude_defaults=True)
            for name, query in definition.named_queries.items()
        },
        "concepts": {
            name: concept.model_dump(exclude={"sources"}, exclude_defaults=True)
            for name, concept in definition.concepts.items()
        },
        "rules": {name: item.model_dump(exclude_defaults=True) for name, item in definition.rules.items()},
        "relations": {
            name: item.model_dump(by_alias=True, exclude_defaults=True) for name, item in definition.relations.items()
        },
        "functions": {
            name: item.model_dump(mode="json", exclude={"generated_candidate_id"}, exclude_defaults=True)
            for name, item in definition.functions.items()
        },
        "actions": {
            name: {"object_type": item.object_type, "label": item.label, "parameters": item.model_dump()["parameters"]}
            for name, item in definition.actions.items()
        },
    }


def _prompt_chars(definition: OntologyDefinition) -> int:
    return len(json.dumps(_prompt_catalogue(definition), ensure_ascii=False, separators=(",", ":")))


@pytest.mark.parametrize(
    ("object_label", "object_alias", "metric_label", "metric_alias", "field_alias"),
    [
        ("Vesper", "Nacre", "Radiance", "Glimmer", "Facet"),
        ("Zorlin", "Tavric", "Quenith", "Brelvo", "Plenum"),
        ("玉衡", "天璇", "辉量", "光度", "分区"),
    ],
)
def test_thousand_entry_catalogues_keep_scope_and_all_fields(
    object_label: str, object_alias: str, metric_label: str, metric_alias: str, field_alias: str, record_property
) -> None:
    payload = _catalogue_payload(1000)
    payload["object_types"]["o_0"].update(label=object_label, aliases=[object_alias])
    payload["object_types"]["o_0"]["properties"]["g6"]["aliases"] = [field_alias]
    payload["metrics"]["m_0"].update(label=metric_label, aliases=[metric_alias])
    definition = OntologyDefinition.model_validate(payload)
    original = definition.model_dump()

    selected = select_planning_catalogue(definition, [f"{object_alias} {metric_alias} {field_alias} Q"])

    assert list(selected.object_types) == ["o_0"]
    assert list(selected.metrics) == ["m_0"]
    assert selected.object_types["o_0"] is definition.object_types["o_0"]
    assert selected.metrics["m_0"] is definition.metrics["m_0"]
    assert selected.bindings == [definition.bindings[0]]
    assert selected.bindings[0] is definition.bindings[0]
    assert selected.bindings[0].row_access_column == "access_scope"
    assert selected.metrics["m_0"].required_filters == {"s4": "included"}
    assert selected.metrics["m_0"].dimensions == ["g6", "g7"]
    assert selected.metrics["m_0"].allowed_filters == ["g6", "g7", "v2", "t8"]
    assert set(selected.object_types["o_0"].properties) == {"k9", "v2", "g6", "g7", "s4", "t8"}
    assert definition.model_dump() == original
    before, after = _prompt_chars(definition), _prompt_chars(selected)
    record_property("full_catalogue_chars", before)
    record_property("selected_catalogue_chars", after)
    assert after < before / 100


def test_specific_metric_can_prune_a_large_single_object_catalogue() -> None:
    payload = _catalogue_payload(1)
    prototype = payload["metrics"].pop("m_0")
    payload["metrics"] = {f"metric_{i}": {**prototype, "label": f"Signal{i}"} for i in range(150)}
    payload["metrics"]["metric_37"]["aliases"] = ["Iridescence"]
    definition = OntologyDefinition.model_validate(payload)

    selected = select_planning_catalogue(definition, ["Iridescence"])

    assert list(selected.metrics) == ["metric_37"]
    assert selected.object_types["o_0"] is definition.object_types["o_0"]
    assert selected.metrics["metric_37"] is definition.metrics["metric_37"]


def test_shared_property_alias_preserves_every_possible_owner() -> None:
    payload = _catalogue_payload(100)
    for index in (7, 23):
        payload["object_types"][f"o_{index}"]["properties"]["v2"]["aliases"] = ["Prismatic"]
    definition = OntologyDefinition.model_validate(payload)

    selected = select_planning_catalogue(definition, ["Prismatic"])

    assert set(selected.object_types) == {"o_7", "o_23"}
    assert set(selected.metrics) == {"m_7", "m_23"}


def test_duplicate_names_and_partial_label_terms_are_never_ranked_away() -> None:
    payload = _catalogue_payload(100)
    payload["metrics"]["m_7"]["label"] = "Prismatic output"
    payload["metrics"]["m_23"]["label"] = "Prismatic density"
    payload["metrics"]["m_41"]["aliases"] = ["Prismatic"]
    definition = OntologyDefinition.model_validate(payload)

    selected = select_planning_catalogue(definition, ["Prismatic"])

    assert set(selected.metrics) == {"m_7", "m_23", "m_41"}
    assert set(selected.object_types) == {"o_7", "o_23", "o_41"}


def test_more_than_a_hundred_ambiguous_matches_are_kept() -> None:
    payload = _catalogue_payload(120)
    for metric in payload["metrics"].values():
        metric["label"] = "Prismatic"
    definition = OntologyDefinition.model_validate(payload)

    assert select_planning_catalogue(definition, ["Prismatic"]) is definition


def test_duplicate_object_aliases_keep_all_metric_families() -> None:
    payload = _catalogue_payload(100)
    payload["object_types"]["o_7"]["aliases"] = ["Floret"]
    payload["object_types"]["o_23"]["aliases"] = ["Floret"]
    definition = OntologyDefinition.model_validate(payload)

    selected = select_planning_catalogue(definition, ["Floret"])

    assert set(selected.object_types) == {"o_7", "o_23"}
    assert set(selected.metrics) == {"m_7", "m_23"}


def test_explicit_identifiers_are_case_insensitive_and_do_not_match_prefixes() -> None:
    payload = _catalogue_payload(100)
    payload["metrics"]["CamelSignal"] = payload["metrics"].pop("m_7")
    definition = OntologyDefinition.model_validate(payload)

    selected = select_planning_catalogue(definition, ["M_1 and camelsignal"])

    assert set(selected.metrics) == {"m_1", "CamelSignal"}
    assert set(selected.object_types) == {"o_1", "o_7"}
    assert "m_10" not in selected.metrics


def test_a_later_explicit_identifier_survives_an_earlier_substring() -> None:
    definition = _catalogue()

    selected = select_planning_catalogue(definition, ["xm_7suffix followed by M_7"])

    assert set(selected.metrics) == {"m_7"}


def test_embedded_unspaced_labels_and_full_width_identifiers_match() -> None:
    payload = _catalogue_payload(100)
    payload["object_types"]["o_8"]["label"] = "玉衡"
    definition = OntologyDefinition.model_validate(payload)

    selected = select_planning_catalogue(definition, ["请看玉衡的情况，以及Ｍ＿１２"])

    assert set(selected.metrics) == {"m_8", "m_12"}


def test_recent_turns_preserve_inherited_objects_metrics_and_grouping_fields() -> None:
    definition = _catalogue()

    selected = select_planning_catalogue(definition, ["m_7", "m_23", "g6 Q; g7 Z"])

    assert set(selected.metrics) == {"m_7", "m_23"}
    assert set(selected.object_types) == {"o_7", "o_23"}
    for name in selected.object_types:
        assert selected.object_types[name].properties is definition.object_types[name].properties


def test_named_queries_concepts_and_descriptions_keep_declared_context() -> None:
    payload = _catalogue_payload(100)
    payload["named_queries"] = {
        "q_cross": {
            "label": "Crossing",
            "description": "Quasar trajectories",
            "objects": ["o_5", "o_9"],
            "sql": "SELECT a.v2 FROM o_5 a JOIN o_9 b ON a.k9 = b.k9 WHERE a.s4 = 'included'",
            "parameters": {"scope": {"object_type": "o_9"}},
            "sources": [UUID(int=1)],
        },
        "q_other": {"label": "Other", "description": "Nebula", "objects": ["o_70"], "sql": "SELECT v2 FROM o_70"},
    }
    payload["concepts"] = {
        "c_context": {"label": "Context", "description": "Quasar semantics", "sources": [UUID(int=2)]},
        "c_other": {"label": "Other", "description": "Nebula", "sources": [UUID(int=3)]},
    }
    definition = OntologyDefinition.model_validate(payload)

    selected = select_planning_catalogue(definition, ["Quasar"])

    assert list(selected.named_queries) == ["q_cross"]
    assert list(selected.concepts) == ["c_context"]
    assert set(selected.object_types) == {"o_5", "o_9"}
    assert selected.named_queries["q_cross"] is definition.named_queries["q_cross"]
    assert selected.concepts["c_context"] is definition.concepts["c_context"]


def test_object_match_keeps_queries_whose_labels_do_not_match() -> None:
    payload = _catalogue_payload(100)
    payload["object_types"]["o_5"]["aliases"] = ["Floret"]
    payload["named_queries"] = {
        "q_cross": {"label": "Crossing", "description": "Prism", "objects": ["o_5", "o_9"], "sql": "SELECT 1"}
    }
    definition = OntologyDefinition.model_validate(payload)

    selected = select_planning_catalogue(definition, ["Floret"])

    assert "q_cross" in selected.named_queries
    assert set(selected.object_types) == {"o_5", "o_9"}


def test_action_workflow_rule_function_and_formula_dependencies_are_closed() -> None:
    payload = _catalogue_payload(100)
    payload["metrics"]["m_1"].update(formula={"operation": "ratio", "metric": "m_2"}, dimensions=[])
    payload["functions"] = {"f_guard": {"metric": "m_1"}, "f_base": {"metric": "m_2"}, "f_other": {"metric": "m_80"}}
    payload["rules"] = {
        "r_guard": {
            "object_type": "o_0",
            "conditions": [
                {
                    "property": "v2",
                    "operator": "ge",
                    "operand": "function",
                    "function": "f_guard",
                    "function_filters": {"g6": "g7"},
                }
            ],
        },
        "r_second": {"object_type": "o_0", "conditions": [{"property": "v2", "operator": "gt", "value": 0}]},
        "r_other": {"object_type": "o_80", "conditions": [{"property": "v2", "operator": "gt", "value": 0}]},
    }
    payload["actions"] = {
        "a_first": {
            "label": "Ignite",
            "object_type": "o_0",
            "target": "registered_handler",
            "preconditions": ["r_guard"],
            "approval_required": True,
            "parameters": {"motive": {"type": "string", "required": True}},
        },
        "a_second": {"object_type": "o_0", "target": "next_handler", "preconditions": ["r_second"]},
        "a_other": {"object_type": "o_80", "target": "other_handler", "preconditions": ["r_other"]},
    }
    payload["action_workflows"] = {"w_pair": {"actions": ["a_first", "a_second"]}}
    definition = OntologyDefinition.model_validate(payload)

    selected = select_planning_catalogue(definition, ["Ignite"])

    assert set(selected.metrics) == {"m_1", "m_2"}
    assert set(selected.functions) == {"f_guard", "f_base"}
    assert set(selected.rules) == {"r_guard", "r_second"}
    assert set(selected.actions) == {"a_first", "a_second"}
    assert list(selected.action_workflows) == ["w_pair"]
    assert set(selected.object_types) == {"o_0", "o_1", "o_2"}
    assert selected.actions["a_first"] is definition.actions["a_first"]
    assert selected.rules["r_guard"] is definition.rules["r_guard"]
    assert selected.metrics["m_1"].formula is definition.metrics["m_1"].formula


@pytest.mark.parametrize("anchor", ["o_0", "o_4"])
def test_every_supported_directed_path_and_parallel_relation_is_kept(anchor: str) -> None:
    payload = _catalogue_payload(100)
    edges = [(f"r_{i}", f"o_{i}", f"o_{i + 1}") for i in range(5)]
    edges.extend([("r_parallel", "o_1", "o_2"), ("r_unrelated", "o_80", "o_81")])
    payload["relations"] = {
        name: {"from": source, "to": target, "cardinality": "many_to_one"} for name, source, target in edges
    }
    payload["relation_bindings"] = {name: {"source_columns": ["k9"], "target_columns": ["k9"]} for name, _, _ in edges}
    definition = OntologyDefinition.model_validate(payload)

    selected = select_planning_catalogue(definition, [anchor])

    assert {"r_0", "r_1", "r_2", "r_3", "r_parallel"} <= selected.relations.keys()
    assert {"o_0", "o_1", "o_2", "o_3", "o_4"} <= selected.object_types.keys()
    assert {"m_0", "m_1", "m_2", "m_3", "m_4"} <= selected.metrics.keys()
    assert "r_unrelated" not in selected.relations
    assert selected.relation_bindings.keys() == selected.relations.keys()
    for name in selected.relation_bindings:
        assert selected.relation_bindings[name] is definition.relation_bindings[name]
    if anchor == "o_0":
        assert "r_4" not in selected.relations


def test_cyclic_relation_graphs_terminate_without_dropping_supported_hops() -> None:
    payload = _catalogue_payload(100)
    payload["relations"] = {
        "r_out": {"from": "o_0", "to": "o_1", "cardinality": "many_to_many"},
        "r_back": {"from": "o_1", "to": "o_0", "cardinality": "many_to_many"},
        "r_exit": {"from": "o_1", "to": "o_2", "cardinality": "many_to_many"},
    }
    definition = OntologyDefinition.model_validate(payload)

    selected = select_planning_catalogue(definition, ["o_0"])

    assert set(selected.relations) == {"r_out", "r_back", "r_exit"}
    assert set(selected.object_types) == {"o_0", "o_1", "o_2"}


def test_subclasses_and_non_planning_metadata_survive_shallow_projection() -> None:
    class SpecializedMetric(MetricDefinition):
        pass

    class SpecializedOntology(OntologyDefinition):
        provenance: str = "retained"

    payload = _catalogue_payload(100)
    payload["metrics"]["m_7"] = SpecializedMetric.model_validate(payload["metrics"]["m_7"])
    payload["document_metadata"] = {"note": {"type": "string"}}
    payload["document_templates"] = {
        "summary": {
            "title": "Summary",
            "fields": {"note": {"label": "Note", "source": "metadata", "metadata_field": "note"}},
        }
    }
    definition = SpecializedOntology.model_validate(payload)

    selected = select_planning_catalogue(definition, ["m_7"])

    assert isinstance(selected, SpecializedOntology)
    assert selected.provenance == "retained"
    assert selected.metrics["m_7"] is definition.metrics["m_7"]
    assert selected.document_metadata is definition.document_metadata
    assert selected.document_templates is definition.document_templates


@pytest.mark.parametrize("turns", [[], [""], ["  ", "\n"], ["Unresolvable utterance"]])
def test_empty_or_unresolved_questions_keep_the_full_catalogue(turns: list[str]) -> None:
    definition = _catalogue()

    assert select_planning_catalogue(definition, turns) is definition


def test_small_definitions_remain_the_same_instance() -> None:
    definition = _catalogue(3)

    assert select_planning_catalogue(definition, ["m_1"]) is definition


def test_opaque_unlabelled_entries_do_not_create_an_arbitrary_selection() -> None:
    payload = _catalogue_payload(100)
    for obj in payload["object_types"].values():
        obj.pop("label")
    for metric in payload["metrics"].values():
        metric.pop("label")
    definition = OntologyDefinition.model_validate(payload)

    assert select_planning_catalogue(definition, ["Unresolvable utterance"]) is definition
