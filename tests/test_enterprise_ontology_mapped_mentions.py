from uuid import uuid4

import pytest

from app.rag.kg.enterprise_ontology.definition import load_ontology_definition
from app.rag.kg.enterprise_ontology.metadata import GroundedValue
from app.rag.kg.enterprise_ontology.preview import ChunkPreview, PreviewEntity, PreviewRelation, _mapped_mentions
from app.rag.kg.extraction.evidence import EvidenceSpan

MODEL = """
schema_version: 1
ontology: maintenance
object_types:
  equipment:
    label: 设备
    key: [equipment_id]
    properties: {equipment_id: string, site: string}
  line:
    label: 产线
    key: [line_id]
    properties: {line_id: string}
  work_order:
    label: 维修工单
    key: [order_id]
    properties: {order_id: string, equipment_id: string, line_id: string, parent_id: string, plant: string}
relations:
  belongs: {from: work_order, to: equipment, cardinality: many_to_one, label: 工单归属于设备}
  located: {from: work_order, to: line, cardinality: many_to_one, label: 工单位于产线}
  derived: {from: work_order, to: work_order, cardinality: many_to_one, label: 工单派生自维修工单}
bindings:
  - role: primary
    object_type: work_order
    asset_id: orders
    identity_columns: [id]
    columns: {order_id: id, equipment_id: asset_id, line_id: line_ref, parent_id: parent_ref}
  - {role: primary, object_type: equipment, asset_id: machines, identity_columns: [id], columns: {equipment_id: id}}
  - {role: primary, object_type: line, asset_id: lines, identity_columns: [id], columns: {line_id: id}}
relation_bindings:
  belongs: {source_columns: [asset_id], target_columns: [id]}
  located: {source_columns: [line_ref], target_columns: [id]}
  derived: {source_columns: [parent_ref], target_columns: [id]}
"""
DEFINITION = load_ontology_definition(MODEL, format="yaml")
PHRASES = {"equipment_id": "归属于设备", "line_id": "位于产线", "parent_id": "派生自维修工单"}
KEYS = {"work_order": ["order_id"], "equipment": ["equipment_id"], "line": ["line_id"]}


def _span(quote):
    return EvidenceSpan(quote=quote, start_char=0, end_char=len(quote), source="quote")


def _entity(ident, kind, name, key_fields=None, **attributes):
    key_fields = KEYS[kind] if key_fields is None else key_fields
    values = {field: [name] for field in key_fields} | attributes
    return PreviewEntity(
        id=ident,
        name=name,
        object_type=kind,
        evidence=_span(name),
        key_fields=key_fields,
        attributes={
            field: [
                GroundedValue(value=value, value_type="string", evidence=_span(quote))
                for value, quote in (item if isinstance(item, tuple) else (item, item) for item in items)
            ]
            for field, items in values.items()
        },
    )


def _order(ident, name, *, hedge="", key_fields=None, identity=None, **targets):
    attributes = {
        field: [(target, f"工单 {name} {hedge}{PHRASES[field]} {target}。")] for field, target in targets.items()
    }
    return _entity(ident, "work_order", name, key_fields, **attributes, **(identity or {}))


def _edges(*entities, relations=()):
    result = ChunkPreview(
        document_id=uuid4(), chunk_id=uuid4(), page=1, entities=list(entities), relations=list(relations)
    )
    return [(edge.subject_id, edge.predicate, edge.object_id) for edge in _mapped_mentions(result, DEFINITION)]


def test_literal_assertions_recover_edges_in_predicate_then_entity_order():
    edges = _edges(
        _order("O1", "WO-1", equipment_id="E-1", line_id="L-1"),
        _order("O2", "WO-2", equipment_id="E-2", parent_id="WO-1"),
        _entity("M2", "equipment", "E-2"),
        _entity("M1", "equipment", "E-1"),
        _entity("L1", "line", "L-1"),
    )
    assert edges == [
        ("O1", "belongs", "M1"),
        ("O2", "belongs", "M2"),
        ("O1", "located", "L1"),
        ("O2", "derived", "O1"),
    ]


def test_recovered_edge_keeps_the_assertion_as_evidence():
    order = _order("O1", "WO-1", equipment_id="E-1")
    result = ChunkPreview(
        document_id=uuid4(), chunk_id=uuid4(), page=1, entities=[order, _entity("M1", "equipment", "E-1")]
    )
    [edge] = _mapped_mentions(result, DEFINITION)
    assert edge.evidence == order.attributes["equipment_id"][0].evidence


def test_duplicate_target_keys_are_ambiguous_unless_only_one_mention_resolves():
    order = _order("O1", "WO-1", equipment_id="E-1")
    assert _edges(order, _entity("M1", "equipment", "E-1"), _entity("M2", "equipment", "E-1")) == []
    unresolved = _entity("M2", "equipment", "E-1", equipment_id=["E-1", "E-9"])
    assert _edges(order, _entity("M1", "equipment", "E-1"), unresolved) == [("O1", "belongs", "M1")]


def test_a_mention_never_links_to_itself_but_can_link_to_another_mention_of_its_key():
    looped = _order("O1", "WO-1", parent_id="WO-1")
    assert _edges(looped) == []
    assert _edges(looped, _order("O2", "WO-1")) == [("O1", "derived", "O2")]


def test_an_existing_edge_blocks_recovery_only_for_its_subject_and_predicate():
    existing = PreviewRelation(subject_id="O1", predicate="belongs", object_id="M9", evidence=_span("x"))
    edges = _edges(
        _order("O1", "WO-1", equipment_id="E-1", line_id="L-1"),
        _order("O2", "WO-2", equipment_id="E-2"),
        _entity("M1", "equipment", "E-1"),
        _entity("M2", "equipment", "E-2"),
        _entity("L1", "line", "L-1"),
        relations=[existing],
    )
    assert edges == [("O2", "belongs", "M2"), ("O1", "located", "L1")]


@pytest.mark.parametrize(
    "source",
    [
        _order("O1", "WO-1", identity={"order_id": ["WO-1", "WO-2"]}, equipment_id="E-1"),
        _order("O1", "WO-1", key_fields=["plant", "order_id"], identity={"plant": ["P1"]}, equipment_id="E-1"),
        _order("O1", "WO-1", key_fields=[], equipment_id="E-1"),
    ],
    ids=["unresolved", "composite", "keyless"],
)
def test_sources_without_a_single_resolved_identifier_recover_nothing(source):
    assert _edges(source, _entity("M1", "equipment", "E-1")) == []


def test_composite_and_unresolved_targets_do_not_match_a_single_value():
    order = _order("O1", "WO-1", equipment_id="E-1")
    composite = _entity("M1", "equipment", "E-1", key_fields=["equipment_id", "site"])
    assert _edges(order, composite) == []
    assert _edges(order, _entity("M1", "equipment", "E-1", equipment_id=["E-1", "E-2"])) == []


def test_conflicting_target_values_on_the_source_recover_nothing():
    order = _entity(
        "O1",
        "work_order",
        "WO-1",
        equipment_id=[("E-1", "工单 WO-1 归属于设备 E-1。"), ("E-2", "工单 WO-1 归属于设备 E-2。")],
    )
    assert _edges(order, _entity("M1", "equipment", "E-1"), _entity("M2", "equipment", "E-2")) == []


@pytest.mark.parametrize("hedge", ["不", "可能", "并非"])
def test_negated_or_hedged_assertions_recover_nothing(hedge):
    assert _edges(_order("O1", "WO-1", hedge=hedge, equipment_id="E-1"), _entity("M1", "equipment", "E-1")) == []
