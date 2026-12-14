from types import SimpleNamespace
from uuid import uuid4

import pytest

from app.rag.kg.enterprise_ontology.definition import load_ontology_definition
from app.rag.kg.enterprise_ontology.preview import chunk_source_hash, preview_ontology_extraction
from tests.test_enterprise_ontology_preview import MODEL


class GroundingClient:
    def __init__(self, source, entities, relations=None):
        self.source, self.entities = source, entities
        self.relations = relations if relations is not None else []

    async def chat_with_schema(self, messages, **kwargs):
        properties = kwargs["response_schema"]["properties"]
        if "events" in properties:
            return {"events": [{"title": "原文", "summary": self.source, "entities": self.entities}]}
        if "attributes" in properties:
            return {"attributes": [], "metadata": []}
        return {"relations": self.relations}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("phrase", "linked"),
    [
        ("归属于设备一号泵", True),
        ("归属于设备编号为", True),
        ("不归属于设备一号泵", False),
        ("和设备一号泵", False),
        ("可能归属于设备一号泵", False),
        ("归属于设备可能是", False),
        ("归属于设备并非", False),
        ("归属于设备编号不是", False),
        ("归属于设备暂未确认是否为", False),
    ],
)
async def test_declared_identity_and_explicit_mapped_relation_survive_a_model_omission(phrase, linked):
    model = """
schema_version: 1
ontology: maintenance
object_types:
  equipment:
    label: 设备
    key: [equipment_id]
    properties: {equipment_id: string}
  work_order:
    label: 维修工单
    key: [order_id]
    properties: {order_id: string, equipment_id: string}
relations:
  belongs: {from: work_order, to: equipment, cardinality: many_to_one, label: 工单归属于设备}
bindings:
  - {role: primary, object_type: work_order, asset_id: orders, identity_columns: [id], columns: {order_id: id, equipment_id: asset_id}}
  - {role: primary, object_type: equipment, asset_id: machines, identity_columns: [id], columns: {equipment_id: id}}
relation_bindings:
  belongs: {source_columns: [asset_id], target_columns: [id]}
"""
    source = f"工单 WO-01 {phrase} E-102。"

    class Client(GroundingClient):
        async def chat_with_schema(self, messages, **kwargs):
            if "attributes" in kwargs["response_schema"]["properties"]:
                return {
                    "attributes": [{"entity_id": "E1", "field": "equipment_id", "value": "E-102", "quote": source}],
                    "metadata": [],
                }
            return await super().chat_with_schema(messages, **kwargs)

    chunk = SimpleNamespace(id=uuid4(), document_id=uuid4(), page_number=1, content=source)
    entities = [
        {"type": "work_order", "name": "WO-01", "evidence_quote": source},
        {"type": "equipment", "name": "E-102", "evidence_quote": source},
    ]
    [result] = await preview_ontology_extraction(
        load_ontology_definition(model, format="yaml"), [chunk], llm_client=Client(source, entities)
    )
    assert [entity.business_key for entity in result.entities] == [{"order_id": "WO-01"}, {"equipment_id": "E-102"}]
    assert [edge.predicate for edge in result.relations] == (["belongs"] if linked else [])
    if linked:
        [relation] = result.relations
        assert (relation.subject_id, relation.object_id) == ("E1", "E2")
        assert source[relation.evidence.start_char : relation.evidence.end_char] == relation.evidence.quote


async def _extract(source, entities, *, model=MODEL, relations=None):
    chunk = SimpleNamespace(id=uuid4(), document_id=uuid4(), page_number=1, content=source)
    [result] = await preview_ontology_extraction(
        load_ontology_definition(model, format="yaml"),
        [chunk],
        llm_client=GroundingClient(source, entities, relations),
    )
    assert result.source_hash == chunk_source_hash(chunk)
    return result


@pytest.mark.asyncio
async def test_unique_typed_name_can_locate_its_own_source_when_the_quote_is_omitted():
    source = "设备一号泵 E-104 安装在产线 LINE-A。设备二号泵 E-103 安装在产线 LINE-B。"
    model = MODEL.replace(
        "  work_order:", "  line: {label: 产线, key: [line_id], properties: {line_id: string}}\n  work_order:"
    )
    items = [
        ("equipment", "设备一号泵 E-104"),
        ("line", "产线 LINE-A"),
        ("equipment", "设备二号泵 E-103"),
        ("line", "产线 LINE-B"),
    ]
    result = await _extract(source, [{"type": t, "name": n} for t, n in items], model=model)
    assert [e.name for e in result.entities] == [name for _, name in items]
    for entity in result.entities:
        span = entity.evidence
        assert source[span.start_char : span.end_char] == span.quote
        assert entity.business_key is not None


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("source", "name", "kind"),
    [
        ("设备一号泵 E-104。设备一号泵 E-104。", "设备一号泵 E-104", "equipment"),
        ("设备一号泵 E-104。", "设备一号泵 E-10", "equipment"),
        ("设备一号泵 E-104。", "设备一号泵 E-104", "work_order"),
        ("设备一号泵 E-104。", "设备一号泵 E-999", "equipment"),
    ],
)
async def test_missing_quote_cannot_identify_ambiguous_or_incorrect_mentions(source, name, kind):
    result = await _extract(source, [{"name": name, "type": kind}])
    assert not result.entities


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("source", "names"),
    [
        (
            "维修工单关闭后应记录处理过程、维修人员和完成时间。逾期工单应先核对状态与截止时间，再安排处理。",
            ["处理过程", "维修人员", "完成时间", "状态", "截止时间"],
        ),
        ("审批完成后须登记审核意见、经办单位以及受理日期。", ["审核意见", "经办单位", "受理日期"]),
        (
            "The report must record serial number, owner and inspection result.",
            ["serial number", "owner", "inspection result"],
        ),
    ],
)
async def test_instructional_field_lists_are_not_object_instances(source, names):
    result = await _extract(source, [{"name": name, "type": "equipment", "evidence_quote": source} for name in names])
    assert result.entities == result.relations == []
    assert {item.candidate for item in result.rejected} == set(names)
    assert {item.reason for item in result.rejected} == {"entity_is_field"}


@pytest.mark.asyncio
async def test_grounded_name_with_a_conflicting_source_type_is_rejected():
    result = await _extract(
        "已核对工单 WO-01 和设备 E-102。",
        [
            {"name": "WO-01", "type": "equipment", "evidence_quote": "工单 WO-01"},
            {"name": "E-102", "type": "work_order", "evidence_quote": "设备 E-102"},
        ],
    )
    assert result.entities == []
    assert {item.reason for item in result.rejected} == {"entity_object_type_mismatch"}


@pytest.mark.asyncio
async def test_declared_property_labels_are_not_unresolved_equipment():
    model = MODEL.replace(
        "properties: {id: string}", "properties: {id: string, pressure: {type: integer, label: 压力}}", 1
    )
    result = await _extract(
        "控制台显示压力。", [{"name": "压力", "type": "equipment", "evidence_quote": "压力"}], model=model
    )
    assert result.entities == []
    assert result.rejected[0].reason == "entity_is_field"


@pytest.mark.asyncio
async def test_named_objects_unresolved_mentions_and_grounded_relations_remain():
    first = "工单 WO-01 关联设备空压机。"
    second = "另有空压机待登记。"
    result = await _extract(
        first + second,
        [
            {"name": "WO-01", "type": "work_order", "evidence_quote": "工单 WO-01"},
            {"name": "空压机", "type": "equipment", "evidence_quote": "设备空压机"},
            {"name": "空压机", "type": "equipment", "evidence_quote": second},
        ],
        relations=[
            {"subject_id": "E1", "object_id": "E2", "predicate": "order_for_equipment", "evidence_quote": first}
        ],
    )
    assert [item.name for item in result.entities] == ["WO-01", "空压机", "空压机"]
    assert result.entities[0].business_key == {"id": "WO-01"}
    assert all(item.identity_status == "unresolved" for item in result.entities[1:])
    assert len(result.relations) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("display_name", [False, True])
async def test_typed_named_objects_inside_an_instruction_list_are_preserved(display_name):
    source = "巡检人员应记录设备 E-102 和工单 WO-01。"
    result = await _extract(
        source,
        [
            {"name": "设备 E-102" if display_name else "E-102", "type": "equipment", "evidence_quote": "设备 E-102"},
            {"name": "工单 WO-01" if display_name else "WO-01", "type": "work_order", "evidence_quote": "工单 WO-01"},
        ],
    )
    assert [item.business_key for item in result.entities] == [{"id": "E-102"}, {"id": "WO-01"}]


@pytest.mark.asyncio
async def test_generic_type_names_are_not_specific_object_mentions():
    result = await _extract(
        "设备应定期维护，工单关闭后应归档。",
        [
            {"name": "设备", "type": "equipment", "evidence_quote": "设备应定期维护"},
            {"name": "工单", "type": "work_order", "evidence_quote": "工单关闭后应归档"},
        ],
    )
    assert result.entities == []
    assert {item.reason for item in result.rejected} == {"generic_object_type"}


@pytest.mark.asyncio
async def test_extraction_fingerprints_source_before_awaiting_model_output():
    source = "设备 E-102。"
    chunk = SimpleNamespace(id=uuid4(), document_id=uuid4(), page_number=1, content=source)
    original = chunk_source_hash(chunk)

    class MutatingClient(GroundingClient):
        async def chat_with_schema(self, messages, **kwargs):
            result = await super().chat_with_schema(messages, **kwargs)
            chunk.content = "设备 E-103。"
            return result

    [result] = await preview_ontology_extraction(
        load_ontology_definition(MODEL, format="yaml"),
        [chunk],
        llm_client=MutatingClient(
            source,
            [{"name": "E-102", "type": "equipment", "evidence_quote": source}],
        ),
    )
    assert result.source_hash == original != chunk_source_hash(chunk)
    assert result.entities[0].name == "E-102"
