"""Offline checks against a scanning reference for the maintenance fixture."""

import random
import re
import unicodedata

import pytest

from app.rag.kg.enterprise_ontology.definition import Fact
from app.rag.kg.enterprise_ontology.preview import ChunkPreview, PreviewEntity, PreviewRelation, _mapped_mentions
from scripts.perf.pstack_mapped_mentions import chunk, entity, fuzz_case, workload
from tests.test_enterprise_ontology_mapped_mentions import DEFINITION

CONTRACTS = (
    ("belongs", "equipment_id", "equipment", "归属于设备"),
    ("located", "line_id", "line", "位于产线"),
    ("derived", "parent_id", "work_order", "派生自维修工单"),
)
UNCERTAIN_DESCRIPTIONS = (
    "不是",
    "并非",
    "不为",
    "不属于",
    "不能确认",
    "并不",
    "尚未",
    "未确定",
    "未确认",
    "待核实",
    "可能",
    "是否",
    "疑似",
    "或许",
    "不一定",
    "未必",
    "不确定",
    "待确认",
    "未核实",
)


def _single_key(mention: PreviewEntity) -> Fact | None:
    if len(mention.key_fields) != 1:
        return None
    values = {value.value for value in mention.attributes.get(mention.key_fields[0], [])}
    return next(iter(values)) if len(values) == 1 else None


def _mentions(quote: str, name: str) -> bool:
    def normalize(text: str) -> str:
        text = " ".join(unicodedata.normalize("NFKC", text).split())
        return text.strip(" \t\r\n,.;:!?，。；：！？、\"'`“”‘’()（）[]【】").casefold()

    quote, name = normalize(quote), normalize(name)
    if re.fullmatch(r"[a-z0-9_-]+", name):
        return name in re.findall(r"[a-zA-Z0-9_-]+", quote)
    return bool(name) and "".join(name.split()) in "".join(quote.split())


def scanning_reference(result: ChunkPreview) -> list[PreviewRelation]:
    """Scan all target mentions and existing edges without using recovery indexes."""
    recovered = []
    for predicate, field, target_type, phrase in CONTRACTS:
        for source in result.entities:
            identifier = _single_key(source)
            if source.object_type != "work_order" or not isinstance(identifier, str):
                continue
            key_field = source.key_fields[0]
            if key_field != "id" and not key_field.endswith("_id"):
                continue
            values = source.attributes.get(field, [])
            if len(values) != 1 or any(
                edge.subject_id == source.id and edge.predicate == predicate for edge in result.relations
            ):
                continue
            value = values[0]
            if not isinstance(value.value, str):
                continue
            targets = [
                target
                for target in result.entities
                if target.object_type == target_type and target.id != source.id and _single_key(target) == value.value
            ]
            if len(targets) != 1:
                continue
            quote = value.evidence.quote
            if not all(_mentions(quote, mention.name) for mention in (source, targets[0])):
                continue
            pattern = (
                rf"工单\s*{re.escape(identifier)}\s*{re.escape(phrase)}"
                rf"(?P<description>[\u4e00-\u9fff]{{0,16}})\s*{re.escape(value.value)}[。.]?"
            )
            match = re.fullmatch(pattern, quote.strip())
            if match is not None and not any(word in match["description"] for word in UNCERTAIN_DESCRIPTIONS):
                recovered.append(
                    PreviewRelation(
                        subject_id=source.id, predicate=predicate, object_id=targets[0].id, evidence=value.evidence
                    )
                )
    return recovered


@pytest.mark.parametrize(
    ("description", "linked"),
    [
        ("编号为", True),
        ("一号泵", True),
        ("可能是", False),
        ("不一定是", False),
        ("未必是", False),
        ("尚不确定为", False),
        ("待确认编号", False),
        ("未核实编号", False),
    ],
)
def test_recovery_requires_an_affirmative_description(description: str, linked: bool) -> None:
    quote = f"工单 WO-1 归属于设备{description} E-1。"
    result = ChunkPreview.model_validate(
        chunk(
            [
                entity("O1", "work_order", "WO-1", {"order_id": [("WO-1", "WO-1")], "equipment_id": [("E-1", quote)]}),
                entity("M1", "equipment", "E-1", {"equipment_id": [("E-1", "E-1")]}),
            ],
            [],
        )
    )
    expected = (
        [
            PreviewRelation(
                subject_id="O1",
                predicate="belongs",
                object_id="M1",
                evidence=result.entities[0].attributes["equipment_id"][0].evidence,
            )
        ]
        if linked
        else []
    )
    assert _mapped_mentions(result, DEFINITION) == expected
    assert scanning_reference(result) == expected


@pytest.mark.parametrize("seed", [20261214, 20261215, 20261216])
def test_indexed_recovery_matches_scanning_reference(seed: int) -> None:
    rng = random.Random(seed)
    recovered = 0
    for case in range(1000):
        result = ChunkPreview.model_validate(fuzz_case(rng))
        expected = scanning_reference(result)
        assert _mapped_mentions(result, DEFINITION) == expected, (seed, case)
        recovered += len(expected)
    assert recovered > 0


@pytest.mark.parametrize("size", [10, 40, 160])
def test_mixed_workloads_preserve_reference_edges_and_evidence(size: int) -> None:
    result = ChunkPreview.model_validate(workload(size))
    expected = scanning_reference(result)
    assert expected
    assert _mapped_mentions(result, DEFINITION) == expected
