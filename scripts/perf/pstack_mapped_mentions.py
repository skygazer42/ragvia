"""Compare ontology mapped-mention recovery between two copies of preview.py."""

import argparse
import cProfile
import hashlib
import importlib.util
import json
import pstats
import random
import re
import statistics
import sys
import time
from io import StringIO
from pathlib import Path
from uuid import UUID

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from app.rag.kg.enterprise_ontology.definition import load_ontology_definition  # noqa: E402

PREVIEW = Path("app/rag/kg/enterprise_ontology/preview.py")
MODEL = """
schema_version: 1
ontology: maintenance
object_types:
  equipment:
    label: 设备
    key: [equipment_id]
    properties: {equipment_id: string}
  line:
    label: 产线
    key: [line_id]
    properties: {line_id: string}
  work_order:
    label: 维修工单
    key: [order_id]
    properties: {order_id: string, equipment_id: string, line_id: string, parent_id: string}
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
KEYS = {"work_order": ["order_id"], "equipment": ["equipment_id"], "line": ["line_id"]}
PHRASES = {"equipment_id": "归属于设备", "line_id": "位于产线", "parent_id": "派生自维修工单"}


def load_preview(root: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, root / PREVIEW)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def span(quote):
    return {"quote": quote, "start_char": 0, "end_char": len(quote), "source": "quote"}


def entity(ident, kind, name, attributes, key_fields=None):
    return {
        "id": ident,
        "name": name,
        "object_type": kind,
        "evidence": span(name),
        "key_fields": KEYS[kind] if key_fields is None else key_fields,
        "attributes": {
            field: [{"value": value, "value_type": "string", "evidence": span(quote)} for value, quote in values]
            for field, values in attributes.items()
        },
    }


def assertion(order, field, target, *, hedge=""):
    return f"工单 {order} {hedge}{PHRASES[field]} {target}。"


def workload(size, tag=0):
    """Orders cycle through recovered, negated, linked, ambiguous, missing, hedged and unresolved cases.

    A fixed-width tag gives every simulated chunk fresh keys of the same length, as a new document would.
    """
    entities, relations = [], []
    lines = max(1, size // 4)
    for index in range(size):
        order, machine, line = f"WO-{tag:05d}-{index}", f"E-{tag:05d}-{index}", f"L-{tag:05d}-{index % lines}"
        parent = f"WO-{tag:05d}-{max(index - 1, 0)}"
        case = index % 8
        target = "E-missing" if case == 4 else machine
        hedge = {1: "不", 5: "可能"}.get(case, "")
        attributes = {
            "order_id": [(order, order)],
            "equipment_id": [(target, assertion(order, "equipment_id", target, hedge=hedge))],
            "line_id": [(line, assertion(order, "line_id", line))],
            "parent_id": [(parent, assertion(order, "parent_id", parent))],
        }
        if case == 7:
            attributes["order_id"].append((f"{order}-B", f"{order}-B"))
        entities.append(entity(f"O{index}", "work_order", order, attributes))
        entities.append(entity(f"M{index}", "equipment", machine, {"equipment_id": [(machine, machine)]}))
        if case == 3:
            entities.append(entity(f"D{index}", "equipment", machine, {"equipment_id": [(machine, machine)]}))
        if case == 2:
            relations.append(
                {"subject_id": f"O{index}", "predicate": "belongs", "object_id": f"M{index}", "evidence": span(order)}
            )
    for index in range(lines):
        line = f"L-{tag:05d}-{index}"
        entities.append(entity(f"L{index}", "line", line, {"line_id": [(line, line)]}))
    return chunk(entities, relations)


def chunk(entities, relations):
    return {
        "document_id": str(UUID(int=1)),
        "chunk_id": str(UUID(int=2)),
        "page": 1,
        "entities": entities,
        "relations": relations,
    }


def fuzz_case(rng):
    """Small value pools force duplicate, self, composite, unresolved and already linked cases."""
    orders = [f"WO-{index}" for index in range(4)]
    pools = {"work_order": orders, "equipment": ["E-1", "E-2", "E 1", "E-1."], "line": ["L-1", "L-2", " L-1"]}
    fields = {"equipment_id": "equipment", "line_id": "line", "parent_id": "work_order"}
    entities = []
    for index in range(rng.randint(0, 14)):
        kind = rng.choice(list(KEYS))
        name = rng.choice(pools[kind])
        key_fields = rng.choice([KEYS[kind]] * 6 + [[], KEYS[kind] + ["extra"]])
        attributes = {}
        for field in key_fields:
            values = rng.sample(pools[kind] if field != "extra" else ["x", "y"], k=rng.choice([0, 1, 1, 1, 1, 2]))
            attributes[field] = [(value, value) for value in values]
        if kind == "work_order":
            for field, target_kind in fields.items():
                values = rng.sample(pools[target_kind], k=rng.choice([0, 1, 1, 1, 2]))
                attributes[field] = [
                    (value, assertion(name, field, value, hedge=rng.choice(["", "", "", "不", "可能"])))
                    for value in values
                ]
        entities.append(entity(f"E{index}", kind, name, attributes, key_fields))
    ids = [item["id"] for item in entities]
    relations = [
        {
            "subject_id": rng.choice(ids),
            "predicate": rng.choice(["belongs", "located", "derived"]),
            "object_id": rng.choice(ids),
            "evidence": span("x"),
        }
        for _ in range(rng.randint(0, 4) if ids else 0)
    ]
    return chunk(entities, relations)


def run(module, definition, payload):
    return [
        edge.model_dump() for edge in module._mapped_mentions(module.ChunkPreview.model_validate(payload), definition)
    ]


def per_call(module, definition, payloads):
    results = [module.ChunkPreview.model_validate(payload) for payload in payloads]
    re.purge()
    start = time.perf_counter()
    edges = [module._mapped_mentions(result, definition) for result in results]
    elapsed = (time.perf_counter() - start) / len(results) * 1e6
    return elapsed, [[edge.model_dump() for edge in row] for row in edges]


def profile(module, definition, payload, calls):
    result = module.ChunkPreview.model_validate(payload)
    profiler = cProfile.Profile()
    profiler.runcall(lambda: [module._mapped_mentions(result, definition) for _ in range(calls)])
    out = StringIO()
    pstats.Stats(profiler, stream=out).sort_stats("tottime").print_stats(8)
    return out.getvalue()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--before", type=Path, required=True)
    parser.add_argument("--after", type=Path, default=ROOT)
    parser.add_argument("--sizes", type=int, nargs="+", default=[10, 40, 160])
    parser.add_argument("--rounds", type=int, default=9)
    parser.add_argument("--fuzz", type=int, default=3000)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if min(*args.sizes, args.rounds) < 1 or args.fuzz < 0:
        parser.error("Sizes and rounds must be positive; fuzz count must be nonnegative")

    definition = load_ontology_definition(MODEL, format="yaml")
    sides = {"before": load_preview(args.before, "preview_before"), "after": load_preview(args.after, "preview_after")}
    rng = random.Random(20261214)
    mismatches = recovered_fuzz = 0
    for _ in range(args.fuzz):
        payload = fuzz_case(rng)
        before, after = (run(module, definition, payload) for module in sides.values())
        mismatches += before != after
        recovered_fuzz += len(before)

    assert mismatches == 0
    report = {
        "fuzz_cases": args.fuzz,
        "fuzz_mismatches": mismatches,
        "fuzz_recovered_edges": recovered_fuzz,
        "sources": {
            k: hashlib.sha256((root / PREVIEW).read_bytes()).hexdigest()
            for k, root in (("before", args.before), ("after", args.after))
        },
        "sizes": {},
    }
    tags = iter(range(1, 100000))
    for size in args.sizes:
        payload = workload(size)
        outputs = {name: run(module, definition, payload) for name, module in sides.items()}
        assert outputs["before"] == outputs["after"]
        calls = max(1, 200 // size)
        samples = {name: [] for name in sides}
        timed_edges = {name: set() for name in sides}
        for index in range(args.rounds):
            payloads = [workload(size, next(tags)) for _ in range(calls)]
            measured = {}
            for name in reversed(sides) if index % 2 else sides:
                micros, edges = per_call(sides[name], definition, payloads)
                samples[name].append(micros)
                measured[name] = edges
                timed_edges[name].update(map(len, edges))
            assert measured["before"] == measured["after"]
        report["sizes"][size] = {
            "entities": len(payload["entities"]),
            "existing_relations": len(payload["relations"]),
            "recovered_edges": {name: len(edges) for name, edges in outputs.items()},
            "timed_edges_per_call": {name: sorted(values) for name, values in timed_edges.items()},
            "equal_output": outputs["before"] == outputs["after"],
            "calls_per_sample": calls,
            "samples_us": samples,
            "us_per_call": {
                name: {"median": statistics.median(values), "min": min(values), "max": max(values)}
                for name, values in samples.items()
            },
        }
        report["sizes"][size]["speedup"] = (
            report["sizes"][size]["us_per_call"]["before"]["median"]
            / report["sizes"][size]["us_per_call"]["after"]["median"]
        )
    largest = workload(max(args.sizes), next(tags))
    report["profile"] = {name: profile(module, definition, largest, 1) for name, module in sides.items()}
    text = json.dumps(report, ensure_ascii=False, indent=2)
    if args.out:
        args.out.write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
