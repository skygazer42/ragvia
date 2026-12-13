"""Compare a saved consumption.py with current exact-metric planning on the same definitions.

Run from the repository root with python -m scripts.perf.pstack_ontology_planner
--baseline <path-to-trusted-consumption.py>. No provider, database or saved answers.
"""

import argparse
import asyncio
import hashlib
import importlib.util
import json
import statistics
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

from app.rag.kg.enterprise_ontology import consumption
from app.rag.kg.enterprise_ontology.definition import OntologyDefinition
from scripts.perf.pstack_ontology_chain_bench import definition_payload


class UnexpectedModel:
    async def chat_with_schema(self, *args, **kwargs):
        raise AssertionError("An unambiguous question unexpectedly called the provider")


def load_baseline(path: Path):
    spec = importlib.util.spec_from_file_location("baseline_ontology_planner", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def fixture(objects, rules):
    payload = definition_payload(objects, rules)
    for i in range(objects):
        payload["object_types"][f"object_{i}"].update(label=f"机组{i}", key_prefix=f"EQ{i}-")
        payload["metrics"][f"metric_{i}"].update(label=f"工单量{i}", unit="张")
    return OntologyDefinition.model_validate(payload)


async def run_case(module, model, serialized, count, offset):
    client = UnexpectedModel()
    samples = []
    plans = []
    for i in range(offset, offset + count):
        index = (i * 37 + 13) % len(model.object_types)
        key = f"EQ{index}-{i + 1000}"
        req = module.OntologyQuestion(
            question=f"机组{index} {key} 的工单量{index}是多少张？", observed_at=datetime(2026, 11, 1, tzinfo=UTC)
        )
        start = time.perf_counter_ns()
        definition = OntologyDefinition.model_validate_json(serialized) if serialized else model
        plan = await module.plan_question(definition, req, client)
        samples.append((time.perf_counter_ns() - start) / 1e6)
        assert (plan.object_type, plan.business_key, plan.metric_id) == (f"object_{index}", key, f"metric_{index}")
        plans.append(plan.model_dump(mode="json"))
    return samples, plans


async def main(args):
    versions = {"before": load_baseline(args.baseline), "after": consumption}
    for objects, rules in [(8, 16), (args.objects, args.rules)]:
        model = fixture(objects, rules)
        for phase, payload in [("plan", None), ("validate_plan", model.model_dump_json(by_alias=True))]:
            for module in versions.values():
                await run_case(module, model, payload, 1, 0)
            results = {name: [] for name in versions}
            fingerprints = []
            for iteration in range(args.rounds):
                prior = None
                for name in list(versions)[:: -1 if iteration % 2 else 1]:
                    samples, plans = await run_case(
                        versions[name], model, payload, args.samples, iteration * args.samples + 1
                    )
                    if prior is not None:
                        assert plans == prior
                    prior = plans
                    results[name].append(samples)
                fingerprints.append(hashlib.sha256(json.dumps(prior, sort_keys=True).encode()).hexdigest())
            values = {key: [statistics.median(row) for row in groups] for key, groups in results.items()}
            medians = {key: statistics.median(v) for key, v in values.items()}
            print(
                json.dumps(
                    {
                        "objects": objects,
                        "rules": rules,
                        "phase": phase,
                        "samples_per_round": args.samples,
                        "rounds": args.rounds,
                        "medians_ms": medians,
                        "ratio": medians["before"] / medians["after"],
                        "round_medians_ms": values,
                        "plans": fingerprints,
                    }
                ),
                flush=True,
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--objects", type=int, default=300)
    parser.add_argument("--rules", type=int, default=3000)
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--samples", type=int, default=5)
    asyncio.run(main(parser.parse_args()))
