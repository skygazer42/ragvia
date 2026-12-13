"""A/B the published /ask route with real MySQL reads and temporary PostgreSQL metadata."""

import argparse
import json
import os
import secrets
import statistics
import time
from contextlib import aclosing, contextmanager, nullcontext
from pathlib import Path
from unittest.mock import patch

from scripts.perf.pstack_npd_mysql import local_api
from scripts.perf.pstack_wave5_bench import isolated_database
from scripts.smoke_enterprise_ontology_mysql import (
    ACCOUNT,
    BASE,
    OBSERVED,
    maintenance_model,
    mysql_fixture,
    seed_tables,
)


def model_for(assets, count):
    model = maintenance_model(assets)
    model["object_types"]["equipment"]["key_prefix"] = "E-"
    for i in range(count):
        model["rules"][f"other_rule_{i}"] = {
            "label": f"检查工单状态{i}",
            "object_type": "work_order",
            "conditions": [{"property": "status", "operator": "eq", "value": "OPEN"}],
        }
    return model


def ask(client, path, device, expected):
    question = f"设备 {device} 的未完成工单金额是多少元？"
    start = time.perf_counter_ns()
    response = client.post(path, json={"question": question, "observed_at": OBSERVED})
    elapsed = (time.perf_counter_ns() - start) / 1e6
    response.raise_for_status()
    answer = response.json()
    assert not answer["unavailable"] and answer["metric"]["complete"], answer["answer"]
    assert answer["plan"]["metric_id"] == "open_amount"
    assert answer["plan"]["business_key"] == device
    assert answer["metric"]["value"] == expected, answer["metric"]["value"]
    return elapsed, (answer["plan"], answer["answer"], answer["ontology_version_id"])


@contextmanager
def original_path(baseline):
    """Reproduce the previous workspace + release fetch and eager client lifetime."""
    from app.api.v1.knowledge_graph import enterprise_ontology as routes
    from app.rag.kg.enterprise_ontology import consumption

    def read_release(db, tenant_id, ontology_id, version_id):
        workspace = routes._require_workspace(db, tenant_id, ontology_id)
        return routes._require_version(db, workspace, version_id)

    async def original_answer(db, *, llm_client, **kwargs):
        async with aclosing(await llm_client()) as client:
            return await consumption.answer_ontology_question(db, llm_client=client, **kwargs)

    with (
        patch.object(routes, "require_published_release", read_release),
        patch.object(routes, "answer_ontology_question", original_answer),
        patch.object(consumption, "plan_question", baseline.plan_question),
    ):
        yield


def measure(client, assets, cursor, args):
    from app.rag.kg.enterprise_ontology import consumption
    from scripts.perf.pstack_ontology_planner import load_baseline

    baseline = load_baseline(args.baseline)
    # Loading the snapshot under a second module name gives its Pydantic
    # class a different identity. Only share it when the contracts match.
    assert baseline.QuestionPlan.model_json_schema() == consumption.QuestionPlan.model_json_schema()
    baseline.QuestionPlan = consumption.QuestionPlan
    versions = {"before": lambda: original_path(baseline), "after": nullcontext}
    model = model_for(assets, args.rules)
    draft = client.post(BASE, json=model).raise_for_status().json()
    versions_path = f"{BASE}/{draft['id']}/versions"
    version = client.post(versions_path, json={"expected_revision": draft["draft_revision"]}).raise_for_status().json()
    path = f"{versions_path}/{version['id']}/ask"
    subjects = [("E-102", 30), ("E-103", 7)]
    for implementation in versions.values():
        with implementation():
            ask(client, path, *subjects[0])
    runs = []
    for i in range(args.rounds):
        results = {}
        for name in list(versions)[:: -1 if i % 2 else 1]:
            with versions[name]():
                results[name] = [ask(client, path, *subjects[(j + i) % 2]) for j in range(args.samples)]
        assert [v for _, v in results["before"]] == [v for _, v in results["after"]]
        runs.append({key: [ms for ms, _ in rows] for key, rows in results.items()})
        print(json.dumps({"round": i + 1, "ms": {k: statistics.median(v) for k, v in runs[-1].items()}}), flush=True)
    cursor.execute("UPDATE work_orders SET amount=12 WHERE id='WO-01' AND visible_to=%s", (ACCOUNT,))
    assert cursor.rowcount == 1
    for implementation in versions.values():
        with implementation():
            ask(client, path, "E-102", 32)
            ask(client, path, "E-103", 7)
    medians = {name: statistics.median(statistics.median(row[name]) for row in runs) for name in versions}
    return {
        "rules": len(model["rules"]),
        "runs_ms": runs,
        "round_median_ms": medians,
        "speedup": medians["before"] / medians["after"],
        "verified": args.rounds * args.samples * 2,
        "updated_amount": 32,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", required=True, type=Path, help="Trusted, pre-change consumption.py")
    parser.add_argument("--rules", type=int, default=3000)
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--samples", type=int, default=5)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--postgres-container", default="ragvia-local-preview-postgres-recovery")
    parser.add_argument("--postgres-port", type=int, default=55590)
    args = parser.parse_args()
    if args.rules < 0 or min(args.rounds, args.samples) < 1:
        parser.error("Use nonnegative rules and positive rounds and samples")
    os.environ.update(
        SECRET_KEY=secrets.token_hex(32),
        AUTH_MODE="jwt",
        JWT_TENANT_CLAIM="tenant_id",
        LOCAL_DEV_TENANT_BOOTSTRAP_ENABLED="false",
        JWT_ENFORCE_TENANT_HEADER_MATCH="true",
    )
    with mysql_fixture() as (cursor, config):
        seed_tables(cursor)
        with isolated_database(args.postgres_container, args.postgres_port) as (metadata, cleanup):
            os.environ["DATABASE_URL"] = metadata.url.render_as_string(hide_password=False)
            with local_api(config, ["equipment", "work_orders"]) as (client, assets):
                result = measure(client, assets, cursor, args)
    assert cleanup["dropped"]
    result["database_dropped"] = True
    if args.output:
        args.output.write_text(json.dumps(result, indent=2), encoding="utf8")
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
