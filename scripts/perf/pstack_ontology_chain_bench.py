"""Snapshot A/B for ontology definition editing and immutable generation Skills."""

import argparse
import asyncio
import cProfile
import hashlib
import json
import math
import os
import re
import secrets
import statistics
import subprocess
import sys
import time
import tracemalloc
from contextlib import contextmanager
from dataclasses import asdict
from pathlib import Path
from uuid import UUID

ROOT = Path(__file__).resolve().parents[2]
TENANT = UUID(int=9100)
ACTOR = "ontology-chain-owner"
BASE = "/api/v1/kg/ontologies"


def definition_payload(objects=300, rules=3000, *, ontology="chain_large"):
    names = [f"object_{index}" for index in range(objects)]
    return {
        "schema_version": 1, "ontology": ontology,
        "object_types": {name: {"key": ["id"], "properties": {
            "id": "string", "status": {"type": "string", "enum": ["OPEN", "CLOSED"]}, "load": "number",
        }} for name in names},
        "bindings": [{"object_type": name, "role": "primary", "asset_id": f"asset_{index}",
                      "identity_columns": ["id"], "columns": {"id": "id", "status": "status", "load": "load"}}
                     for index, name in enumerate(names)],
        "metrics": {f"metric_{index}": {"object_type": name, "property": "id", "aggregate": "count",
                                        "allowed_filters": ["id"]} for index, name in enumerate(names)},
        "functions": {f"function_{index}": {"metric": f"metric_{index}"} for index in range(objects)},
        "rules": {f"rule_{index}": {"object_type": names[index % objects], "conditions": [
            {"property": "status", "operator": "eq", "value": "OPEN"},
            {"property": "load", "operator": "ge", "operand": "function",
             "function": f"function_{index % objects}", "function_filters": {"id": "id"}},
        ]} for index in range(rules)},
    }


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False, default=str).encode()).hexdigest()


def prepare_fixture(engine):
    from sqlalchemy import update
    from sqlalchemy.orm import Session

    import app.models.registry  # noqa: F401
    from app.infrastructure.database.connection import Base
    from app.models.identity.workspaces import Tenant, TenantMember
    from app.models.knowledge_graph.enterprise_ontology import EnterpriseOntology

    Base.metadata.create_all(engine, tables=[model.__table__ for model in (Tenant, TenantMember, EnterpriseOntology)])
    with Session(engine, autoflush=False) as db:
        if db.get(Tenant, TENANT) is None:
            db.add(Tenant(id=TENANT, name="ontology-chain-fixture"))
            db.add(TenantMember(tenant_id=TENANT, user_id=ACTOR, role="owner", is_active=True))
            db.flush()
            for index, name in enumerate(("chain_small", "chain_large")):
                db.add(EnterpriseOntology(id=UUID(int=9200 + index), tenant_id=TENANT, code=name,
                                         draft=definition_payload(1, 1, ontology=name),
                                         draft_revision=1, created_by=ACTOR))
            db.commit()
        for index, name in enumerate(("chain_small", "chain_large")):
            db.execute(update(EnterpriseOntology).where(EnterpriseOntology.id == UUID(int=9200 + index)).values(
                draft=definition_payload(1, 1, ontology=name), draft_revision=1))
        db.commit()


@contextmanager
def api_client(engine):
    import httpx
    from fastapi import FastAPI
    from sqlalchemy.orm import Session

    from app.api.v1.knowledge_graph.enterprise_ontology import router
    from app.infrastructure.database.connection import get_db
    from app.infrastructure.security.jwt_tokens import create_access_token

    app = FastAPI()
    app.include_router(router, prefix=BASE)

    def request_session():
        with Session(engine, autoflush=False, expire_on_commit=False) as db:
            yield db

    app.dependency_overrides[get_db] = request_session
    token, _ = create_access_token(ACTOR, tenant_id=str(TENANT))
    headers = {"Authorization": f"Bearer {token}", "X-Tenant-ID": str(TENANT)}
    with asyncio.Runner() as runner:
        client = httpx.AsyncClient(transport=httpx.ASGITransport(app), base_url="http://asgi.local", trust_env=False)
        try:
            yield client, runner, headers
        finally:
            runner.run(client.aclose())


@contextmanager
def case(name, engine):
    from sqlalchemy.orm import Session

    from app.models.knowledge_graph.enterprise_ontology import EnterpriseOntology
    from app.rag.kg.enterprise_ontology.definition import OntologyDefinition
    from app.rag.kg.enterprise_ontology.skills import build_generation_skill_package, render_skill_zip

    if name.startswith("definition_"):
        payload = definition_payload(3, 30, ontology="chain_small") if name.endswith("small") else definition_payload()
        expected = OntologyDefinition.model_validate(payload).model_dump(mode="json", by_alias=True)

        def run():
            return OntologyDefinition.model_validate(payload)

        def check(result):
            actual = result.model_dump(mode="json", by_alias=True)
            assert actual == expected
            return digest(actual)

        yield run, check
        return
    if name == "generation_package":
        expected = digest(asdict(build_generation_skill_package()))

        def check(result):
            assert digest(asdict(result)) == expected
            return expected

        yield build_generation_skill_package, check
        return
    with api_client(engine) as (client, runner, headers):
        if name.startswith("draft_"):
            small = name.endswith("small")
            workspace_id = UUID(int=9200 if small else 9201)
            payload = definition_payload(3, 30, ontology="chain_small") if small else definition_payload()
            expected = OntologyDefinition.model_validate(payload).model_dump(mode="json", by_alias=True)
            with Session(engine) as db:
                revision = db.get(EnterpriseOntology, workspace_id).draft_revision

            def run():
                return runner.run(client.put(f"{BASE}/{workspace_id}/draft", headers=headers,
                                            json={"expected_revision": revision, "definition": payload}))

            def check(response):
                nonlocal revision
                assert response.status_code == 200, response.text
                body = response.json()
                assert body["id"] == str(workspace_id) and body["draft_revision"] == revision + 1
                assert body["draft"] == expected
                with Session(engine) as db:
                    saved = db.get(EnterpriseOntology, workspace_id)
                    assert saved.tenant_id == TENANT and saved.created_by == ACTOR
                    assert saved.draft_revision == revision + 1 and saved.draft == expected
                    assert saved.code == payload["ontology"]
                revision += 1
                return digest({"id": body["id"], "code": body["code"], "draft": body["draft"]})

        else:
            path = BASE + "/skills/generation" + ("/download" if name.endswith("download") else "")

            def run():
                return runner.run(client.get(path, headers=headers))

            package = build_generation_skill_package()
            download = name.endswith("download")
            expected = render_skill_zip(package) if download else json.loads(json.dumps(asdict(package)))

            def check(response):
                assert response.status_code == 200
                if download:
                    assert response.content == expected and response.headers["content-type"] == "application/zip"
                else:
                    assert response.json() == expected
                return hashlib.sha256(response.content).hexdigest()

        yield run, check


def membership_control(engine):
    from sqlalchemy import update

    from app.models.identity.workspaces import TenantMember

    with api_client(engine) as (client, runner, headers):
        assert runner.run(client.get(BASE + "/skills/generation", headers=headers)).status_code == 200
        with engine.begin() as db:
            db.execute(update(TenantMember).where(TenantMember.tenant_id == TENANT).values(is_active=False))
        try:
            denied = runner.run(client.get(BASE + "/skills/generation", headers=headers))
            assert denied.status_code == 403
            missing = runner.run(client.get(BASE + "/skills/generation", headers={"X-Tenant-ID": str(TENANT)}))
            assert missing.status_code == 401
        finally:
            with engine.begin() as db:
                db.execute(update(TenantMember).where(TenantMember.tenant_id == TENANT).values(is_active=True))
    return {"inactive_member": 403, "missing_token": 401}


def worker(args):
    sys.path.insert(0, str(ROOT))
    sys.path.insert(0, str(args.source_root))
    from sqlalchemy import create_engine
    from sqlalchemy.engine import make_url

    database = make_url(os.environ["DATABASE_URL"]).database
    if database is None or re.fullmatch(r"ragvia_wave5_[0-9a-f]{32}", database) is None:
        raise ValueError("Worker requires this harness's disposable ragvia_wave5_<uuid> database")
    from app.infrastructure.config import settings
    from app.rag.kg.enterprise_ontology import definition, skills
    from scripts.perf.pstack_wave5_bench import operation_counts
    from scripts.perf.pstack_wave6_bench import dbapi_counts

    assert settings.AUTH_MODE == "jwt" and not settings.LOCAL_DEV_TENANT_BOOTSTRAP_ENABLED
    engine = create_engine(os.environ["DATABASE_URL"], pool_pre_ping=settings.DB_POOL_PRE_PING,
                           pool_size=settings.DB_POOL_SIZE, max_overflow=settings.DB_MAX_OVERFLOW)
    report = {"source_root": str(args.source_root), "source_files": {}, "cases": {}, "failures": 0}
    for path, module in (("app/rag/kg/enterprise_ontology/definition.py", definition),
                         ("app/rag/kg/enterprise_ontology/skills.py", skills)):
        actual = Path(module.__file__).resolve()
        assert actual == (args.source_root / path).resolve()
        report["source_files"][path] = hashlib.sha256(actual.read_bytes()).hexdigest()
    try:
        prepare_fixture(engine)
        report["authorization_control"] = membership_control(engine)
        with operation_counts(engine) as counters:
            for name in args.cases:
                with case(name, engine) as (run, check):
                    samples = []
                    hashes = set()
                    for index in range(args.iterations + 1):
                        counters.clear()
                        counters.active = True
                        cpu, started = time.process_time(), time.perf_counter()
                        result = run()
                        elapsed, cpu_ms = (time.perf_counter() - started) * 1000, (time.process_time() - cpu) * 1000
                        counters.active = False
                        signature = check(result)
                        hashes.add(signature)
                        if index:
                            samples.append({"ms": elapsed, "cpu_ms": cpu_ms, "operations": counters.snapshot()})
                    assert len(hashes) == 1
                    profile = cProfile.Profile()
                    result = profile.runcall(run)
                    assert check(result) in hashes
                    profile.dump_stats(str(args.output.with_name(args.output.stem + f"-{name}.prof")))
                    tracemalloc.start()
                    result = run()
                    _, peak = tracemalloc.get_traced_memory()
                    tracemalloc.stop()
                    assert check(result) in hashes
                    report["cases"][name] = {"samples": samples, "output_sha256": signature,
                                             "peak_python_bytes": peak, "successes": len(samples), "errors": 0}
                with case(name, engine) as (run, check):
                    with dbapi_counts() as driver:
                        result = run()
                    assert check(result) == signature
                    report["cases"][name]["driver_proof"] = driver
        assert engine.pool.checkedout() == 0
        report["pool_checked_out_at_end"] = 0
    finally:
        engine.dispose()
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")


def summarize(values):
    values = sorted(values)
    return {"n": len(values), "p50_ms": statistics.median(values),
            "p95_ms": values[math.ceil(len(values) * 0.95) - 1], "min_ms": min(values), "max_ms": max(values)}


def controller(args):
    sys.path.insert(0, str(ROOT))
    from scripts.perf.pstack_wave5_bench import isolated_database

    args.output.parent.mkdir(parents=True, exist_ok=True)
    report = {"pairs": args.pairs, "iterations": args.iterations, "runs": [], "summary": {}}
    cleanup = {}
    try:
        with isolated_database(args.container, args.port) as (engine, cleanup):
            env = dict(os.environ, DATABASE_URL=engine.url.render_as_string(hide_password=False))
            for pair in range(args.pairs):
                order = (("before", args.baseline_root), ("after", ROOT))
                if pair % 2:
                    order = tuple(reversed(order))
                for side, source in order:
                    path = args.output.with_name(f"pair-{pair}-{side}.json")
                    command = [sys.executable, str(Path(__file__).resolve()), "--worker", "--source-root", str(source),
                               "--output", str(path), "--iterations", str(args.iterations), "--cases", *args.cases]
                    completed = subprocess.run(command, env=env, capture_output=True, text=True)
                    assert completed.returncode == 0, completed.stderr[-4000:]
                    run = json.loads(path.read_text())
                    report["runs"].append({"pair": pair, "side": side, **run})
                    print(json.dumps({"pair": pair, "side": side, "complete": True}), flush=True)
            for name in report["runs"][0]["cases"]:
                assert len({run["cases"][name]["output_sha256"] for run in report["runs"]}) == 1, name
                report["summary"][name] = {side: summarize([sample["ms"] for run in report["runs"]
                                                           if run["side"] == side
                                                           for sample in run["cases"][name]["samples"]])
                                           for side in ("before", "after")}
        report["failures"] = 0
    finally:
        report["cleanup"] = cleanup
        args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report["summary"], indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline-root", type=Path)
    parser.add_argument("--source-root", type=Path, default=ROOT)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--worker", action="store_true")
    parser.add_argument("--pairs", type=int, default=5)
    parser.add_argument("--iterations", type=int, default=3)
    parser.add_argument("--cases", nargs="+", default=["definition_small", "definition_large", "generation_package",
                                                      "generation_view", "generation_download", "draft_small", "draft_large"])
    parser.add_argument("--container", default="ragvia-local-preview-postgres-recovery")
    parser.add_argument("--port", type=int, default=55590)
    args = parser.parse_args()
    os.environ.update(MIMIRQ_OPENAPI_EXPORT="1", SECRET_KEY=secrets.token_urlsafe(48), AUTH_MODE="jwt",
                      LOCAL_DEV_TENANT_BOOTSTRAP_ENABLED="false", JWT_TENANT_CLAIM="tenant_id",
                      JWT_ENFORCE_TENANT_HEADER_MATCH="true")
    if args.worker:
        worker(args)
    else:
        assert args.baseline_root is not None
        controller(args)


if __name__ == "__main__":
    main()
