"""Verify ontology reads under concurrency on an isolated copy of the NPD MySQL dump."""

import argparse
import hashlib
import json
import os
import secrets
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, nullcontext
from decimal import Decimal
from math import ceil
from pathlib import Path
from socket import socket
from statistics import median
from threading import Barrier, Thread
from unittest.mock import patch
from uuid import uuid4

import httpx
import uvicorn
from fastapi import FastAPI

from scripts.perf.pstack_wave5_bench import isolated_database
from scripts.smoke_enterprise_ontology_mysql import ACCOUNT, BASE, mysql_fixture, sync_catalog

DUMP_SHA256 = "1b237bb77ec2929afa3861b91045495a7b3d08495d328b3d4c605fb3aa639b1d"
MONTHLY = "field_production_monthly"
SCALED = "npd_monthly_scaled"
FIELD = "prfNpdidInformationCarrier"
OIL = "prfPrdOilNetMillSm3"


def emit(**values):
    print(json.dumps(values, ensure_ascii=False, default=str), flush=True)


def load_npd(cursor, dump: Path, copies: int):
    raw = dump.read_bytes()
    if hashlib.sha256(raw).hexdigest() != DUMP_SHA256:
        raise ValueError("Expected the original NPD benchmark MySQL dump (v1.10.1)")
    # MySQL 8 removed the 5.7 POSTGRESQL mode. The dump uses double-quoted identifiers.
    sql = raw.decode("utf8").replace("NO_AUTO_VALUE_ON_ZERO,POSTGRESQL", "NO_AUTO_VALUE_ON_ZERO,ANSI_QUOTES")
    pending = []
    for line in sql.splitlines():
        if not line or line.startswith("--"):
            continue
        pending.append(line)
        if line.endswith(";"):
            cursor.execute("\n".join(pending))
            pending.clear()
    if pending:
        raise ValueError("Incomplete statement in NPD dump")
    cursor.execute("SHOW TABLES")
    tables = [row[0] for row in cursor.fetchall()]
    counts = {}
    for table in tables:
        cursor.execute(f"SELECT COUNT(*) FROM `{table}`")
        counts[table] = cursor.fetchone()[0]
    assert len(tables) == 70 and counts[MONTHLY] == 13973, counts
    emit(
        tables=len(tables),
        source_rows=sum(counts.values()),
        monthly=counts[MONTHLY],
        largest=max(counts, key=counts.get),
    )
    if copies:
        cursor.execute(f"CREATE TABLE {SCALED} LIKE {MONTHLY}")
        cursor.execute(
            f"ALTER TABLE {SCALED} DROP PRIMARY KEY, ADD COLUMN batch_id INT NOT NULL, "
            f"ADD PRIMARY KEY ({FIELD},batch_id,prfYear,prfMonth)"
        )
        for batch in range(copies):
            cursor.execute(f"INSERT INTO {SCALED} SELECT m.*, %s FROM {MONTHLY} m", (batch,))
        cursor.execute(f"SELECT COUNT(*) FROM {SCALED}")
        counts[SCALED] = cursor.fetchone()[0]
        assert counts[SCALED] == counts[MONTHLY] * copies
        emit(scaled_rows=counts[SCALED], copies=copies)
    return counts


def ontology(table: str, asset: str) -> dict:
    fields = {"field_id": FIELD, "year": "prfYear", "month": "prfMonth", "oil": OIL}
    keys = ["field_id", "year", "month"]
    if table == SCALED:
        fields["batch"] = "batch_id"
        keys.insert(1, "batch")
    return {
        "schema_version": 1,
        "ontology": "npd_" + table,
        "object_types": {
            "production": {
                "label": "月度产量",
                "key": keys,
                "properties": {k: "number" if k == "oil" else "integer" for k in fields},
            }
        },
        "bindings": [
            {
                "object_type": "production",
                "role": "primary",
                "asset_id": asset,
                "identity_columns": [fields[k] for k in keys],
                "columns": fields,
            }
        ],
        "metrics": {
            "oil": {
                "label": "原油产量",
                "object_type": "production",
                "property": "oil",
                "aggregate": "sum",
                "allowed_filters": ["field_id"],
                "dimensions": ["month"],
            }
        },
    }


@contextmanager
def local_api(config, names):
    import app.models.registry  # noqa: F401
    from app.api.v1.knowledge_graph.enterprise_ontology import router
    from app.infrastructure.database.connection import Base, engine
    from app.infrastructure.exceptions import register_exception_handlers
    from app.infrastructure.security.jwt_tokens import create_access_token

    Base.metadata.create_all(engine)
    tenant = uuid4()
    assets, columns = sync_catalog(engine, {**config, "include_tables": names}, tenant)
    assert set(assets) == set(names), assets
    emit(catalog=list(assets), columns=columns, pg_pool=engine.pool.status())
    token, _ = create_access_token(ACCOUNT, tenant_id=str(tenant), expires_minutes=120)
    app = FastAPI()
    app.include_router(router, prefix=BASE)
    register_exception_handlers(app)
    with socket() as sock:
        sock.bind(("127.0.0.1", 0))
        url = f"http://127.0.0.1:{sock.getsockname()[1]}"
        server = uvicorn.Server(uvicorn.Config(app, log_level="warning", access_log=False, lifespan="off"))
        worker = Thread(target=server.run, kwargs={"sockets": [sock]}, daemon=True)
        worker.start()
        try:
            deadline = time.monotonic() + 30
            while not server.started:
                if not worker.is_alive() or time.monotonic() > deadline:
                    raise RuntimeError("Local API did not start")
                time.sleep(0.05)
            headers = {"X-Tenant-ID": str(tenant), "Authorization": "Bearer " + token}
            with httpx.Client(base_url=url, headers=headers, timeout=60, trust_env=False) as client:
                yield client, assets
        finally:
            server.should_exit = True
            worker.join(timeout=70)
            engine.dispose()


def publish(client, table, asset):
    model = ontology(table, asset)
    start = time.perf_counter()
    draft = client.post(BASE, json=model)
    assert draft.status_code == 201, (draft.status_code, draft.text[:320])
    path = BASE + "/" + draft.json()["id"] + "/versions"
    version = client.post(path, json={"expected_revision": 1})
    assert version.status_code == 201, (version.status_code, version.text[:320])
    emit(published=table, ms=round(1000 * (time.perf_counter() - start), 1))
    return path + "/" + version.json()["id"]


def samples(cursor, table):
    cursor.execute(
        f"SELECT {FIELD}, SUM({OIL}), COUNT(*) FROM {table} GROUP BY {FIELD} ORDER BY COUNT(*) DESC, {FIELD} LIMIT 16"
    )
    totals = cursor.fetchall()
    cases = {"lookup": [], "sum": []}
    for field, total, _ in totals:
        cursor.execute(
            f"SELECT prfYear, prfMonth, {OIL} FROM {MONTHLY} WHERE {FIELD}=%s ORDER BY prfYear, prfMonth LIMIT 1",
            (field,),
        )
        year, month, oil = cursor.fetchone()
        key = {"field_id": field, "year": year, "month": month}
        if table == SCALED:
            key["batch"] = 0
        cases["lookup"].append(("/objects/production/lookup", {"key": key}, oil))
        cases["sum"].append(("/metrics/oil", {"filters": {"field_id": field}}, total))
    assert len(totals) == 16
    return cases


def profile_sql(cursor, table, asset, case):
    from app.rag.kg.enterprise_ontology.definition import OntologyDefinition
    from app.rag.kg.enterprise_ontology.metrics import MetricQuery, _guard_metric_sql, compile_snapshot_metric
    from app.rag.kg.enterprise_ontology.snapshots import identity_check_sql

    definition = OntologyDefinition.model_validate(ontology(table, asset))
    query = MetricQuery.model_validate(case[1])
    sql, values = compile_snapshot_metric(definition, "oil", table, query, account_id=ACCOUNT, dialect="mysql")
    guarded = _guard_metric_sql(sql, values, definition.bindings[0], table, ACCOUNT, definition, query, dialect="mysql")
    result = {}
    identity = identity_check_sql(binding=definition.bindings[0], table=table, account_id=ACCOUNT, dialect="mysql")
    for name, (statement, args) in (("sum", (sql, values)), ("identity", identity), ("guarded", guarded)):
        cursor.execute("EXPLAIN ANALYZE " + statement, args)
        plan = cursor.fetchone()[0]
        start = time.perf_counter()
        cursor.execute(statement, args)
        row = cursor.fetchone()
        if name == "identity":
            assert row is None
        else:
            assert Decimal(str(row[0])) == case[2]
        result[name] = {"ms": round((time.perf_counter() - start) * 1000, 2), "plan": plan}
    emit(profile=table, ms={label: item["ms"] for label, item in result.items()})
    return result


def fetch(client, prefix, case):
    endpoint, body, expected = case
    response = client.post(prefix + endpoint, json=body)
    if response.status_code != 200:
        return str(response.status_code)
    result = response.json()
    if "key" in body:
        if result["key"] != body["key"]:
            return "wrong_key"
        value = result["attributes"]["oil"]
    else:
        if not result["complete"]:
            return "partial"
        value = result["value"]
    return "ok" if value is not None and Decimal(str(value)) == expected else "wrong_value"


def measure(client, prefix, cases, concurrency, requests, offset):
    start_line = Barrier(concurrency + 1, timeout=30)

    def worker(index):
        results = []
        start_line.wait()
        for i in range(index, requests, concurrency):
            case = cases[(i + offset) % len(cases)]
            start = time.perf_counter()
            try:
                outcome = fetch(client, prefix, case)
            except httpx.HTTPError as error:
                outcome = type(error).__name__
            results.append((outcome, 1000 * (time.perf_counter() - start)))
        return results

    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        futures = [pool.submit(worker, i) for i in range(concurrency)]
        start = time.perf_counter()
        start_line.wait()
        results = [pair for future in futures for pair in future.result()]
        elapsed = time.perf_counter() - start
    outcomes = Counter(key for key, _ in results)
    times = sorted(ms for key, ms in results if key == "ok")
    return {
        "clients": concurrency,
        "requests": len(results),
        "outcomes": dict(outcomes),
        "rps": round(len(times) / elapsed, 2),
        "p50_ms": round(median(times), 2) if times else None,
        "p95_ms": round(times[ceil(len(times) * 0.95) - 1], 2) if times else None,
        "elapsed_s": round(elapsed, 3),
    }


def force_scan():
    # Keep the original full identity check; never disable a check to simulate a speedup.
    return patch("app.rag.kg.enterprise_ontology.metrics._indexed_mysql_query", new=lambda *_: None)


def check_grouped(cursor, client, table, prefix, sample):
    params = {**sample[1], "group_by": ["month"]}
    cursor.execute(
        f"SELECT prfMonth, SUM({OIL}) FROM {table} WHERE {FIELD}=%s GROUP BY prfMonth",
        (params["filters"]["field_id"],),
    )
    expected = dict(cursor.fetchall())
    url = prefix + "/metrics/oil"
    with force_scan():
        before = client.post(url, json=params).raise_for_status().json()["groups"]
    after = client.post(url, json=params).raise_for_status().json()["groups"]
    assert before == after
    assert {r["dimensions"]["month"]: Decimal(str(r["value"])) for r in after} == expected
    emit(grouped=table, verified=len(after))


def check_drift(cursor, client, prefix, case):
    endpoint, body, _ = case
    cursor.execute(f"ALTER TABLE {MONTHLY} DROP PRIMARY KEY")
    assert fetch(client, prefix, case) == "ok"
    cursor.execute(
        f"INSERT INTO {MONTHLY} SELECT * FROM {MONTHLY} WHERE {FIELD}=%s LIMIT 1", (body["filters"]["field_id"],)
    )
    for params in [body, {**body, "group_by": ["month"]}]:
        response = client.post(prefix + endpoint, json=params)
        assert response.status_code == 409, response.status_code
    emit(removed_primary_key="duplicates rejected: 409 for scalar and grouped queries")


def benchmark(args, cursor, config, counts):
    names = [MONTHLY, SCALED] if args.copies else [MONTHLY]
    os.environ.update(
        SECRET_KEY=secrets.token_hex(32),
        AUTH_MODE="jwt",
        JWT_TENANT_CLAIM="tenant_id",
        JWT_ENFORCE_TENANT_HEADER_MATCH="true",
        LOCAL_DEV_TENANT_BOOTSTRAP_ENABLED="false",
    )
    records = []
    plans = {}
    with isolated_database(args.postgres_container, args.postgres_port) as (metadata, cleanup):
        os.environ["DATABASE_URL"] = metadata.url.render_as_string(hide_password=False)
        with local_api(config, names) as (client, assets):
            jobs = []
            for table in names:
                prefix = publish(client, table, assets[table])
                probes = samples(cursor, table)
                if args.profile:
                    plans[table] = profile_sql(cursor, table, assets[table], probes["sum"][0])
                check_grouped(cursor, client, table, prefix, probes["sum"][0])
                if table == MONTHLY:
                    drift = (prefix, probes["sum"][0])
                for kind, cases in probes.items():
                    status = fetch(client, prefix, cases[0])
                    assert status == "ok", (table, kind, status)
                    jobs.append((table, prefix, kind, cases))
            for iteration in range(args.rounds):
                levels = args.clients if iteration % 2 == 0 else reversed(args.clients)
                for concurrency in levels:
                    for table, prefix, kind, cases in jobs:
                        sides = ["scan", "current"] if args.compare and kind == "sum" else ["current"]
                        if iteration % 2:
                            sides.reverse()
                        for side in sides:
                            with force_scan() if side == "scan" else nullcontext():
                                result = measure(
                                    client, prefix, cases, concurrency, max(args.requests, concurrency), iteration
                                )
                            result.update(
                                table=table, rows=counts[table], kind=kind, side=side, iteration=iteration + 1
                            )
                            emit(**result)
                            records.append(result)
            check_drift(cursor, client, *drift)
    assert cleanup["dropped"]
    if args.output:
        args.output.write_text(
            json.dumps({"sha256": DUMP_SHA256, "tables": counts, "profile": plans, "runs": records}, indent=2),
            encoding="utf8",
        )
    if any(row["outcomes"].get("ok", 0) != row["requests"] for row in records):
        raise SystemExit("NPD request failed or disagreed with the MySQL reference")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dump", type=Path, required=True)
    parser.add_argument("--copies", type=int, default=72)
    parser.add_argument("--postgres-container", default="ragvia-local-preview-postgres-recovery")
    parser.add_argument("--postgres-port", type=int, default=55590)
    parser.add_argument("--load-only", action="store_true")
    parser.add_argument("--profile", action="store_true")
    parser.add_argument("--compare", action="store_true", help="Alternate original identity scans with current queries")
    parser.add_argument("--clients", type=int, nargs="+", default=[1, 4, 8, 16])
    parser.add_argument("--requests", type=int, default=32)
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if min(args.clients) < 1 or max(args.clients) > 64 or args.rounds < 1 or args.requests < 1:
        parser.error("Choose 1 to 64 simultaneous clients and positive rounds and requests")
    if not 0 <= args.copies <= 256:
        parser.error("copies must be in [0, 256]")
    with mysql_fixture() as (cursor, config):
        counts = load_npd(cursor, args.dump, args.copies)
        if not args.load_only:
            benchmark(args, cursor, config, counts)


if __name__ == "__main__":
    main()
