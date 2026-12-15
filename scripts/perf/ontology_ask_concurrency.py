"""Measure responsiveness of a single ASGI event loop during real ontology questions."""

import argparse
import asyncio
import json
import os
import secrets
import statistics
import tempfile
import time
from math import ceil
from pathlib import Path
from unittest.mock import patch

import httpx

from scripts.perf.ontology_snapshot_scale import ACTOR, seed
from scripts.perf.pstack_wave5_bench import isolated_database


async def measure(engine, rows, concurrency, requests):
    from fastapi import FastAPI
    from sqlalchemy.orm import Session

    from app.api.v1.knowledge_graph import enterprise_ontology as routes
    from app.infrastructure.database.connection import get_db
    from app.infrastructure.exceptions import register_exception_handlers

    tenant, root, _ = seed(engine, rows)
    app = FastAPI()
    app.include_router(routes.router, prefix="/ontologies")
    register_exception_handlers(app)

    def session():
        with Session(engine, expire_on_commit=False) as db:
            yield db

    app.dependency_overrides[get_db] = session

    @app.get("/ping")
    async def ping():
        return "ok"

    expected = [0] * 256
    for i in range(1, rows + 1):
        if i % 11 and i % 5 and 10 <= i % 101 < 70:
            expected[i % 256] += i % 101

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app),
        base_url="http://fixture",
        headers={"X-Tenant-ID": str(tenant), "X-User-ID": ACTOR},
    ) as client:

        async def ask(i):
            plant = (17 * i + 3) % 256
            question = f"查询 plant 为 P-{plant:03d} 且 amount 至少 10 且低于 70 的订单总额"
            started = time.perf_counter()
            reply = await client.post(root + "/ask", json={"question": question})
            duration = 1000 * (time.perf_counter() - started)
            reply.raise_for_status()
            body = reply.json()
            assert not body["unavailable"] and body["metric"]["complete"], body
            assert body["metric"]["value"] == expected[plant], (body, expected[plant])
            return duration

        async def worker(index):
            return [await ask(i) for i in range(index, requests, concurrency)]

        samples = []
        finished = asyncio.Event()

        async def pulse():
            # Include scheduling delay. Timing only inside the ping handler hides event loop stalls.
            while not finished.is_set():
                start = time.perf_counter()
                await asyncio.sleep(0.01)
                assert (await client.get("/ping")).json() == "ok"
                samples.append(max(0, (time.perf_counter() - start) * 1000 - 10))

        with patch.object(routes, "create_llm_client", side_effect=AssertionError("Unexpected model call")):
            await ask(0)
            start = time.perf_counter()
            async with asyncio.TaskGroup() as group:
                group.create_task(pulse())
                jobs = [group.create_task(worker(i)) for i in range(concurrency)]
                await asyncio.gather(*jobs)
                seconds = time.perf_counter() - start
                finished.set()
        latencies = sorted(value for job in jobs for value in job.result())
        assert len(latencies) == requests
        return {
            "rows": rows,
            "clients": concurrency,
            "verified": len(latencies),
            "ask_p50_ms": statistics.median(latencies),
            "ask_p95_ms": latencies[ceil(len(latencies) * 0.95) - 1],
            "throughput": len(latencies) / seconds,
            "pings": len(samples),
            "max_ping_delay_ms": max(samples),
            "latencies_ms": latencies,
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=int, default=1_000_000)
    parser.add_argument("--clients", type=int, default=8)
    parser.add_argument("--requests", type=int, default=24)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.rows < 100_000 or not 1 <= args.clients <= min(32, args.requests):
        parser.error("Use at least 100,000 rows, up to 32 clients, and at least one request per client")
    with tempfile.TemporaryDirectory(prefix="ragvia-ask-scale-") as folder:
        os.environ.update(
            SECRET_KEY=secrets.token_hex(32),
            AUTH_MODE="header",
            LOCAL_DEV_TENANT_BOOTSTRAP_ENABLED="false",
            TABLE_STORE_DIR=folder,
            MIMIRQ_OPENAPI_EXPORT="1",
        )
        with isolated_database("ragvia-local-preview-postgres-recovery", 55590) as (engine, cleanup):
            os.environ["DATABASE_URL"] = engine.url.render_as_string(hide_password=False)
            result = asyncio.run(measure(engine, args.rows, args.clients, args.requests))
            assert engine.pool.checkedout() == 0
    assert cleanup["dropped"] and not cleanup["remaining"]
    args.output.write_text(json.dumps({**result, "cleanup_verified": True}, indent=2), encoding="utf8")
    print(json.dumps({key: value for key, value in result.items() if key != "latencies_ms"}))


if __name__ == "__main__":
    main()
