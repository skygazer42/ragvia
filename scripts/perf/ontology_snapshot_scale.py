"""Exercise the versioned metrics API on generated rows and disposable local storage."""

import argparse
import json
import os
import secrets
import sqlite3
import statistics
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from math import ceil
from pathlib import Path
from uuid import uuid4

from scripts.perf.pstack_wave5_bench import isolated_database

ACTOR = "snapshot-tester"


def seed(engine, count):
    from sqlalchemy.orm import Session

    import app.models.registry  # noqa: F401
    from app.infrastructure.database.connection import Base
    from app.models.datasets.records import Dataset
    from app.models.documents.records import Document
    from app.models.identity.workspaces import Tenant, TenantMember
    from app.rag.kg.enterprise_ontology.definition import OntologyDefinition
    from app.rag.kg.enterprise_ontology.snapshots import preview_bindings
    from app.rag.kg.enterprise_ontology.versions import create_ontology, publish_version
    from app.services.tables.store_paths import format_table_id, table_store_path

    Base.metadata.create_all(engine)
    tenant, dataset, document = uuid4(), uuid4(), uuid4()
    table_id = format_table_id(document_id=document, sheet_index=0)
    path = table_store_path(tenant_id=tenant, dataset_id=dataset, document_id=document)
    path.parent.mkdir(parents=True, exist_ok=True)
    columns = ["id", "plant", "state", "amount", "owner"]
    with closing(sqlite3.connect(path)) as connection:
        connection.execute("CREATE TABLE sheet_0(id INTEGER, plant TEXT, state TEXT, amount INTEGER, owner TEXT)")
        connection.execute(
            """
            WITH RECURSIVE seq(n) AS (SELECT 1 UNION ALL SELECT n+1 FROM seq WHERE n < ?)
            INSERT INTO sheet_0 SELECT n, printf('P-%03d',n%256),
                CASE WHEN n%5=0 THEN 'CLOSED' ELSE 'OPEN' END,n%101,
                CASE WHEN n%11=0 THEN 'other' ELSE ? END FROM seq
            """,
            (count, ACTOR),
        )
        connection.commit()
        assert connection.execute("SELECT COUNT(*) FROM sheet_0").fetchone() == (count,)
    metadata = {
        "table_store": {
            "tables": [
                {
                    "table_id": table_id,
                    "row_count": count,
                    "col_count": len(columns),
                    "columns": [
                        {"name": name, "dtype": "int64" if name in {"id", "amount"} else "object"} for name in columns
                    ],
                }
            ]
        }
    }
    definition = OntologyDefinition.model_validate(
        {
            "schema_version": 1,
            "ontology": "production",
            "object_types": {
                "order": {
                    "key": ["id"],
                    "properties": {"id": "integer", "plant": "string", "state": "string", "amount": "integer"},
                }
            },
            "bindings": [
                {
                    "object_type": "order",
                    "role": "primary",
                    "asset_id": table_id,
                    "identity_columns": ["id"],
                    "row_access_column": "owner",
                    "columns": {name: name for name in columns[:-1]},
                }
            ],
            "metrics": {
                "total": {
                    "label": "订单总额",
                    "object_type": "order",
                    "property": "amount",
                    "aggregate": "sum",
                    "required_filters": {"state": "OPEN"},
                    "allowed_filters": ["plant", "amount"],
                }
            },
        }
    )
    with Session(engine, expire_on_commit=False) as db:
        db.add(Tenant(id=tenant, name="temporary"))
        db.flush()
        db.add_all(
            [
                TenantMember(tenant_id=tenant, user_id=ACTOR, role="owner"),
                Dataset(id=dataset, tenant_id=tenant, owner_id=ACTOR, name="generated"),
            ]
        )
        db.flush()
        db.add(
            Document(
                id=document,
                tenant_id=tenant,
                dataset_id=dataset,
                filename="orders.csv",
                file_type="csv",
                file_size=path.stat().st_size,
                file_path="generated.csv",
                status="completed",
                owner_id=ACTOR,
                access_mode="inherit",
                doc_metadata=metadata,
            )
        )
        db.commit()
        [preview] = preview_bindings(db, tenant_id=tenant, account_id=ACTOR, definition=definition)
        assert not preview.issues, preview.issues
        definition.bindings[0].asset_revision = preview.asset_revision
        workspace = create_ontology(db, tenant, definition, account_id=ACTOR)
        version = publish_version(db, workspace, expected_revision=1, account_id=ACTOR, frozen_definition=definition)
        return tenant, f"/ontologies/{workspace.id}/versions/{version.id}", path


def measure(engine, count, clients, samples):
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    from sqlalchemy.orm import Session

    from app.api.v1.knowledge_graph.enterprise_ontology import router
    from app.infrastructure.database.connection import get_db
    from app.infrastructure.exceptions import register_exception_handlers

    tenant, base, path = seed(engine, count)
    app = FastAPI()
    app.include_router(router, prefix="/ontologies")
    register_exception_handlers(app)

    def session():
        with Session(engine, expire_on_commit=False) as db:
            yield db

    app.dependency_overrides[get_db] = session
    expected = [0] * 256
    for i in range(1, count + 1):
        if i % 11 and i % 5 and 10 <= i % 101 < 70:
            expected[i % 256] += i % 101
    results = []
    with TestClient(app, headers={"X-Tenant-ID": str(tenant), "X-User-ID": ACTOR}) as client:
        started = time.perf_counter()
        response = client.post(base + "/snapshots", json={"label": "验收台账", "request_id": str(uuid4())})
        assert response.status_code == 201, (response.status_code, response.text[:150])
        capture_ms = 1000 * (time.perf_counter() - started)
        snapshot_id = response.json()["id"]
        [archive] = list(path.parent.glob("*.hdb"))

        def query(pair):
            i, mode = pair
            plant = (17 * i + 3) % 256
            payload = {
                "filters": {"plant": f"P-{plant:03d}"},
                "conditions": [
                    {"field": "amount", "operator": "ge", "values": [10]},
                    {"field": "amount", "operator": "lt", "values": [70]},
                ],
            }
            start = time.perf_counter()
            reply = client.post(
                base + "/metrics/total", params={"snapshot_id": snapshot_id} if mode == "snapshot" else {}, json=payload
            )
            duration = (time.perf_counter() - start) * 1000
            assert reply.status_code == 200, (reply.status_code, reply.text[:160])
            answer = reply.json()
            assert answer["complete"] and answer["value"] == expected[plant], (answer, expected[plant])
            return duration

        for mode in ("live", "snapshot"):
            query((0, mode))
        for workers in clients:
            for mode in ("live", "snapshot"):
                with ThreadPoolExecutor(max_workers=workers) as pool:
                    start = time.perf_counter()
                    elapsed = list(pool.map(query, [(index, mode) for index in range(samples)]))
                    seconds = time.perf_counter() - start
                entry = {
                    "mode": mode,
                    "clients": workers,
                    "requests": samples,
                    "p50_ms": round(statistics.median(elapsed), 2),
                    "p95_ms": round(sorted(elapsed)[ceil(0.95 * samples) - 1], 2),
                    "rps": round(samples / seconds, 2),
                }
                print(json.dumps(entry), flush=True)
                results.append({**entry, "latencies_ms": elapsed})
        with closing(sqlite3.connect(path)) as writer:
            writer.execute("INSERT INTO sheet_0 VALUES (?, 'P-003','OPEN', 13, ?)", (count + 1, ACTOR))
            writer.commit()
        query((0, "snapshot"))
        expected[3] += 13
        query((0, "live"))
        return {
            "rows": count,
            "capture_ms": capture_ms,
            "snapshot_bytes": archive.stat().st_size,
            "live_bytes": path.stat().st_size,
            "runs": results,
            "post_capture_change_verified": True,
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=int, default=1_000_000)
    parser.add_argument("--requests", type=int, default=24)
    parser.add_argument("--clients", nargs="+", type=int, default=[1, 4, 8])
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.rows < 100000 or not 1 <= min(args.clients) <= max(args.clients) <= 16 or args.requests < max(args.clients):
        parser.error("Use at least 100,000 rows and 1–16 clients with at least one request each")
    with tempfile.TemporaryDirectory(prefix="ragvia-scale-") as folder:
        os.environ.update(
            SECRET_KEY=secrets.token_hex(32),
            AUTH_MODE="header",
            LOCAL_DEV_TENANT_BOOTSTRAP_ENABLED="false",
            TABLE_STORE_DIR=folder,
            MIMIRQ_OPENAPI_EXPORT="1",
        )
        with isolated_database("ragvia-local-preview-postgres-recovery", 55590) as (engine, cleanup):
            os.environ["DATABASE_URL"] = engine.url.render_as_string(hide_password=False)
            result = measure(engine, args.rows, args.clients, args.requests)
    assert cleanup["dropped"] and not cleanup["remaining"]
    args.output.write_text(json.dumps({**result, "cleanup_verified": True}, indent=2), encoding="utf8")


if __name__ == "__main__":
    main()
