"""Exercise published ontology reads against disposable MySQL 8 and PostgreSQL databases.

Run from the repository root with python -m scripts.smoke_enterprise_ontology_mysql.
The MySQL image must already exist locally. Only the explicitly selected local PostgreSQL
container supplies the administrative connection for a uniquely named temporary database.
"""

import argparse
import json
import os
import secrets
import subprocess
import time
from contextlib import closing, contextmanager
from copy import deepcopy
from datetime import UTC, datetime
from uuid import uuid4
from zoneinfo import ZoneInfo

import pymysql
from fastapi import FastAPI
from fastapi.testclient import TestClient
from sqlalchemy import select
from sqlalchemy.orm import Session

from scripts.perf.pstack_wave5_bench import isolated_database

ACCOUNT = "ontology-fixture"
OBSERVED = "2026-11-23T12:00:00-08:00"
BASE = "/api/v1/kg/ontologies"


@contextmanager
def mysql_fixture():
    password = secrets.token_hex(24)
    container = subprocess.check_output(
        [
            "docker",
            "run",
            "--rm",
            "--detach",
            "--pull=never",
            "--name",
            "ragvia-ontology-mysql-" + uuid4().hex[:12],
            "--publish",
            "127.0.0.1::3306",
            "--env",
            "MYSQL_ROOT_PASSWORD",
            "--env",
            "MYSQL_DATABASE=maintenance",
            "mysql:8.0.36",
        ],
        env={**os.environ, "MYSQL_ROOT_PASSWORD": password},
        text=True,
    ).strip()
    try:
        address = subprocess.check_output(["docker", "port", container, "3306/tcp"], text=True).strip()
        host, port = address.rsplit(":", 1)
        assert host == "127.0.0.1"
        config = {"host": host, "port": int(port), "database": "maintenance"}
        deadline = time.monotonic() + 120
        while True:
            try:
                writer = pymysql.connect(**config, user="root", password=password, autocommit=True, connect_timeout=3)
                break
            except pymysql.err.OperationalError as exc:
                if exc.args[0] not in {2003, 2013} or time.monotonic() >= deadline:
                    raise
                time.sleep(1)
        with closing(writer), writer.cursor() as cursor:
            reader = secrets.token_hex(24)
            cursor.execute("CREATE USER 'ontology_reader'@'%%' IDENTIFIED BY %s", (reader,))
            cursor.execute("GRANT SELECT ON maintenance.* TO 'ontology_reader'@'%'")
            cursor.execute("SELECT VERSION(), @@session.sql_mode")
            version, mode = cursor.fetchone()
            print(json.dumps({"mysql": version, "sql_mode": mode}), flush=True)
            yield cursor, {**config, "username": "ontology_reader", "password": reader}
    finally:
        subprocess.run(["docker", "rm", "--force", "--volumes", container], check=True, stdout=subprocess.DEVNULL)


def seed_tables(cursor):
    cursor.execute("CREATE TABLE equipment (id VARCHAR(30) PRIMARY KEY, name VARCHAR(100))")
    cursor.execute(
        "CREATE TABLE work_orders (row_id BIGINT AUTO_INCREMENT PRIMARY KEY, id VARCHAR(30), asset_id VARCHAR(30), "
        "deadline DATETIME(6), state VARCHAR(20), visible_to VARCHAR(80), amount DECIMAL(12,2))"
    )

    cursor.execute("INSERT INTO equipment VALUES ('E-102','一号泵'), ('E-103','二号泵')")
    cursor.executemany(
        "INSERT INTO work_orders (id,asset_id,deadline,state,visible_to,amount) VALUES (%s,%s,%s,%s,%s,%s)",
        [
            ("WO-01", "E-102", "2026-11-08 20:00:00", "OPEN", "ontology-fixture", 10),
            ("WO-02", "E-102", "2026-11-10 20:00:00", "CLOSED", "ontology-fixture", 5),
            ("WO-03", "E-102", "2026-11-29 20:00:00", "OPEN", "ontology-fixture", 20),
            ("WO-04", "E-103", "2026-11-09 20:00:00", "OPEN", "ontology-fixture", 7),
            ("WO-05", "E-102", "2026-11-09 20:00:00", "OPEN", "other-account", 999),
        ],
    )


def sync_catalog(engine, config, tenant_id):
    from app.connectors.catalog import run_catalog_sync
    from app.connectors.store import SQLAlchemyCatalogStore
    from app.models.connectors.configs import ConnectorConfig
    from app.models.datasets.catalog import DbCatalogTable
    from app.models.datasets.records import Dataset
    from app.models.identity.workspaces import Tenant, TenantMember

    dataset_id = uuid4()
    with Session(engine) as db:
        db.add(Tenant(id=tenant_id, name="mysql-smoke"))
        db.flush()
        db.add(TenantMember(tenant_id=tenant_id, user_id=ACCOUNT, role="owner"))
        db.add(Dataset(id=dataset_id, tenant_id=tenant_id, owner_id=ACCOUNT, name="Maintenance"))
        db.flush()
        connector = ConnectorConfig(
            tenant_id=tenant_id, dataset_id=dataset_id, connector_id="mysql_catalog", name="MySQL smoke", config=config
        )
        db.add(connector)
        db.flush()
        sync = run_catalog_sync(
            tenant_id=tenant_id,
            dataset_id=dataset_id,
            connector_id=connector.connector_id,
            connector_config_id=connector.id,
            config=config,
            store=SQLAlchemyCatalogStore(db=db),
        )
        tables = db.scalars(select(DbCatalogTable).where(DbCatalogTable.dataset_id == dataset_id))
        ids = {row.table_name: "catalog:" + str(row.id) for row in tables}
        db.commit()
    return ids, sync["columns_upserted"]


def register_catalog(engine, config, tenant_id):
    ids, columns = sync_catalog(engine, config, tenant_id)
    assert set(ids) == {"equipment", "work_orders"} and columns == 9
    print("MySQL catalog: 2 tables, 9 columns", flush=True)
    return ids


def maintenance_model(assets):
    from scripts.smoke_enterprise_ontology_bound_sources import definition

    model = definition(assets)
    del model["actions"]
    model["object_types"]["work_order"]["properties"]["amount"] = {"type": "number", "label": "金额"}
    model["bindings"][1]["columns"]["amount"] = "amount"
    model["metrics"]["open_amount"] = {
        "object_type": "work_order",
        "property": "amount",
        "aggregate": "sum",
        "allowed_filters": ["equipment_id", "amount"],
        "dimensions": ["equipment_id"],
        "required_filters": {"status": "OPEN"},
        "label": "未完成工单金额",
        "unit": "元",
    }
    return model


def verify(engine, config, cursor):
    import app.models.registry  # noqa: F401
    from app.api.v1.knowledge_graph.enterprise_ontology import router
    from app.infrastructure.database.connection import Base, get_db
    from app.infrastructure.exceptions import register_exception_handlers
    from app.infrastructure.security.jwt_tokens import create_access_token

    Base.metadata.create_all(engine)
    tenant_id = uuid4()
    model = maintenance_model(register_catalog(engine, config, tenant_id))
    token, _ = create_access_token(ACCOUNT, tenant_id=str(tenant_id))
    headers = {"X-Tenant-ID": str(tenant_id), "Authorization": "Bearer " + token}

    def scoped_db():
        with Session(engine, expire_on_commit=False, autoflush=False) as db:
            yield db

    app = FastAPI()
    app.include_router(router, prefix=BASE)
    app.dependency_overrides[get_db] = scoped_db
    register_exception_handlers(app)
    with TestClient(app, headers=headers) as client:

        def request(path, body, status=200):
            response = client.post(BASE + path, json=body)
            assert response.status_code == status, (path, response.status_code, response.text[:400])
            return response.json()

        previews = request("/binding-preview", model)
        assert not any(item["issues"] for item in previews), previews
        workspace = request("", model, 201)
        version_path = "/" + workspace["id"] + "/versions"
        version = request(version_path, {"expected_revision": 1}, 201)
        prefix = version_path + "/" + version["id"]
        print("Preflight and publication passed", flush=True)
        key = {"key": {"equipment_id": "E-102"}}
        pump = request(prefix + "/objects/equipment/lookup", key)
        assert pump["attributes"]["name"] == "一号泵"
        related = request(prefix + "/relations/order_for_equipment/from/equipment", key)
        assert {item["key"]["order_id"] for item in related["objects"]} == {"WO-01", "WO-02", "WO-03"}
        for order, expected in [("WO-01", "true"), ("WO-02", "false"), ("WO-03", "false"), ("WO-05", None)]:
            rule = request(
                prefix + "/rules/overdue",
                {"key": {"order_id": order}, "observed_at": OBSERVED},
                200 if expected else 404,
            )
            if expected:
                assert rule["outcome"] == expected, rule
        query = {"filters": key["key"], "observed_at": OBSERVED}
        window = {**query, "start": "2026-11-01T00:00:00-07:00", "end": "2026-12-01T00:00:00-08:00"}
        count = request(prefix + "/metrics/overdue_work_orders", window)
        assert count["value"] == 1 and count["complete"], count
        assert request(prefix + "/functions/calculate_overdue", window)["result"]["value"] == 1
        print("Object, scoped relations, rule, function and timezone window passed", flush=True)
        for question, expected in [
            ("设备 E-102 的未完成工单金额是多少元？", 30),
            ("设备 E-102 的逾期工单数是多少？", 1),
        ]:
            data = request(prefix + "/ask", {"question": question, "observed_at": OBSERVED})
            assert data["metric"]["value"] == expected and not data["unavailable"], data["answer"]
            print(data["answer"], flush=True)
        check_conditional_questions(request, prefix)
        check_mapped_amount(request, model)
        check_calendar_dates(cursor, config, model)
        check_changes(request, prefix, model, cursor)


def check_conditional_questions(request, prefix):
    first = "查询 equipment_id 为 E-102 的未完成工单金额，金额至少 10 元。"
    second = "再加上金额低于 20 元呢？"
    history = []
    for question, expected in [(first, 30), (second, 10), ("不限金额，其他条件不变。", 30)]:
        data = request(prefix + "/ask", {"question": question, "history": history, "observed_at": OBSERVED})
        assert not data["unavailable"] and data["metric"]["complete"]
        assert data["metric"]["value"] == expected
        assert data["metric"]["query"]["filters"] == {"equipment_id": "E-102"}
        history.append({"role": "user", "content": question})
    grouped = request(
        prefix + "/metrics/open_amount",
        {
            "group_by": ["equipment_id"],
            "conditions": [
                {"field": "equipment_id", "operator": "in", "values": ["E-102", "E-103"]},
                {"field": "amount", "operator": "ge", "values": [7]},
                {"field": "amount", "operator": "lt", "values": [20]},
            ],
        },
    )
    assert {group["dimensions"]["equipment_id"]: group["value"] for group in grouped["groups"]} == {
        "E-102": 10,
        "E-103": 7,
    }
    print("Grouped totals and multi-turn MySQL questions passed: 30, 10, 30", flush=True)


def check_mapped_amount(request, model):
    mapped = deepcopy(model)
    mapped["ontology"] = "equipment_aliases"
    mapped["object_types"]["equipment"]["key_prefix"] = "E-"
    mapped["bindings"][0]["columns"]["equipment_id"] = {"column": "id", "values": {"E-102": "E-900"}}
    workspace = request("", mapped, 201)
    versions = f"/{workspace['id']}/versions"
    version = request(versions, {"expected_revision": 1}, 201)
    prefix = f"{versions}/{version['id']}"
    key = {"equipment_id": "E-900"}
    related = request(prefix + "/relations/order_for_equipment/from/equipment", {"key": key})
    assert {row["key"]["order_id"] for row in related["objects"]} == {"WO-01", "WO-02", "WO-03"}
    result = request(prefix + "/ask", {"question": "设备 E-900 的未完成工单金额是多少元？", "observed_at": OBSERVED})
    assert result["metric"]["value"] == 30 and result["metric"]["query"]["filters"] == key
    print("Mapped relation and published amount agree for E-900", flush=True)


def check_calendar_dates(cursor, config, model):
    from app.rag.kg.enterprise_ontology.definition import OntologyDefinition
    from app.rag.kg.enterprise_ontology.metrics import MetricQuery, compile_snapshot_metric

    cursor.execute(
        "CREATE TABLE calendar_orders (deadline DATE, amount DECIMAL(12,2), state VARCHAR(20), visible_to VARCHAR(80))"
    )
    cursor.executemany(
        "INSERT INTO calendar_orders VALUES (%s,%s,'OPEN',%s)",
        [
            ("2026-10-31", 40, ACCOUNT),
            ("2026-11-01", 10, ACCOUNT),
            ("2026-11-02", 20, ACCOUNT),
            ("2026-11-01", 999, "other"),
        ],
    )
    payload = deepcopy(model)
    payload["object_types"]["work_order"]["properties"]["due_at"] = "date"
    payload["metrics"]["open_amount"]["time_property"] = "due_at"
    definition = OntologyDefinition.model_validate(payload)
    connection = pymysql.connect(
        host=config["host"],
        port=config["port"],
        database=config["database"],
        user=config["username"],
        password=config["password"],
        connect_timeout=5,
    )
    with closing(connection), connection.cursor() as reader:
        for name in ("America/Los_Angeles", "Asia/Shanghai", "UTC"):
            zone = ZoneInfo(name)
            metric = definition.metrics["open_amount"]
            metric.timezone = name
            for before, expected in [(False, 10), (True, 40)]:
                metric.before_observation = before
                query = (
                    MetricQuery(observed_at=datetime(2026, 11, 1, 15, 30, tzinfo=zone).astimezone(UTC))
                    if before
                    else MetricQuery(
                        start=datetime(2026, 11, 1, tzinfo=zone).astimezone(UTC),
                        end=datetime(2026, 11, 2, tzinfo=zone).astimezone(UTC),
                    )
                )
                sql, params = compile_snapshot_metric(
                    definition, "open_amount", "calendar_orders", query, account_id=ACCOUNT, dialect="mysql"
                )
                reader.execute(sql, params)
                assert reader.fetchone() == (expected,), (name, before)
    print("Six MySQL DATE checks passed across three business timezones", flush=True)


def check_changes(request, prefix, model, cursor):
    path = prefix + "/metrics/open_amount"
    query = {"filters": {"equipment_id": "E-102"}}

    def check_total(expected):
        cursor.execute(
            "SELECT SUM(amount) FROM work_orders WHERE asset_id='E-102' AND state='OPEN' AND visible_to=%s", (ACCOUNT,)
        )
        raw = cursor.fetchone()[0]
        result = request(path, query)
        assert result["value"] == float(raw) == expected and result["complete"], result
        print("MySQL = published metric:", expected, flush=True)

    check_total(30)
    grouped = {"group_by": ["equipment_id"]}
    groups = request(path, grouped)
    assert groups["complete"] and len(groups["groups"]) == 2
    cursor.execute(
        "SELECT asset_id,SUM(amount) FROM work_orders WHERE state='OPEN' AND visible_to=%s GROUP BY asset_id",
        (ACCOUNT,),
    )
    assert {g["dimensions"]["equipment_id"]: g["value"] for g in groups["groups"]} == dict(cursor.fetchall())
    empty_filter = {"filters": {"equipment_id": "E-404"}}
    empty = request(path, empty_filter)
    assert empty["complete"] and empty["value"] is None
    assert request(prefix + "/metrics/overdue_work_orders", {**empty_filter, "observed_at": OBSERVED})["value"] == 0
    cursor.execute("START TRANSACTION")
    cursor.execute("UPDATE work_orders SET amount=10.25 WHERE id='WO-01'")
    assert request(path, query)["value"] == 30
    cursor.execute("COMMIT")
    check_total(30.25)
    cursor.execute("UPDATE work_orders SET amount=10 WHERE id='WO-01'")
    print("Grouped totals, empty sum/count and committed decimal update passed", flush=True)
    insert = "INSERT INTO work_orders(id,asset_id,deadline,state,visible_to,amount) VALUES ('WO-06','E-102',NOW(),'OPEN',%s,7)"
    cursor.execute(insert, (ACCOUNT,))
    check_total(37)
    cursor.execute(insert, (ACCOUNT,))
    replay_id = cursor.lastrowid
    for params in (query, grouped):
        request(path, params, 409)
    request(prefix + "/objects/work_order/lookup", {"key": {"order_id": "WO-06"}}, 409)
    assert any(
        issue["code"] == "missing_or_duplicate_identity"
        for item in request("/binding-preview", model)
        for issue in item["issues"]
    )
    cursor.execute("DELETE FROM work_orders WHERE row_id=%s", (replay_id,))
    check_total(37)
    cursor.execute("UPDATE work_orders SET state='CLOSED' WHERE id='WO-06'")
    check_total(30)
    cursor.execute("UPDATE work_orders SET id=NULL WHERE id='WO-06'")
    request(path, query, 409)
    cursor.execute("DELETE FROM work_orders WHERE id IS NULL")
    check_total(30)
    cursor.execute("ALTER TABLE work_orders RENAME COLUMN amount TO amount_v2")
    request(path, query, 409)
    print("Duplicate/missing key, deletion and renamed source column passed", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--postgres-container", default="ragvia-local-preview-postgres-recovery")
    parser.add_argument("--postgres-port", type=int, default=55590)
    args = parser.parse_args()
    os.environ.update(
        SECRET_KEY=secrets.token_hex(32),
        AUTH_MODE="jwt",
        JWT_TENANT_CLAIM="tenant_id",
        JWT_ENFORCE_TENANT_HEADER_MATCH="true",
        LOCAL_DEV_TENANT_BOOTSTRAP_ENABLED="false",
    )
    with mysql_fixture() as (cursor, config):
        seed_tables(cursor)
        with isolated_database(args.postgres_container, args.postgres_port) as (engine, cleanup):
            os.environ["DATABASE_URL"] = engine.url.render_as_string(hide_password=False)
            verify(engine, config, cursor)
    assert cleanup["dropped"]
    print("PASS: MySQL fixture removed, temporary PostgreSQL database dropped")


if __name__ == "__main__":
    main()
