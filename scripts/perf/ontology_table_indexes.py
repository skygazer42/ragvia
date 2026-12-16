"""Profile live Table Store preparation on disposable, registered SQLite sources.

Run with ``python -m scripts.perf.ontology_table_indexes --rows 1000000``.
No services, providers, repository dotenv file, or existing databases are used.
"""

import argparse
import csv
import json
import os
import sqlite3
import statistics
import tempfile
import time
from collections.abc import Callable, Iterator
from contextlib import closing, contextmanager
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import TYPE_CHECKING
from unittest.mock import patch
from uuid import UUID, uuid4

from sqlalchemy import JSON, MetaData, create_engine
from sqlalchemy.orm import Session

if TYPE_CHECKING:
    from app.rag.kg.enterprise_ontology.definition import OntologyDefinition


@dataclass
class RegisteredTable:
    db: Session
    tenant_id: UUID
    dataset_id: UUID
    table_id: str
    path: Path
    definition: "OntologyDefinition"
    totals: dict[str, int]
    count: int


@contextmanager
def registered_table(count: int, *, csv_import: bool) -> Iterator[RegisteredTable]:
    import app.models.registry  # noqa: F401
    from app.infrastructure.config import settings
    from app.models.datasets.access import DatasetGroupPermission, DatasetPermission
    from app.models.datasets.records import Dataset
    from app.models.documents.access import DocumentGroupPermission, DocumentPermission
    from app.models.documents.records import Document
    from app.models.identity.workspaces import Tenant, TenantGroup, TenantGroupMember, TenantMember
    from app.models.knowledge_graph.enterprise_ontology import EnterpriseOntology, EnterpriseOntologyVersion
    from app.rag.kg.enterprise_ontology.definition import OntologyDefinition
    from app.services.tables.store import import_table_document
    from app.services.tables.store_paths import format_table_id, table_store_path

    engine = create_engine("sqlite://")
    metadata = MetaData()
    for model in (Dataset, Document):
        model.__table__.to_metadata(metadata).c["metadata"].type = JSON()
    for model in (
        Tenant,
        TenantMember,
        TenantGroup,
        TenantGroupMember,
        DatasetPermission,
        DatasetGroupPermission,
        DocumentPermission,
        DocumentGroupPermission,
        EnterpriseOntology,
        EnterpriseOntologyVersion,
    ):
        model.__table__.to_metadata(metadata)
    metadata.create_all(engine)
    try:
        with (
            tempfile.TemporaryDirectory(prefix="ragvia-table-indexes-") as folder,
            patch.object(settings, "TABLE_STORE_DIR", str(Path(folder) / "store")),
            patch.object(settings, "LOCAL_DEV_TENANT_BOOTSTRAP_ENABLED", False),
            Session(engine) as db,
        ):
            tenant_id, dataset_id, document_id = uuid4(), uuid4(), uuid4()
            path = table_store_path(tenant_id=tenant_id, dataset_id=dataset_id, document_id=document_id)
            path.parent.mkdir(parents=True, exist_ok=True)
            table_id = format_table_id(document_id=document_id, sheet_index=0)
            columns = ["record_key", "segment", "lifecycle", "quantity", "reader_scope"]
            totals: dict[str, int] = {}

            def rows():
                for key in range(1, count + 1):
                    segment = f"zone-{key % 257}"
                    lifecycle = "active" if key % 5 else "inactive"
                    scope = "reader" if key % 11 else "other"
                    quantity = key % 101
                    if scope == "reader" and lifecycle == "active":
                        totals[segment] = totals.get(segment, 0) + quantity
                    yield key, segment, lifecycle, quantity, scope

            if csv_import:
                csv_path = Path(folder) / "generated.csv"
                with csv_path.open("w", newline="", encoding="utf-8") as stream:
                    writer = csv.writer(stream)
                    writer.writerow(columns)
                    writer.writerows(rows())
                assets = import_table_document(
                    tenant_id=tenant_id,
                    dataset_id=dataset_id,
                    document_id=document_id,
                    file_path=csv_path,
                    max_rows=count + 1,
                    max_cols=len(columns),
                    sample_rows=8,
                )
                tables = [json.loads(json.dumps(asdict(asset), default=str)) for asset in assets]
            else:
                with closing(sqlite3.connect(path)) as connection, connection:
                    connection.execute(
                        "CREATE TABLE sheet_0(record_key INTEGER, segment TEXT, lifecycle TEXT, "
                        "quantity INTEGER, reader_scope TEXT)"
                    )
                    connection.executemany("INSERT INTO sheet_0 VALUES (?, ?, ?, ?, ?)", rows())
                tables = [
                    {
                        "table_id": table_id,
                        "row_count": count,
                        "col_count": len(columns),
                        "columns": [
                            {"name": column, "dtype": "int64" if column in {"record_key", "quantity"} else "object"}
                            for column in columns
                        ],
                    }
                ]
            db.add(Tenant(id=tenant_id, name="temporary-index-fixture"))
            db.flush()
            db.add_all(
                [
                    Dataset(id=dataset_id, tenant_id=tenant_id, owner_id="reader", name="generated"),
                    TenantMember(tenant_id=tenant_id, user_id="reader", role="owner"),
                ]
            )
            db.flush()
            db.add(
                Document(
                    id=document_id,
                    tenant_id=tenant_id,
                    dataset_id=dataset_id,
                    filename="generated.csv",
                    file_type="csv",
                    file_size=path.stat().st_size,
                    file_path=str(Path(folder) / "generated.csv"),
                    status="completed",
                    owner_id="reader",
                    access_mode="inherit",
                    doc_metadata={"table_store": {"tables": tables}},
                )
            )
            db.commit()
            definition = OntologyDefinition.model_validate(
                {
                    "schema_version": 1,
                    "ontology": "generated_volume",
                    "object_types": {
                        "entry": {
                            "key": ["key"],
                            "properties": {"key": "integer", "area": "string", "state": "string", "units": "integer"},
                        }
                    },
                    "bindings": [
                        {
                            "object_type": "entry",
                            "role": "primary",
                            "asset_id": table_id,
                            "identity_columns": ["record_key"],
                            "row_access_column": "reader_scope",
                            "columns": {
                                "key": "record_key",
                                "area": "segment",
                                "state": "lifecycle",
                                "units": "quantity",
                            },
                        }
                    ],
                    "metrics": {
                        "volume": {
                            "object_type": "entry",
                            "property": "units",
                            "aggregate": "sum",
                            "required_filters": {"state": "active"},
                            "allowed_filters": ["area", "units"],
                        }
                    },
                }
            )
            yield RegisteredTable(db, tenant_id, dataset_id, table_id, path, definition, totals, count)
    finally:
        engine.dispose()


def _summary(samples: list[float]) -> dict:
    return {"p50_ms": round(statistics.median(samples), 3), "samples_ms": [round(value, 3) for value in samples]}


def _timed(action: Callable[[], object]) -> tuple[float, object]:
    start = time.perf_counter()
    result = action()
    return (time.perf_counter() - start) * 1000, result


def _sql_profile(path: Path, sql: str, parameters: tuple, *, expected: list[tuple], samples: int) -> dict:
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as connection:
        assert connection.execute(sql, parameters).fetchall() == expected
        times = []
        for _ in range(samples):
            elapsed, result = _timed(lambda: connection.execute(sql, parameters).fetchall())
            assert result == expected
            times.append(elapsed)
        work = 0

        def progress():
            nonlocal work
            work += 1000
            return 0

        connection.set_progress_handler(progress, 1000)
        assert connection.execute(sql, parameters).fetchall() == expected
        connection.set_progress_handler(None, 0)
        plan = [row[3] for row in connection.execute("EXPLAIN QUERY PLAN " + sql, parameters)]
    return _summary(times) | {"sql": sql, "parameters": parameters, "plan": plan, "vm_steps_approx": work}


def _profile(source: RegisteredTable, *, samples: int) -> dict:
    from app.rag.kg.enterprise_ontology.metrics import MetricQuery, compile_snapshot_metric, evaluate_snapshot_metric
    from app.rag.kg.enterprise_ontology.objects import read_business_object
    from app.rag.kg.enterprise_ontology.snapshots import identity_check_sql

    scope = {"tenant_id": source.tenant_id, "account_id": "reader", "definition": source.definition}
    metric_times, point_times = [], []
    point = max(1, source.count - 2)
    if point % 11 == 0:
        point -= 1
    for index in range(samples + 1):
        segment = f"zone-{(13 + index * 17) % 257}"
        query = MetricQuery(filters={"area": segment})
        elapsed, result = _timed(lambda: evaluate_snapshot_metric(source.db, **scope, metric_id="volume", query=query))
        assert result.complete and result.value == source.totals.get(segment)
        if index:
            metric_times.append(elapsed)
        elapsed, result = _timed(
            lambda: read_business_object(source.db, **scope, object_type="entry", key={"key": point})
        )
        assert result.attributes["units"] == point % 101
        if index:
            point_times.append(elapsed)
    sql, parameters = compile_snapshot_metric(
        source.definition, "volume", "sheet_0", MetricQuery(filters={"area": "zone-13"}), account_id="reader"
    )
    check, check_parameters = identity_check_sql(
        source.definition.bindings[0], "sheet_0", "reader", object_definition=source.definition.object_types["entry"]
    )
    return {
        "full_metric": _summary(metric_times),
        "full_object": _summary(point_times),
        "identity_sql": _sql_profile(source.path, check, check_parameters, expected=[], samples=samples),
        "aggregate_sql": _sql_profile(
            source.path, sql, parameters, expected=[(source.totals.get("zone-13"),)], samples=samples
        ),
        "point_sql": _sql_profile(
            source.path,
            "SELECT quantity FROM sheet_0 WHERE reader_scope=? AND record_key IN (?) LIMIT 2",
            ("reader", point),
            expected=[(point % 101,)],
            samples=samples,
        ),
    }


def _write_cost(source: RegisteredTable, *, samples: int) -> dict:
    timings = []
    with closing(sqlite3.connect(source.path)) as connection:
        for _ in range(samples):
            start = time.perf_counter()
            connection.executemany(
                "INSERT INTO sheet_0 VALUES (?, 'extra', 'active', 1, 'reader')",
                ((source.count + offset,) for offset in range(1, 5001)),
            )
            connection.rollback()
            timings.append((time.perf_counter() - start) * 1000)
    return _summary(timings) | {"rows_inserted_then_rolled_back": 5000}


def _logical_bytes(path: Path) -> int:
    with closing(sqlite3.connect(path)) as connection:
        return (
            connection.execute("PRAGMA page_count").fetchone()[0] * connection.execute("PRAGMA page_size").fetchone()[0]
        )


def measure(count: int, *, samples: int, csv_import: bool) -> dict:
    from app.rag.kg.enterprise_ontology import snapshots
    from app.rag.kg.enterprise_ontology.definition import OntologyDefinition
    from app.rag.kg.enterprise_ontology.versions import create_ontology, publish_version

    with registered_table(count, csv_import=csv_import) as source:
        before = _profile(source, samples=samples)
        before["insert_rollback"] = _write_cost(source, samples=samples)
        before["logical_bytes"] = _logical_bytes(source.path)
        build_times = []
        prepare = snapshots.prepare_table_indexes

        def prepare_timed(**kwargs):
            elapsed, result = _timed(lambda: prepare(**kwargs))
            build_times.append(elapsed)
            return result

        with patch.object(snapshots, "prepare_table_indexes", prepare_timed):
            elapsed, previews = _timed(
                lambda: snapshots.preview_bindings(
                    source.db, tenant_id=source.tenant_id, account_id="reader", definition=source.definition
                )
            )
        [preview] = previews
        assert not preview.issues
        source.definition.bindings[0].asset_revision = preview.asset_revision
        workspace = create_ontology(source.db, source.tenant_id, source.definition, account_id="reader")
        version = publish_version(
            source.db, workspace, expected_revision=1, account_id="reader", frozen_definition=source.definition
        )
        source.definition = OntologyDefinition.model_validate(version.definition)
        after = _profile(source, samples=samples)
        after["insert_rollback"] = _write_cost(source, samples=samples)
        after["logical_bytes"] = _logical_bytes(source.path)
        with closing(sqlite3.connect(source.path)) as connection:
            indexes = [row[0] for row in connection.execute("SELECT sql FROM sqlite_master WHERE type='index'")]
        return {
            "rows": count,
            "flow": "CSV import -> preflight -> freeze -> publish"
            if csv_import
            else "populated sheet -> preflight -> freeze -> publish",
            "preview_ms": round(elapsed, 3),
            "index_build_ms": [round(value, 3) for value in build_times],
            "indexes": indexes,
            "before": before,
            "after": after,
        }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=int, default=1_000_000)
    parser.add_argument("--samples", type=int, default=5)
    parser.add_argument("--csv-import", action="store_true")
    args = parser.parse_args()
    if args.rows < 1 or args.samples < 1:
        parser.error("--rows and --samples must be positive")
    # This documented config switch disables repository dotenv loading before any app import.
    os.environ["MIMIRQ_OPENAPI_EXPORT"] = "1"
    os.environ.setdefault("SECRET_KEY", "index-benchmark-only-signing-key-not-for-production")
    print(json.dumps(measure(args.rows, samples=args.samples, csv_import=args.csv_import), indent=2))


if __name__ == "__main__":
    main()
