"""Wave6 source-snapshot A/B probes. Profiles and allocation passes are untimed.

Use --baseline-root <audit>/before and --output <audit>/chunk-ab.json.
The chunk probe drives the real pipeline truncation caller, including statistics
and logging. It does not parse, embed or index, and asset_uniform is opt-in.
"""

import argparse
import asyncio
import cProfile
import hashlib
import json
import math
import os
import platform
import pstats
import re
import secrets
import statistics
import subprocess
import sys
import threading
import time
import tracemalloc
from collections import Counter
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from uuid import UUID, uuid4

ROOT = Path(__file__).resolve().parents[2]
CHUNK_SOURCE = Path("app/rag/ingestion/indexing/support/chunk_postprocess.py")
TENANT = UUID(int=1)
OTHER_TENANT = UUID(int=2)
DATASET = UUID(int=3)
ACTOR = "wave6-owner"
ENDPOINT = "/api/v1/documents/batch/metadata"
STAMP = datetime(2026, 1, 1, tzinfo=UTC)


@contextmanager
def isolated_database(container: str, port: int) -> Iterator[tuple[Any, dict[str, Any]]]:
    """Credentials remain in process memory; only this invocation's database is dropped."""
    from sqlalchemy import create_engine
    from sqlalchemy.engine import URL

    config = dict(item.split("=", 1) for item in json.loads(subprocess.check_output(
        ["docker", "inspect", container, "--format", "{{json .Config.Env}}"], text=True,
    )) if "=" in item)
    url = URL.create("postgresql+psycopg2", username=config["POSTGRES_USER"],
                     password=config["POSTGRES_PASSWORD"], host="127.0.0.1", port=port, database="postgres")
    name = "ragvia_wave6_" + uuid4().hex
    admin = create_engine(url, isolation_level="AUTOCOMMIT", connect_args={"connect_timeout": 5})
    engine = None
    cleanup = {"database": name, "created": False, "dropped": False, "remaining": None}
    try:
        with admin.connect() as connection:
            connection.exec_driver_sql(f'CREATE DATABASE "{name}"')
        cleanup["created"] = True
        engine = create_engine(url.set(database=name), pool_pre_ping=True)
        yield engine, cleanup
    finally:
        if engine is not None:
            engine.dispose()
        if cleanup["created"]:
            with admin.connect() as connection:
                connection.exec_driver_sql(f'DROP DATABASE "{name}"')
                cleanup["remaining"] = connection.exec_driver_sql(
                    "SELECT count(*) FROM pg_database WHERE datname = %s", (name,),
                ).scalar_one()
                cleanup["dropped"] = cleanup["remaining"] == 0
                assert cleanup["dropped"]
        admin.dispose()


def prepare_fixture(engine: Any) -> None:
    from sqlalchemy.orm import Session

    import app.models.registry  # noqa: F401
    from app.infrastructure.database.connection import Base
    from app.models.datasets.access import DatasetPermissionEnum
    from app.models.datasets.records import Dataset
    from app.models.documents.access import DocumentGroupPermission, DocumentPermission
    from app.models.documents.records import Document as DBDocument
    from app.models.identity.workspaces import TenantGroup, TenantGroupMember, TenantMember

    models = (TenantMember, TenantGroup, TenantGroupMember, Dataset, DBDocument,
              DocumentPermission, DocumentGroupPermission)
    Base.metadata.create_all(engine, tables=[model.__table__ for model in models])
    with Session(engine, autoflush=False) as db:
        for index, role in enumerate(("owner", "editor", "viewer")):
            db.add(TenantMember(id=UUID(int=20 + index), tenant_id=TENANT, user_id=f"wave6-{role}",
                                role=role, is_active=True, created_at=STAMP, updated_at=STAMP))
        db.add(Dataset(id=DATASET, tenant_id=TENANT, name="wave6-metadata", owner_id=ACTOR,
                       permission=DatasetPermissionEnum.ALL_TEAM_MEMBERS, created_at=STAMP, updated_at=STAMP))
        db.add(Dataset(id=UUID(int=4), tenant_id=OTHER_TENANT, name="wave6-foreign", owner_id=ACTOR,
                       permission=DatasetPermissionEnum.ONLY_ME, created_at=STAMP, updated_at=STAMP))
        db.flush()
        for index in range(100):
            db.add(DBDocument(id=UUID(int=1000 + index), tenant_id=TENANT, dataset_id=DATASET,
                              owner_id=ACTOR, filename=f"file-{index}.pdf", file_type="pdf", file_size=100000,
                              file_path=f"/wave6-not-opened/{index}.pdf", status="completed", chunk_count=20,
                              doc_metadata=initial_metadata(index), created_at=STAMP, updated_at=STAMP))
        db.add(DBDocument(id=UUID(int=900), tenant_id=OTHER_TENANT, dataset_id=UUID(int=4), owner_id=ACTOR,
                          filename="foreign.pdf", file_type="pdf", file_size=1, file_path="/wave6-foreign",
                          doc_metadata={"private": True}, created_at=STAMP, updated_at=STAMP))
        db.commit()


def initial_metadata(index: int) -> dict[str, Any]:
    return {"user": {"tags": ["existing"], "remove": "old"}, "pipeline": {"chunk_size": 800},
            "parser": {"page_count": 20, "fixture_index": index}}


@contextmanager
def api_client(engine: Any, actor: str = ACTOR):
    import httpx
    from fastapi import FastAPI
    from sqlalchemy.orm import Session

    from app.api.middleware.request_context import RequestContextMiddleware
    from app.api.v1.documents.batches import router
    from app.infrastructure.database.connection import get_db
    from app.infrastructure.security.jwt_tokens import create_access_token

    application = FastAPI()
    application.include_router(router, prefix="/api/v1/documents")
    application.add_middleware(RequestContextMiddleware)

    def request_session():
        with Session(engine, autoflush=False, expire_on_commit=False) as db:
            try:
                yield db
            except Exception:
                db.rollback()
                raise

    application.dependency_overrides[get_db] = request_session
    token, _ = create_access_token(actor, tenant_id=str(TENANT))
    headers = {"Authorization": f"Bearer {token}", "X-Tenant-ID": str(TENANT)}
    with asyncio.Runner() as runner:
        client = httpx.AsyncClient(transport=httpx.ASGITransport(app=application),
                                  base_url="http://asgi.local", trust_env=False)
        try:
            yield client, runner, headers
        finally:
            runner.run(client.aclose())


def batch_payload(size: int) -> dict[str, Any]:
    return {"document_ids": [str(UUID(int=1000 + index)) for index in range(size)],
            "patch": {"tags": [" New ", "new", "B"], "remove": None, "notes": " fixture note "}}


def reset_documents(engine: Any) -> None:
    from sqlalchemy import update

    from app.models.documents.records import Document as DBDocument

    with engine.begin() as connection:
        connection.execute(update(DBDocument).where(DBDocument.tenant_id == TENANT).values(
            doc_metadata={"user": {"tags": ["existing"], "remove": "old"}, "pipeline": {"chunk_size": 800}},
            updated_at=STAMP))


def read_documents(engine: Any) -> list[dict[str, Any]]:
    from sqlalchemy import select
    from sqlalchemy.orm import Session

    from app.models.documents.records import Document as DBDocument

    with Session(engine) as db:
        return [{column.key: getattr(row, column.key if column.key != "metadata" else "doc_metadata")
                 for column in row.__table__.columns} for row in db.scalars(select(DBDocument).order_by(DBDocument.id))]


def normalized_documents(engine: Any, before: list[dict[str, Any]], size: int) -> list[dict[str, Any]]:
    rows = read_documents(engine)
    originals = {row["id"]: row for row in before}
    for row in rows:
        original = originals[row["id"]]
        if row["tenant_id"] == TENANT and row["id"] in {UUID(int=1000 + index) for index in range(size)}:
            assert row["metadata"]["user"] == {"tags": ["New", "B"], "notes": "fixture note"}
            assert {key: value for key, value in row["metadata"].items() if key != "user"} == {
                key: value for key, value in original["metadata"].items() if key != "user"}
            assert row["updated_at"] > STAMP and row["updated_at"].tzinfo is not None
            assert all(row[key] == original[key] for key in row if key not in {"metadata", "updated_at"})
            row["updated_at"] = "updated during request"
        else:
            assert row == original
    return rows


@contextmanager
def dbapi_counts() -> Iterator[dict[str, Any]]:
    """Separate driver proof counts FETCH/CLOSE too; buffered fetches are local."""
    from psycopg2.extensions import TRANSACTION_STATUS_IDLE, connection, cursor

    calls: Counter[str] = Counter()
    result: dict[str, Any] = {}

    def observe(_frame, event, function):
        if event != "c_call":
            return
        owner = getattr(function, "__self__", None)
        operation = function.__name__
        if isinstance(owner, cursor) and operation in {
                "execute", "executemany", "fetchone", "fetchmany", "fetchall", "close"}:
            if operation != "close" or not owner.closed:
                calls[f"cursor.{operation}:{'named' if owner.name else 'buffered'}"] += 1
        elif isinstance(owner, connection) and operation in {"commit", "rollback"}:
            kind = "active" if owner.get_transaction_status() != TRANSACTION_STATUS_IDLE else "idle"
            calls[f"connection.{operation}:{kind}"] += 1

    previous, thread_previous = sys.getprofile(), threading.getprofile()
    sys.setprofile(observe)
    threading.setprofile(observe)
    try:
        yield result
    finally:
        sys.setprofile(previous)
        threading.setprofile(thread_previous)
        result["calls"] = dict(calls)
        result["explicit_server_requests_lower_bound"] = sum(value for key, value in calls.items() if key in {
            "cursor.execute:buffered", "cursor.execute:named", "cursor.executemany:buffered",
            "cursor.executemany:named", "cursor.fetchone:named", "cursor.fetchmany:named",
            "cursor.fetchall:named", "cursor.close:named", "connection.commit:active", "connection.rollback:active"})
        result["excludes"] = "Implicit BEGIN, network packets, retransmissions; buffered fetches are local"


@contextmanager
def sql_counts(engine: Any) -> Iterator[dict[str, Any]]:
    from sqlalchemy import event

    statements: Counter[str] = Counter()
    rows: Counter[str] = Counter()
    result: dict[str, Any] = {}

    def after_sql(_connection, cursor, statement, _parameters, _context, _many):
        operation = statement.split(None, 1)[0].upper()
        statements[operation] += 1
        rows[operation] += max(0, cursor.rowcount)

    event.listen(engine, "after_cursor_execute", after_sql)
    try:
        yield result
    finally:
        event.remove(engine, "after_cursor_execute", after_sql)
        result.update(statements=dict(statements), rows=dict(rows))


def database_preflight(args: argparse.Namespace) -> None:
    sys.path.insert(0, str(args.source_root))
    import app  # noqa: F401

    report: dict[str, Any] = {"source_root": str(args.source_root), "cases": {}}
    cleanup: dict[str, Any] = {}
    try:
        with isolated_database(args.container, args.port) as (engine, cleanup):
            prepare_fixture(engine)
            with api_client(engine) as (client, runner, headers):
                for size in (1, 10, 100):
                    reset_documents(engine)
                    before = read_documents(engine)
                    def run():
                        return runner.run(client.post(ENDPOINT, json=batch_payload(size), headers=headers))
                    with sql_counts(engine) as counts:
                        response, timing = measure(run, 1)
                    assert response.status_code == 200 and response.json() == {
                        "updated": size, "not_found": [], "denied": []}
                    normalized_documents(engine, before, size)
                    reset_documents(engine)
                    with dbapi_counts() as driver:
                        assert run().status_code == 200
                    reset_documents(engine)
                    profiler = cProfile.Profile()
                    profiler.runcall(run)
                    with args.output.with_name(f"batch-preflight-{size}.txt").open("w", encoding="utf-8") as stream:
                        pstats.Stats(profiler, stream=stream).strip_dirs().sort_stats("cumulative").print_stats(65)
                    reset_documents(engine)
                    tracemalloc.start()
                    assert run().status_code == 200
                    _, peak = tracemalloc.get_traced_memory()
                    tracemalloc.stop()
                    report["cases"][str(size)] = {**timing, **counts, "driver": driver, "peak_python_bytes": peak,
                                                   "response": response.json(), "errors": 0}
            report["mid_batch_revocation"] = mid_batch_revocation(engine)
    finally:
        report["cleanup"] = cleanup
        args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


def mid_batch_revocation(engine: Any) -> dict[str, Any]:
    """Show why sharing one authorization decision would change existing behavior."""
    from unittest.mock import patch

    from sqlalchemy import update

    from app.models.identity.workspaces import TenantMember
    from app.services.documents import access

    reset_documents(engine)
    before = read_documents(engine)
    checked: list[UUID] = []
    authorize = access.assert_document_writable_for_lifecycle

    def revoke_after_first(db, *, tenant_id, account_id, document):
        authorize(db, tenant_id=tenant_id, account_id=account_id, document=document)
        checked.append(document.id)
        if len(checked) == 1:
            with engine.begin() as connection:
                connection.execute(update(TenantMember).where(
                    TenantMember.tenant_id == tenant_id, TenantMember.user_id == account_id).values(is_active=False))

    try:
        with api_client(engine) as (client, runner, headers), patch.object(
                access, "assert_document_writable_for_lifecycle", side_effect=revoke_after_first):
            response = runner.run(client.post(ENDPOINT, json=batch_payload(10), headers=headers))
        assert response.status_code == 200
        body = response.json()
        assert body["updated"] == 1 and body["not_found"] == []
        assert len(body["denied"]) == 9 and str(checked[0]) not in body["denied"]
        after = read_documents(engine)
        changed = [row["id"] for row, old in zip(after, before, strict=True) if row != old]
        assert changed == checked
        return {"response": body, "revoked_after_document": str(checked[0]),
                "committed_changed_ids": [str(value) for value in changed],
                "policy": "Current READ COMMITTED checks observe membership revocation before later items"}
    finally:
        with engine.begin() as connection:
            connection.execute(update(TenantMember).where(
                TenantMember.tenant_id == TENANT, TenantMember.user_id == ACTOR).values(is_active=True))


def postprocess_worker(args: argparse.Namespace) -> None:
    """Exercise filtering, sidecar routing, truncation and the real metadata commit."""
    sys.path.insert(0, str(args.source_root))
    from unittest.mock import patch

    from langchain_core.documents import Document
    from sqlalchemy import create_engine
    from sqlalchemy.engine import make_url
    from sqlalchemy.orm import Session

    import app.models.registry  # noqa: F401
    from app.infrastructure.config import settings
    from app.models.documents.records import Document as DBDocument
    from app.rag.ingestion import pipeline
    from app.services.pipelines.config import build_indexing_options, resolve_pipeline_effective

    database = make_url(os.environ["DATABASE_URL"]).database
    assert database is not None and re.fullmatch(r"ragvia_wave6_[0-9a-f]{32}", database)
    assert settings.AUTH_MODE == "jwt" and not settings.LOCAL_DEV_TENANT_BOOTSTRAP_ENABLED
    assert Path(pipeline.__file__).resolve().is_relative_to(args.source_root.resolve())
    engine = create_engine(os.environ["DATABASE_URL"], pool_pre_ping=settings.DB_POOL_PRE_PING,
                           pool_size=settings.DB_POOL_SIZE, max_overflow=settings.DB_MAX_OVERFLOW,
                           pool_timeout=settings.DB_POOL_TIMEOUT_SEC, pool_recycle=settings.DB_POOL_RECYCLE_SEC)
    report: dict[str, Any] = {"cases": [], "source_root": str(args.source_root),
                              "sha256": hashlib.sha256((args.source_root / CHUNK_SOURCE).read_bytes()).hexdigest()}
    try:
        effective = resolve_pipeline_effective()
        assert not effective.near_dedup_enabled and not settings.CHUNK_DEDUP_ENABLED
        prepared = pipeline.PreparedProcessDocumentState(
            file_path=Path("/wave6-not-opened.pdf"), dataset_id=str(DATASET), document_img_ids=set(),
            artifact_dirs=set(), pipeline_effective=effective, index_options=build_indexing_options(effective),
            governance_kwargs={},
        )
        for case in (row for row in chunk_cases() if row["name"] in {
                "assets_12000", "mixed_12000", "mixed_100", "head", "disabled"}):
            chunks = [Document(page_content=f"Chunk {index:05d}. " + "Document content. " * 5,
                               metadata={"page_index": index + 1, "image_id": str(index)}
                               if case["shape"] == "assets" or index % 7 == 3 else {"page_index": index + 1},
                               id=str(index)) for index in range(case["size"])]
            snapshot = digest([chunk.model_dump() for chunk in chunks])
            reset_documents(engine)
            before = read_documents(engine)
            with Session(engine, autoflush=False, expire_on_commit=False) as db, patch.object(
                    settings, "MAX_CHUNKS_PER_DOCUMENT", case["budget"]), patch.object(
                    settings, "MAX_CHUNKS_PER_DOCUMENT_STRATEGY", case["strategy"]):
                document = db.get(DBDocument, UUID(int=1000))

                def run():
                    return pipeline._apply_common_chunk_postprocess(
                        db=db, db_document=document, tenant_id=TENANT, document_id=document.id,
                        prepared_state=prepared, chunks=chunks, pipeline_effective=effective,
                        add_stage_duration=lambda *_args: None, table_sidecar_tables_imported=0,
                        table_sidecar_routing_audit=None, merge_small_min_chars=0,
                        merge_small_before=len(chunks), merge_small_after=len(chunks), merge_small_reduced=0,
                    )

                with sql_counts(engine) as counts:
                    result, timing = measure(run, 1)
                selected = result["chunks"]
                assert len(selected) == (len(chunks) if case["budget"] <= 0 else case["budget"])
                assert all(chunk is chunks[int(chunk.id)] for chunk in selected)
                assert digest([chunk.model_dump() for chunk in chunks]) == snapshot
                stored = read_documents(engine)
                for row, old in zip(stored, before, strict=True):
                    if row["id"] == document.id and case["budget"] > 0:
                        stats = row["metadata"]["chunk_postprocess"]
                        assert stats["truncated_from"] == len(chunks) and stats["truncated_to"] == len(selected)
                        assert stats["max_chunks_strategy"] == case["strategy"]
                        assert row["updated_at"] > STAMP
                        assert all(row[key] == old[key] for key in row if key not in {"metadata", "updated_at"})
                        assert {key: value for key, value in row["metadata"].items() if key != "chunk_postprocess"} == old[
                            "metadata"]
                        row["updated_at"] = "updated during postprocess"
                    else:
                        assert row == old
                output_digest = digest({"chunks": [chunk.model_dump() for chunk in selected],
                                        "audit": result["table_sidecar_routing_audit"], "stored": stored})
                # Independent driver/profile/allocation passes, never mixed with timings.
                def prepare_pass():
                    db.rollback()
                    reset_documents(engine)
                    db.refresh(document)

                prepare_pass()
                with dbapi_counts() as driver:
                    run()
                prepare_pass()
                profiler = cProfile.Profile()
                profiler.runcall(run)
                profile_path = args.output.with_name(args.output.stem + "-" + case["name"] + "-profile.txt")
                with profile_path.open("w", encoding="utf-8") as stream:
                    pstats.Stats(profiler, stream=stream).strip_dirs().sort_stats("cumulative").print_stats(40)
                prepare_pass()
                tracemalloc.start()
                run()
                _, peak = tracemalloc.get_traced_memory()
                tracemalloc.stop()
                report["cases"].append({"name": case["name"], **timing, "sql": counts, "driver": driver,
                                        "peak_python_bytes": peak, "output_sha256": output_digest,
                                        "selected": len(selected), "successes": 1, "errors": 0})
    finally:
        engine.dispose()
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")


def compare_postprocess(args: argparse.Namespace) -> None:
    sys.path.insert(0, str(ROOT))
    report: dict[str, Any] = {"raw": [], "summary": {}, "pairs": args.pairs,
                              "scope": "common chunk postprocess including PostgreSQL metadata persistence"}
    cleanup: dict[str, Any] = {}
    try:
        with isolated_database(args.container, args.port) as (engine, cleanup):
            prepare_fixture(engine)
            for pair in range(args.pairs):
                for side, source in (("before", args.baseline_root), ("after", ROOT)):
                    output = args.output.with_name(f"postprocess-{side}-{pair}.json")
                    env = dict(os.environ, DATABASE_URL=engine.url.render_as_string(hide_password=False))
                    command = [sys.executable, str(Path(__file__).resolve()), "--worker", "postprocess",
                               "--source-root", str(source), "--output", str(output)]
                    with output.with_suffix(".log").open("w", encoding="utf-8") as log:
                        subprocess.run(command, env=env, cwd=ROOT, stdout=log, stderr=log, check=True)
                    report["raw"].append({"side": side, "pair": pair, **json.loads(output.read_text(encoding="utf-8"))})
            for name in (row["name"] for row in report["raw"][0]["cases"]):
                groups = {side: [next(row for row in run["cases"] if row["name"] == name)
                                 for run in report["raw"] if run["side"] == side] for side in ("before", "after")}
                assert len({row["output_sha256"] for rows in groups.values() for row in rows}) == 1, name
                report["summary"][name] = {side: {"wall_ms": summarize(rows),
                                                  "cpu_ms": summarize(rows, "process_cpu_ms")}
                                            for side, rows in groups.items()}
    finally:
        report["cleanup"] = cleanup
        args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report["summary"], indent=2))


def digest(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False, default=str).encode()).hexdigest()


def chunk_cases() -> list[dict[str, Any]]:
    cases = []
    for size in (1, 10, 100, 1000, 12000):
        for shape in ("assets", "mixed"):
            cases.append({"name": f"{shape}_{size}", "size": size, "shape": shape,
                          "budget": max(1, size // 3), "strategy": "asset_uniform"})
    for name, budget, strategy, shape in (
        ("disabled", 0, "asset_uniform", "assets"),
        ("head", 4000, "head", "assets"),
        ("record_bypass", 4000, "asset_uniform", "records"),
        ("prose", 4000, "asset_uniform", "prose"),
    ):
        cases.append({"name": name, "size": 12000, "shape": shape, "budget": budget, "strategy": strategy})
    return cases


def chunk_probe(case: dict[str, Any]) -> tuple[Callable[[], Any], Callable[[Any], Any]]:
    from langchain_core.documents import Document

    from app.rag.ingestion import pipeline

    chunks = []
    for index in range(case["size"]):
        metadata = {"page_index": index + 1, "start_char": 0, "end_char": 80}
        if case["shape"] == "assets" or (case["shape"] == "mixed" and index % 7 == 3):
            metadata["image_id"] = str(index)
        if case["shape"] == "records":
            metadata["_record_identity"] = {"key": f"record-{index}"}
        chunks.append(Document(page_content=f"Chunk {index:05d}. " + "Document content. " * 5,
                               metadata=metadata, id=str(index)))
    original = digest([row.model_dump() for row in chunks])

    def run():
        return pipeline._truncate_chunks_for_document(
            chunks, document_id=UUID(int=1), max_chunks_per_document=case["budget"],
            truncation_strategy=case["strategy"],
        )

    def check(result):
        selected, stats = result
        indices = [int(row.id) for row in selected]
        assert indices == sorted(set(indices))
        assert all(row is chunks[index] for index, row in zip(indices, selected, strict=True))
        assert digest([row.model_dump() for row in chunks]) == original
        bypass = case["budget"] <= 0 or case["size"] <= case["budget"] or case["shape"] == "records"
        assert (selected is chunks) == bypass
        assert len(selected) == (len(chunks) if bypass else case["budget"])
        if selected:
            assert indices[0] == 0
        if not bypass:
            assert stats["truncated_from"] == len(chunks)
            assert stats["truncated_dropped"] == len(chunks) - len(selected)
            assert stats["truncated_to"] == len(selected)
        return {"chunks": [row.model_dump() for row in selected], "statistics": stats,
                "same_list": selected is chunks, "same_objects": True, "input_unchanged": True}

    return run, check


def measure(run: Callable[[], Any], repeats: int) -> tuple[Any, dict[str, float]]:
    start_cpu = time.process_time()
    start = time.perf_counter()
    result = None
    for _ in range(repeats):
        result = run()
    elapsed = time.perf_counter() - start
    cpu = time.process_time() - start_cpu
    return result, {"elapsed_ms": elapsed * 1000 / repeats, "process_cpu_ms": cpu * 1000 / repeats}


def chunk_worker(source_root: Path, output: Path) -> None:
    sys.path.insert(0, str(source_root))
    # Credentials come from local Settings, never the report. No external calls.
    import app  # noqa: F401
    from app.infrastructure.config import settings

    report = {"source_root": str(source_root), "sha256": hashlib.sha256(
        (source_root / CHUNK_SOURCE).read_bytes()).hexdigest(), "cases": [],
        "flags": {name: getattr(settings, name) for name in (
            "MAX_CHUNKS_PER_DOCUMENT", "MAX_CHUNKS_PER_DOCUMENT_STRATEGY", "CHUNK_MIN_CHARS", "CHUNK_DEDUP_ENABLED")}}
    for case in chunk_cases():
        run, check = chunk_probe(case)
        expected = check(run())
        repeats = 2 if case["size"] >= 12000 and case["shape"] == "assets" else 20
        result, timing = measure(run, repeats)
        assert check(result) == expected
        report["cases"].append({**case, **timing, "repeats": repeats, "successes": repeats, "errors": 0,
                                "output_sha256": digest(expected), "selected": len(result[0]),
                                "sql_statements": 0, "driver_requests": 0})
    output.write_text(json.dumps(report, indent=2), encoding="utf-8")


def chunk_diagnostics(source_root: Path, directory: Path) -> dict[str, Any]:
    sys.path.insert(0, str(source_root))
    import app  # noqa: F401

    directory.mkdir(parents=True, exist_ok=True)
    report = {}
    for case in (row for row in chunk_cases() if row["name"] in {"assets_12000", "mixed_12000", "head", "disabled"}):
        run, check = chunk_probe(case)
        profiler = cProfile.Profile()
        result = profiler.runcall(run)
        check(result)
        profiler.dump_stats(str(directory / (case["name"] + ".prof")))
        with (directory / (case["name"] + ".txt")).open("w", encoding="utf-8") as stream:
            pstats.Stats(profiler, stream=stream).strip_dirs().sort_stats("cumulative").print_stats(35)
        tracemalloc.start()
        result = run()
        current, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        check(result)
        report[case["name"]] = {"peak_python_bytes": peak, "retained_python_bytes": current}
    return report


def chunk_stack_samples(source_root: Path, output: Path) -> None:
    sys.path.insert(0, str(source_root))
    sys.path.insert(1, str(ROOT))
    from scripts.perf.pstack_wave5_bench import StackSampler

    report = {"source_root": str(source_root), "cases": {}}
    for case in (row for row in chunk_cases() if row["name"] in {"assets_12000", "mixed_12000", "head", "disabled"}):
        run, check = chunk_probe(case)
        with StackSampler() as sampler:
            result, _timing = measure(run, 5)
        normalized = check(result)
        report["cases"][case["name"]] = {"successes": 5, "errors": 0, "output_sha256": digest(normalized),
                                           "samples": dict(sampler.samples)}
    output.write_text(json.dumps(report, indent=2), encoding="utf-8")


def summarize(samples: list[dict[str, Any]], key: str = "elapsed_ms") -> dict[str, Any]:
    values = sorted(sample[key] for sample in samples)
    return {"n": len(values), "p50": statistics.median(values),
            "p95": values[math.ceil(0.95 * len(values)) - 1], "min": min(values), "max": max(values)}


def compare_chunks(args: argparse.Namespace) -> None:
    directory = args.output.parent
    directory.mkdir(parents=True, exist_ok=True)
    roots = {"before": args.baseline_root.resolve(), "after": ROOT}
    report = {"python": sys.version, "platform": platform.platform(), "cpu_count": os.cpu_count(),
              "pairs": args.pairs, "scope": "pipeline._truncate_chunks_for_document, not complete ingestion",
              "raw": [], "summary": {}, "diagnostics": {}}
    for pair in range(args.pairs):
        for side, source in roots.items():
            output = directory / f"chunk-{side}-{pair}.json"
            command = [sys.executable, str(Path(__file__).resolve()), "--worker", "chunks",
                       "--source-root", str(source), "--output", str(output)]
            with (directory / f"chunk-{side}-{pair}.log").open("w", encoding="utf-8") as log:
                subprocess.run(command, cwd=ROOT, stdout=log, stderr=log, check=True)
            report["raw"].append({"pair": pair, "side": side, **json.loads(output.read_text(encoding="utf-8"))})
    for case in chunk_cases():
        grouped = {side: [next(row for row in run["cases"] if row["name"] == case["name"])
                          for run in report["raw"] if run["side"] == side] for side in roots}
        assert len({row["output_sha256"] for rows in grouped.values() for row in rows}) == 1, case["name"]
        report["summary"][case["name"]] = {
            side: {"wall_ms": summarize(rows), "cpu_ms": summarize(rows, "process_cpu_ms")}
            for side, rows in grouped.items()}
    for side, source in roots.items():
        output = directory / f"chunk-{side}-allocations.json"
        command = [sys.executable, str(Path(__file__).resolve()), "--worker", "diagnostics",
                   "--source-root", str(source), "--output", str(output)]
        with (directory / f"chunk-{side}-diagnostics.log").open("w", encoding="utf-8") as log:
            subprocess.run(command, cwd=ROOT, stdout=log, stderr=log, check=True)
        report["diagnostics"][side] = json.loads(output.read_text(encoding="utf-8"))
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report["summary"], indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline-root", type=Path)
    parser.add_argument("--source-root", type=Path, default=ROOT)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--pairs", type=int, default=5)
    parser.add_argument("--mode", choices=("chunks", "postprocess"), default="chunks")
    parser.add_argument("--worker", choices=("chunks", "diagnostics", "stacks", "batch-preflight", "postprocess"))
    parser.add_argument("--container", default="ragvia-local-preview-postgres-recovery")
    parser.add_argument("--port", type=int, default=55590)
    args = parser.parse_args()
    os.environ.setdefault("SECRET_KEY", secrets.token_urlsafe(48))
    os.environ["MIMIRQ_OPENAPI_EXPORT"] = "1"
    os.environ["AUTH_MODE"] = "jwt"
    os.environ["LOCAL_DEV_TENANT_BOOTSTRAP_ENABLED"] = "false"
    if args.worker == "chunks":
        chunk_worker(args.source_root, args.output)
    elif args.worker == "diagnostics":
        result = chunk_diagnostics(args.source_root, args.output.parent / (args.output.stem + "-profiles"))
        args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    elif args.worker == "batch-preflight":
        database_preflight(args)
    elif args.worker == "stacks":
        chunk_stack_samples(args.source_root, args.output)
    elif args.worker == "postprocess":
        postprocess_worker(args)
    elif args.mode == "postprocess":
        assert args.baseline_root is not None
        compare_postprocess(args)
    else:
        assert args.baseline_root is not None
        compare_chunks(args)


if __name__ == "__main__":
    main()
