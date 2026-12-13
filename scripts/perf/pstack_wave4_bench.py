"""Wave 4 source-snapshot A/B probe; offline by default, isolated Docker with --stack.

Example: .venv/Scripts/python.exe -X utf8 scripts/perf/pstack_wave4_bench.py
  --baseline <pre-edit-source-root> --stack --profile --output <temporary-report.json>

Imports/setup, validation, hashing, cleanup, and the separate instrumented profile
pass are excluded from timings. No application lifespan or external models run.
The Docker fixture from Wave 2 owns and verifies all database/key/collection cleanup.
"""

import argparse
import asyncio
import cProfile
import gc
import importlib.util
import io
import json
import math
import os
import platform
import pstats
import statistics
import subprocess
import sys
import tempfile
import threading
import time
from collections import Counter
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from uuid import UUID

ROOT = Path(__file__).resolve().parents[2]


def fixture_id(value: int) -> UUID:
    # A nonnumeric prefix avoids SQLite UUID column numeric affinity (e.g. 004e2).
    return UUID(f"a0000000-0000-0000-0000-{value:012x}")


TENANT, OTHER_TENANT = fixture_id(1), fixture_id(2)
DATASET, OTHER_DATASET = fixture_id(10), fixture_id(11)
ONTOLOGY, VERSION = fixture_id(20), fixture_id(21)
SOURCE, TARGET, OTHER_ENTITY = fixture_id(30), fixture_id(31), fixture_id(32)
ACTOR = "wave4-reader"


def prepare_database(engine, *, documents: int = 256, graph_rows: int = 20000) -> dict[str, Any]:
    """Real mappings/constraints on disposable tables; only SQLite JSONB is adapted."""
    from sqlalchemy import JSON, MetaData, insert
    from sqlalchemy.dialects.postgresql import JSONB
    from sqlalchemy.orm import Session

    import app.models.registry  # noqa: F401
    from app.models.datasets.access import DatasetGroupPermission, DatasetPermission
    from app.models.datasets.records import Dataset
    from app.models.documents.access import DocumentGroupPermission, DocumentPermission
    from app.models.documents.records import Document, DocumentChunk
    from app.models.identity.workspaces import Tenant, TenantGroupMember, TenantMember
    from app.models.knowledge_graph.enterprise_ontology import (
        EnterpriseOntology,
        EnterpriseOntologyDataset,
        EnterpriseOntologyDocument,
        EnterpriseOntologyVersion,
    )
    from app.models.knowledge_graph.entities import KgEntity, KgEventEntity, KgRelation, KgSourceEvent
    from app.rag.kg.enterprise_ontology.preview import ChunkPreview, chunk_source_hash

    metadata = MetaData()

    def copy_table(table) -> None:
        if table.name in metadata.tables:
            return
        table.to_metadata(metadata)
        for foreign_key in table.foreign_keys:
            copy_table(foreign_key.column.table)

    for model in (Dataset, Document, DocumentChunk, Tenant, TenantMember, TenantGroupMember,
                  DatasetPermission, DatasetGroupPermission, DocumentPermission, DocumentGroupPermission,
                  EnterpriseOntology, EnterpriseOntologyVersion, EnterpriseOntologyDataset, EnterpriseOntologyDocument,
                  KgEntity, KgSourceEvent, KgEventEntity, KgRelation):
        copy_table(model.__table__)
    if engine.dialect.name == "sqlite":
        for table in metadata.tables.values():
            for column in table.c:
                if isinstance(column.type, JSONB):
                    column.type = JSON()
    metadata.create_all(engine)
    at = datetime(2026, 12, 1, tzinfo=UTC)
    docs, chunks, evidence = [], [], []
    for index in range(documents):
        document_id = fixture_id(1000 + index)
        pipeline = "v1" if index % 4 < 2 else "legacy"
        docs.append({"id": document_id, "tenant_id": TENANT, "dataset_id": DATASET,
                     "filename": f"document-{index:04}.md", "file_type": "md", "file_size": 4096,
                     "file_path": f"fixture/{index}.md", "status": "completed",
                     "publication_status": "published", "owner_id": ACTOR, "access_mode": "inherit",
                     "doc_metadata": {"active_pipeline_hash": pipeline} if pipeline != "legacy" else {},
                     "created_at": at, "updated_at": at})
        previews = []
        for offset in range(9):
            chunk_id = fixture_id(100000 + index * 16 + offset)
            stored_pipeline = pipeline if offset < 5 else "historical"
            chunks.append({"id": chunk_id, "tenant_id": TENANT, "document_id": document_id,
                           "chunk_index": offset, "content": f"source {index} chunk {offset}",
                           "page_number": offset + 1,
                           "disabled_at": at if offset == 4 else None,
                           "doc_metadata": {} if stored_pipeline == "legacy" else {"pipeline_hash": stored_pipeline}})
            if offset < (4 if index % 2 == 0 else 3):
                preview = ChunkPreview(
                    document_id=document_id,
                    chunk_id=chunk_id,
                    page=offset + 1,
                    source_hash=chunk_source_hash(DocumentChunk(**chunks[-1])),
                )
                previews.append(preview.model_dump(mode="json"))
        evidence.append({"tenant_id": TENANT, "dataset_id": DATASET, "version_id": VERSION,
                         "document_id": document_id, "pipeline_hash": pipeline, "chunks": previews})
    with Session(engine) as db:
        db.execute(insert(Tenant), [{"id": TENANT, "name": "wave4"}, {"id": OTHER_TENANT, "name": "foreign"}])
        db.execute(insert(TenantMember), [{"tenant_id": TENANT, "user_id": ACTOR, "role": "member"}])
        db.execute(insert(Dataset), [{"id": DATASET, "tenant_id": TENANT, "name": "evidence", "owner_id": "owner"},
                                     {"id": OTHER_DATASET, "tenant_id": OTHER_TENANT, "name": "foreign"}])
        db.execute(insert(EnterpriseOntology), [{"id": ONTOLOGY, "tenant_id": TENANT, "code": "fixture",
                                               "draft": {}, "created_by": ACTOR}])
        db.execute(insert(EnterpriseOntologyVersion), [{"id": VERSION, "ontology_id": ONTOLOGY, "number": 1,
                                                      "draft_revision": 1, "definition": {}, "created_by": ACTOR}])
        db.execute(insert(EnterpriseOntologyDataset), [{"dataset_id": DATASET, "tenant_id": TENANT,
                                                      "version_id": VERSION, "updated_by": ACTOR, "updated_at": at}])
        db.execute(insert(Document), docs)
        db.execute(insert(DocumentChunk), chunks)
        db.execute(insert(EnterpriseOntologyDocument), evidence)
        db.execute(insert(KgEntity), [{"id": entity, "tenant_id": tenant, "name": str(entity),
                                       "normalized_name": str(entity), "type": "fixture"}
                                      for entity, tenant in ((SOURCE, TENANT), (TARGET, TENANT),
                                                             (OTHER_ENTITY, OTHER_TENANT))])
        db.execute(insert(KgSourceEvent), [{"id": fixture_id(40), "tenant_id": TENANT,
                                            "title": "fixture", "summary": "fixture", "content": "fixture"}])
        db.execute(insert(KgRelation), [{"id": fixture_id(200000 + index),
                                         "tenant_id": TENANT if index < graph_rows - 1 else OTHER_TENANT,
                                         "subject_entity_id": TARGET, "object_entity_id": TARGET,
                                         "predicate": "related", "references": {"source": "fixture"}}
                                        for index in range(graph_rows)])
        db.execute(insert(KgEventEntity), [{"id": fixture_id(300000 + index), "event_id": fixture_id(40),
                                           "entity_id": TARGET} for index in range(graph_rows)])
        db.commit()
    if engine.dialect.name == "postgresql":
        install_read_indexes(engine, Path(app.__file__).resolve().parents[1])
        with engine.begin() as connection:
            connection.exec_driver_sql("ANALYZE")
    return {"documents": documents, "graph_rows": graph_rows,
            "relation_ids": {str(fixture_id(200000 + index)) for index in range(8)} |
                            {str(fixture_id(200000 + graph_rows - 1))},
            "assoc_ids": {str(fixture_id(300000 + index)) for index in range(8)}}


def install_read_indexes(engine, source_root: Path) -> None:
    """Both sides retain the real Wave 2 migration, including its composite index."""
    from alembic.migration import MigrationContext
    from alembic.operations import Operations

    path = source_root / "alembic/versions/0035_retrieval_read_indexes.py"
    spec = importlib.util.spec_from_file_location("wave4_read_indexes", path)
    migration = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(migration)
    with engine.connect() as connection:
        connection.exec_driver_sql("CREATE EXTENSION IF NOT EXISTS pg_trgm")
        connection.commit()
        context = MigrationContext.configure(connection)
        with Operations.context(context), context.begin_transaction():
            migration.upgrade()


class SQLCounter:
    def __init__(self) -> None:
        self.counts: Counter[str] = Counter()
        self.lock = threading.Lock()
        self.capture = False
        self.statements: dict[str, tuple[str, Any]] = {}

    def before_sql(self, _connection, _cursor, statement, parameters, _context, _many) -> None:
        with self.lock:
            self.counts[statement.split(None, 1)[0].upper()] += 1
            if self.capture and statement.startswith("SELECT"):
                self.statements.setdefault(statement, (statement, parameters))


class StackSampler:
    """Read code/line fields only; avoid linecache I/O and keep cProfile separate."""

    def __init__(self) -> None:
        self.stopped = threading.Event()
        self.leaves: Counter[str] = Counter()
        self.folded: Counter[str] = Counter()
        self.thread = threading.Thread(target=self.sample, name="wave4-pstack", daemon=True)

    def sample(self):
        while not self.stopped.wait(0.002):
            for thread_id, frame in sys._current_frames().items():
                if thread_id == threading.get_ident():
                    continue
                names = []
                while frame is not None:
                    names.append(f"{frame.f_code.co_filename}:{frame.f_lineno}:{frame.f_code.co_name}")
                    frame = frame.f_back
                if any("/app/" in name.replace("\\", "/") for name in names):
                    self.leaves[names[0]] += 1
                    self.folded[";".join(reversed(names))] += 1

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *_args):
        self.stopped.set()
        self.thread.join()


def database_cases(engine, fixture):
    from sqlalchemy import func, select
    from sqlalchemy.orm import Session

    from app.api.v1.knowledge_graph.routes_support import undo
    from app.models.knowledge_graph.entities import KgEventEntity, KgRelation
    from app.rag.kg.enterprise_ontology import documents

    @contextmanager
    def coverage():
        with Session(engine) as db:
            def check(result):
                assert result == (fixture["documents"], (fixture["documents"] + 1) // 2)
                return result
            yield lambda: documents.dataset_evidence_coverage(
                db, tenant_id=TENANT, dataset_id=DATASET, version_id=VERSION), check

    @contextmanager
    def unprepared():
        with Session(engine) as db:
            def check(result):
                pending, prepared = result
                expected = [fixture_id(1000 + index) for index in range(1, fixture["documents"], 2)]
                assert prepared == (fixture["documents"] + 1) // 2
                assert [doc.id for doc, _, _ in pending] == expected
                assert all(len(chunks) == 4 for _, _, chunks in pending)
                return {"prepared": prepared,
                        "pending": [(doc.id, doc.filename, doc.doc_metadata, pipeline,
                                     [(chunk.id, chunk.chunk_index, chunk.content, chunk.doc_metadata)
                                      for chunk in chunks]) for doc, pipeline, chunks in pending]}
            yield lambda: documents.list_unprepared_dataset_documents(
                db, tenant_id=TENANT, dataset_id=DATASET, version_id=VERSION, account_id=ACTOR), check

    @contextmanager
    def undo_edges():
        with Session(engine) as db:
            def run():
                restored = undo._restore_updated_assocs(db, KgEventEntity, entity_id=SOURCE,
                                                        assoc_ids=fixture["assoc_ids"])
                restored_relations = undo._restore_updated_relations(
                    db, KgRelation, tenant_id=TENANT, source_id=SOURCE, target_id=TARGET,
                    relation_ids=fixture["relation_ids"])
                db.flush()
                return restored, restored_relations

            def check(result):
                assert result == (8, 8)
                assert db.scalar(select(func.count()).select_from(KgEventEntity)
                                 .where(KgEventEntity.entity_id == SOURCE)) == 8
                assert db.scalar(select(func.count()).select_from(KgRelation)
                                 .where(KgRelation.subject_entity_id == SOURCE,
                                        KgRelation.object_entity_id == SOURCE,
                                        KgRelation.tenant_id == TENANT)) == 8
                rows = list(db.execute(select(KgRelation.id, KgRelation.tenant_id,
                                              KgRelation.subject_entity_id, KgRelation.object_entity_id)
                                       .where(KgRelation.id.in_([UUID(value) for value in fixture["relation_ids"]]))))
                assert all(row[2:] == (TARGET, TARGET) for row in rows if row[1] == OTHER_TENANT)
                return result, sorted([tuple(row) for row in rows])
            yield run, check

    return {"ontology_coverage": coverage, "ontology_prepare_listing": unprepared, "kg_undo": undo_edges}


@contextmanager
def ontology_status_case(engine, fixture):
    """Actual GET route, JWT verification, membership, dataset ACL, and serialization."""
    import httpx
    from fastapi import FastAPI
    from sqlalchemy.orm import Session

    from app.api.v1.knowledge_graph.enterprise_ontology import router
    from app.infrastructure.database.connection import get_db
    from app.infrastructure.security.jwt_tokens import create_access_token

    application = FastAPI()
    application.include_router(router, prefix="/api/v1/kg/ontologies")

    def request_session():
        with Session(engine) as db:
            yield db

    application.dependency_overrides[get_db] = request_session
    token, _ = create_access_token(ACTOR, tenant_id=str(TENANT))
    headers = {"Authorization": f"Bearer {token}", "X-Tenant-ID": str(TENANT)}
    client = httpx.AsyncClient(transport=httpx.ASGITransport(app=application),
                              base_url="http://asgi.local", trust_env=False)

    async def requests():
        stop = asyncio.Event()
        lag = []

        async def heartbeat():
            while not stop.is_set():
                started = time.perf_counter()
                try:
                    await asyncio.wait_for(stop.wait(), timeout=0.005)
                except TimeoutError:
                    lag.append(max(0, (time.perf_counter() - started) * 1000 - 5))

        async def request():
            started = time.perf_counter()
            response = await client.get(f"/api/v1/kg/ontologies/datasets/{DATASET}/active", headers=headers)
            elapsed = (time.perf_counter() - started) * 1000
            response.raise_for_status()
            return elapsed, response.json()

        ticker = asyncio.create_task(heartbeat())
        try:
            results = await asyncio.gather(*(request() for _ in range(4)))
        finally:
            stop.set()
            await ticker
        return {"request_latencies_ms": [row[0] for row in results], "responses": [row[1] for row in results],
                "event_loop_max_lag_ms": max(lag, default=0)}

    def check(result):
        for response in result["responses"]:
            assert response["version_id"] == str(VERSION)
            assert response["published_document_count"] == fixture["documents"]
            assert response["prepared_document_count"] == (fixture["documents"] + 1) // 2
        return result["responses"]

    with asyncio.Runner() as runner:
        @contextmanager
        def invocation():
            yield lambda: runner.run(requests()), check

        try:
            yield invocation
        finally:
            runner.run(client.aclose())


@contextmanager
def checkpoint_case(directory: Path, *, checkpoints: int = 4096):
    from langgraph.checkpoint.base import empty_checkpoint

    from app.rag.runtime.checkpoints.sqlite import SqliteSaver

    saver = SqliteSaver(str(directory / "checkpoints.sqlite"), table_prefix="wave4")
    counts: Counter[str] = Counter()
    try:
        config = {"configurable": {"thread_id": "fixture", "checkpoint_ns": "primary"}}
        for index in range(checkpoints):
            checkpoint = dict(empty_checkpoint())
            checkpoint["id"] = f"cp-{index:06}"
            checkpoint["ts"] = "2026-12-01T00:00:00+00:00"
            checkpoint["channel_values"] = {"body": "source content " * 300}
            config = saver.put(config, checkpoint, {"keep": index % 3 == 0, "index": index}, {})
        saver.put_writes(config, [("answer", "fixture")], task_id="task")
        saver._get_conn().set_trace_callback(lambda sql: counts.update([sql.split(None, 1)[0]]))

        def run():
            return list(saver.list({"configurable": {"thread_id": "fixture", "checkpoint_ns": "primary"}}, limit=5))

        def check(result):
            assert [row.metadata["index"] for row in result] == list(range(checkpoints - 1, checkpoints - 6, -1))
            assert result[0].pending_writes == [("task", "answer", "fixture")]
            return [tuple(row) for row in result]
        yield run, check, counts
    finally:
        saver.close()


def measure(factory, counter, *, profile: bool):
    from scripts.perf.pstack_live_stack_bench import digest

    rows = []
    output_hash = None
    # Warm the same path on each side. Sessions and their identity maps stay request-local.
    with factory() as (run, check):
        check(run())
    # Collect fixture/import allocation debt once; leave GC enabled for real work.
    gc.collect()
    for _ in range(3):
        with factory() as (run, check):
            counter.counts.clear()
            gc_before = [generation["collections"] for generation in gc.get_stats()]
            started = time.perf_counter()
            result = run()
            elapsed = (time.perf_counter() - started) * 1000
            gc_after = [generation["collections"] for generation in gc.get_stats()]
            counts = dict(counter.counts)
            hashed = digest(check(result))
            assert output_hash is None or output_hash == hashed
            output_hash = hashed
            sample = {"elapsed_ms": elapsed, "counts": counts,
                      "gc_collections": [right - left for left, right in zip(gc_before, gc_after, strict=True)]}
            if isinstance(result, dict) and "request_latencies_ms" in result:
                sample.update({"request_latencies_ms": result["request_latencies_ms"],
                               "event_loop_max_lag_ms": result["event_loop_max_lag_ms"]})
            rows.append(sample)
    details = {}
    if profile:
        with factory() as (run, check):
            profiler = cProfile.Profile()
            counter.capture = True
            profiler.enable()
            result = run()
            profiler.disable()
            counter.capture = False
            assert digest(check(result)) == output_hash
            stream = io.StringIO()
            pstats.Stats(profiler, stream=stream).strip_dirs().sort_stats("cumulative").print_stats(16)
        with StackSampler() as sampler:
            sample_started = time.perf_counter()
            for _ in range(100):
                with factory() as (run, check):
                    result = run()
                    assert digest(check(result)) == output_hash
                if time.perf_counter() - sample_started >= 0.15:
                    break
        details = {"cprofile": stream.getvalue(), "sampled_leaves": sampler.leaves.most_common(10),
                   "sampled_stacks": sampler.folded.most_common(8)}
    return {"samples": rows, "output_hash": output_hash, "completed": len(rows), "errors": 0, **details}


def run_cases(engine, directory: Path, *, profile: bool, documents: int, graph_rows: int, selected: list[str]):
    from sqlalchemy import event

    fixture = prepare_database(engine, documents=documents, graph_rows=graph_rows)
    counter = SQLCounter()
    event.listen(engine, "before_cursor_execute", counter.before_sql)
    try:
        cases = {name: measure(factory, counter, profile=profile)
                 for name, factory in database_cases(engine, fixture).items() if not selected or name in selected}
        if not selected or "ontology_status_asgi_4" in selected:
            # The app, loop and client live across warmup/samples, as in a server.
            with ontology_status_case(engine, fixture) as factory:
                cases["ontology_status_asgi_4"] = measure(factory, counter, profile=profile)
        explain = []
        if profile and engine.dialect.name == "postgresql":
            with engine.connect() as connection:
                for sql, parameters in counter.statements.values():
                    plan = connection.exec_driver_sql("EXPLAIN (ANALYZE, BUFFERS, FORMAT JSON) " + sql, parameters).scalar()
                    explain.append({"sql": sql, "plan": plan})
        if not selected or "checkpoint_history" in selected:
            cases["checkpoint_history"] = measure_checkpoint(directory, profile=profile)
        return {"cases": cases, "explain_analyze": explain}
    finally:
        event.remove(engine, "before_cursor_execute", counter.before_sql)


def measure_checkpoint(directory: Path, *, profile: bool):
    with checkpoint_case(directory) as (run, check, counts):
        class CheckpointCounter:
            capture = False

            def __init__(self):
                self.counts = counts

        @contextmanager
        def same_checkpoint():
            yield run, check
        return measure(same_checkpoint, CheckpointCounter(), profile=profile)


def worker(args):
    sys.path[:0] = [str(args.source_root.resolve()), str(ROOT)]
    os.environ["MIMIRQ_OPENAPI_EXPORT"] = "1"
    os.environ["SECRET_KEY"] = "offline-wave4-fixture-signing-key-2026"
    os.environ["AUTH_MODE"] = "jwt"
    from sqlalchemy import create_engine

    environment = {"python": platform.python_version(), "cores": os.cpu_count(),
                   "cpu_load_before": cpu_load(), "stack": args.stack}
    with tempfile.TemporaryDirectory(prefix="ragvia-wave4-worker-") as directory:
        if args.stack:
            from scripts.perf.pstack_live_stack_bench import isolated_services

            with isolated_services(args) as (engine, redis, milvus, namespace):
                redis.set(namespace + ":sentinel", "fixture", ex=600)
                milvus.create_collection(collection_name=namespace + "_vectors", dimension=4)
                report = run_cases(engine, Path(directory), profile=args.profile,
                                   documents=args.documents, graph_rows=args.graph_rows, selected=args.case)
                environment.update({"postgresql": engine.dialect.server_version_info,
                                    "redis": redis.info("server")["redis_version"],
                                    "milvus": milvus.get_server_version()})
                with engine.connect() as connection:
                    indexes = connection.exec_driver_sql(
                        "SELECT c.relname, i.indisvalid FROM pg_index i JOIN pg_class c ON c.oid=i.indexrelid "
                        "WHERE c.relname IN ('ix_document_chunks_tenant_document_chunk_index', "
                        "'ix_document_chunks_metadata_text_trgm_active') ORDER BY c.relname"
                    ).all()
                    assert len(indexes) == 2 and all(valid for _, valid in indexes)
                    environment["wave2_indexes"] = dict(indexes)
        else:
            engine = create_engine("sqlite:///" + str(Path(directory) / "fixture.sqlite"))
            try:
                report = run_cases(engine, Path(directory), profile=args.profile,
                                   documents=args.documents, graph_rows=args.graph_rows, selected=args.case)
            finally:
                engine.dispose()
    return {**report, "environment": environment, "cleanup_verified": True,
            "source_files": source_hashes(args.source_root)}


def cpu_load():
    if os.name != "nt":
        return {"load_average": os.getloadavg()}
    import ctypes
    from ctypes.wintypes import FILETIME

    def snapshot():
        values = [FILETIME() for _ in range(3)]
        if not ctypes.windll.kernel32.GetSystemTimes(*(ctypes.byref(value) for value in values)):
            raise ctypes.WinError()
        return [value.dwLowDateTime + (value.dwHighDateTime << 32) for value in values]

    before = snapshot()
    time.sleep(0.1)
    after = snapshot()
    idle, kernel, user = [right - left for left, right in zip(before, after, strict=True)]
    return {"busy_percent": 100 * (1 - idle / (kernel + user))}


def source_hashes(root: Path) -> dict[str, str]:
    import hashlib

    files = ("app/rag/kg/enterprise_ontology/documents.py",
             "app/api/v1/knowledge_graph/routes_support/undo.py", "app/rag/runtime/checkpoints/sqlite.py")
    return {name: hashlib.sha256((root / name).read_bytes()).hexdigest() for name in files}


def compare(args):
    runs = {"before": [], "after": []}
    profiles = {}
    with tempfile.TemporaryDirectory(prefix="ragvia-wave4-reports-") as directory:
        def execute(side, source, label, *, profile=False):
            target = Path(directory) / f"{side}-{label}.json"
            command = [sys.executable, "-X", "utf8", str(Path(__file__).resolve()), "--worker",
                       "--source-root", str(source), "--documents", str(args.documents),
                       "--graph-rows", str(args.graph_rows), "--output", str(target)]
            if args.stack:
                command += ["--stack", "--postgres-container", args.postgres_container,
                            "--pg-port", str(args.pg_port), "--redis-url", args.redis_url,
                            "--milvus-uri", args.milvus_uri]
            if profile:
                command.append("--profile")
            for name in args.case:
                command += ["--case", name]
            completed = subprocess.run(command, cwd=ROOT, capture_output=True, timeout=300)
            if completed.returncode:
                raise RuntimeError(f"{side} worker failed ({completed.returncode}); provider/DB details redacted")
            return json.loads(target.read_text(encoding="utf-8"))

        for round_index in range(args.repeats):
            for side, source in (("before", args.baseline), ("after", args.source_root)):
                runs[side].append(execute(side, source, str(round_index)))
                print(f"Completed {side} round {round_index + 1}/{args.repeats}", flush=True)
        if args.profile:
            for side, source in (("before", args.baseline), ("after", args.source_root)):
                profiles[side] = execute(side, source, "profile", profile=True)
                print(f"Completed separate {side} profile", flush=True)
    for side, source in (("before", args.baseline), ("after", args.source_root)):
        expected = source_hashes(source)
        assert all(run["source_files"] == expected for run in runs[side]), f"Source changed during {side} timing"
        if side in profiles:
            assert profiles[side]["source_files"] == expected, f"Source changed during {side} profiling"
    summary = {}
    for name in runs["before"][0]["cases"]:
        summary[name] = {}
        hashes = set()
        for side in runs:
            rows = [row for run in runs[side] for row in run["cases"][name]["samples"]]
            hashes.update(run["cases"][name]["output_hash"] for run in runs[side])
            elapsed = [row["elapsed_ms"] for row in rows]
            times = [value for row in rows for value in row.get("request_latencies_ms", [row["elapsed_ms"]])]
            summary[name][side] = {"p50_ms": statistics.median(times),
                                   "p95_ms": sorted(times)[math.ceil(len(times) * 0.95) - 1],
                                   "range_ms": [min(times), max(times)],
                                   "throughput_per_sec": len(times) * 1000 / sum(elapsed),
                                   "event_loop_max_lag_ms": max(row.get("event_loop_max_lag_ms", 0) for row in rows),
                                   "counts": [row["counts"] for row in rows], "completed": len(times), "errors": 0}
        assert len(hashes) == 1, f"Output parity failed for {name}"
        summary[name].update({"parity": True, "output_hash": hashes.pop(),
                              "speedup": summary[name]["before"]["p50_ms"] / summary[name]["after"]["p50_ms"]})
    return {"schema": "ragvia.wave4.v1", "repeats": args.repeats,
            "decision": {"claim": "Reduce ontology round trips, undo hydration, and checkpoint BLOB reads",
                         "keep_if": "Exact output parity, zero failures, scope/rollback tests pass, and >=20% lower p50",
                         "noise_policy": "Keep per-round ranges; do not infer stable tail percentiles from small samples",
                         "scope": "Local service workflows and JWT-authenticated ontology status ASGI route; no LLM/TTFT claim",
                         "asgi_lifetime": "One application, event loop and client per worker; request-owned Sessions",
                         "garbage_collection": "Collect fixture/import debt once after warmup; GC stays enabled in samples",
                         "external_model_calls": 0, "timing_pass_instrumentation": "SQL counters only"}, "summary": summary,
            "runs": runs, "profiles": profiles, "cleanup_verified":
            all(run["cleanup_verified"] for run in [*runs["before"], *runs["after"], *profiles.values()])}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path)
    parser.add_argument("--source-root", type=Path, default=ROOT)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--worker", action="store_true")
    parser.add_argument("--profile", action="store_true")
    parser.add_argument("--stack", action="store_true")
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--documents", type=int, default=256)
    parser.add_argument("--graph-rows", type=int, default=20000)
    parser.add_argument("--case", action="append", default=[],
                        choices=["ontology_coverage", "ontology_prepare_listing", "kg_undo",
                                 "ontology_status_asgi_4", "checkpoint_history"])
    parser.add_argument("--postgres-container", default="ragvia-local-preview-postgres-recovery")
    parser.add_argument("--pg-port", type=int, default=55590)
    parser.add_argument("--redis-url", default="redis://127.0.0.1:6379/0")
    parser.add_argument("--milvus-uri", default="http://127.0.0.1:19530")
    args = parser.parse_args()
    if args.repeats < 1 or args.documents < 1 or args.graph_rows < 9:
        parser.error("Positive repeats/documents and at least nine graph rows are required")
    report = compare(args) if args.baseline is not None else worker(args)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    print(f"Report: {args.output}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
