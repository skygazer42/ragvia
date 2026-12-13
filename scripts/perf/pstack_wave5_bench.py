"""Wave5 PostgreSQL/ASGI parity probe, compared with a pre-Wave5 app snapshot.

Run with .venv/Scripts/python.exe and --baseline-root <audit>/before. Only a new
random database in the existing local preview Postgres container is used. No
application lifespan or external model is called. The model boundary returns
deterministic, schema-validated questions; auth, ACL, message reads and writes
are real. Setup, read-back assertions, profiles and cleanup are outside timings.
"""

import argparse
import asyncio
import cProfile
import hashlib
import io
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
import traceback
import tracemalloc
from collections import Counter
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any
from unittest.mock import patch
from uuid import UUID, uuid4

ROOT = Path(__file__).resolve().parents[2]
TENANT = UUID(int=1)
OTHER_TENANT = UUID(int=2)
DATASET = UUID(int=3)
ACTOR = "pstack-wave5-owner"
CONVERSATIONS = [UUID(int=100 + index) for index in range(20)]
FOREIGN_OWNER = UUID(int=900)
PRIVATE_DATASET = UUID(int=901)
LOW_QUALITY = UUID(int=902)
STAMP = datetime(2026, 1, 1, tzinfo=UTC)
ENDPOINT = "/api/v1/evaluations/ragas/test-gen/from-conversations"


def digest(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False, default=str).encode()).hexdigest()


@contextmanager
def isolated_database(container: str, port: int) -> Iterator[tuple[Any, dict[str, Any]]]:
    """Create/drop only this invocation's uniquely named database; never log its URL."""
    from sqlalchemy import create_engine
    from sqlalchemy.engine import URL

    config = dict(item.split("=", 1) for item in json.loads(subprocess.check_output(
        ["docker", "inspect", container, "--format", "{{json .Config.Env}}"], text=True,
    )) if "=" in item)
    url = URL.create("postgresql+psycopg2", username=config["POSTGRES_USER"],
                     password=config["POSTGRES_PASSWORD"], host="127.0.0.1", port=port, database="postgres")
    name = "ragvia_wave5_" + uuid4().hex
    admin = create_engine(url, isolation_level="AUTOCOMMIT", connect_args={"connect_timeout": 5})
    engine = None
    created = False
    cleanup = {"database": name, "created": False, "dropped": False, "remaining": None}
    try:
        with admin.connect() as connection:
            connection.exec_driver_sql(f'CREATE DATABASE "{name}"')
        created = True
        cleanup["created"] = True
        engine = create_engine(url.set(database=name), pool_pre_ping=True)
        yield engine, cleanup
    finally:
        if engine is not None:
            engine.dispose()
        if created:
            with admin.connect() as connection:
                connection.exec_driver_sql(f'DROP DATABASE "{name}"')
                cleanup["remaining"] = connection.exec_driver_sql(
                    "SELECT count(*) FROM pg_database WHERE datname = %s", (name,),
                ).scalar_one()
                cleanup["dropped"] = cleanup["remaining"] == 0
                assert cleanup["dropped"], "Disposable database remains"
        admin.dispose()


def prepare_fixture(engine: Any) -> None:
    from sqlalchemy import func, select
    from sqlalchemy.orm import Session

    import app.models.registry  # noqa: F401
    from app.infrastructure.database.connection import Base
    from app.models.conversations.chat import Conversation, Message
    from app.models.datasets.access import DatasetPermissionEnum
    from app.models.datasets.records import Dataset
    from app.models.evaluation.results import RagasRegressionCase
    from app.models.identity.workspaces import TenantMember

    Base.metadata.create_all(engine, tables=[model.__table__ for model in (
        TenantMember, Dataset, Conversation, Message, RagasRegressionCase,
    )])
    with Session(engine, autoflush=False, expire_on_commit=False) as db:
        if db.scalar(select(func.count()).select_from(Conversation)):
            return
        db.add_all([TenantMember(tenant_id=tenant, user_id=ACTOR, role="owner", is_active=True)
                    for tenant in (TENANT, OTHER_TENANT)])
        db.add(Dataset(id=DATASET, tenant_id=TENANT, name="private-control", owner_id="another-owner",
                       permission=DatasetPermissionEnum.ONLY_ME))
        db.add_all([Conversation(id=conv_id, tenant_id=TENANT, owner_account_id=ACTOR,
                                 document_ids=[], created_at=STAMP) for conv_id in CONVERSATIONS])
        db.add_all([
            Conversation(id=FOREIGN_OWNER, tenant_id=TENANT, owner_account_id="another-owner", document_ids=[]),
            Conversation(id=PRIVATE_DATASET, tenant_id=TENANT, owner_account_id=ACTOR,
                         dataset_id=DATASET, document_ids=[]),
            Conversation(id=LOW_QUALITY, tenant_id=TENANT, owner_account_id=ACTOR, document_ids=[]),
        ])
        db.flush()
        serial = 1000
        for index, conv_id in enumerate(CONVERSATIONS):
            for turn in range(5):
                user, answer = turn_text(index, turn)
                for role, content in (("user", user), ("assistant", answer)):
                    serial += 1
                    db.add(Message(id=UUID(int=serial), tenant_id=TENANT, conversation_id=conv_id,
                                   role=role, content=content, citations=[{"chunk_id": "fixture-evidence"}],
                                   created_at=STAMP + timedelta(seconds=serial)))
        db.add_all([
            # The FK is not tenant-composite: the query must enforce tenant scope.
            Message(tenant_id=OTHER_TENANT, conversation_id=CONVERSATIONS[0], role="user",
                    content="FOREIGN TENANT MUST NOT ENTER MODEL CONTEXT", created_at=STAMP),
            Message(tenant_id=OTHER_TENANT, conversation_id=CONVERSATIONS[0], role="assistant",
                    content="private" * 40, citations=[{}], created_at=STAMP + timedelta(seconds=1)),
            Message(tenant_id=TENANT, conversation_id=LOW_QUALITY, role="user", content="short", created_at=STAMP),
            Message(tenant_id=TENANT, conversation_id=LOW_QUALITY, role="assistant", content="short",
                    created_at=STAMP + timedelta(seconds=1)),
        ])
        db.commit()


def turn_text(index: int, turn: int) -> tuple[str, str]:
    return (f"Conversation {index:02d} question {turn}: How can I configure a scoped knowledge base?",
            f"Conversation {index:02d} answer {turn}: Use the tenant and owner scoped configuration. "
            "Check dataset access and validate every evidence pointer before saving.")


def expected_turns() -> list[tuple[str, str, str]]:
    return [(user, answer, str(CONVERSATIONS[index])) for index in reversed(range(20))
            for turn in range(5) for user, answer in [turn_text(index, turn)]]


def generated_payload(count: int, context: str = "fixture-context") -> dict[str, Any]:
    return {"questions": [{"question": f"Generated question {index:02d}: explain scoped evidence.",
                            "expected_answer": None if index % 3 == 0 else f"Answer {index:02d}",
                            "original_question": context} for index in range(count)]}


@dataclass
class Operations:
    statements: Counter[str] = field(default_factory=Counter)
    rows: Counter[str] = field(default_factory=Counter)
    sessions: Counter[str] = field(default_factory=Counter)
    queries: dict[str, tuple[str, Any]] = field(default_factory=dict)
    active: bool = False

    def after_sql(self, _connection, cursor, statement, parameters, _context, _many):
        if self.active:
            operation = statement.split(None, 1)[0].upper()
            self.statements[operation] += 1
            self.rows[operation] += max(0, cursor.rowcount)
            if operation == "SELECT" and "messages" in statement:
                self.queries.setdefault(statement, (statement, parameters))

    def before_flush(self, *_args):
        if self.active:
            self.sessions["flush"] += 1

    def after_commit(self, *_args):
        if self.active:
            self.sessions["commit"] += 1

    def after_rollback(self, *_args):
        if self.active:
            self.sessions["rollback"] += 1

    def loaded_message(self, _message, _context):
        if self.active:
            self.rows["message_entities"] += 1

    def clear(self) -> None:
        self.statements.clear()
        self.rows.clear()
        self.sessions.clear()

    def snapshot(self) -> dict[str, Any]:
        return {"statements": dict(self.statements), "rows": dict(self.rows), "sessions": dict(self.sessions)}


@contextmanager
def operation_counts(engine: Any) -> Iterator[Operations]:
    from sqlalchemy import event
    from sqlalchemy.orm import Session

    from app.models.conversations.chat import Message

    counters = Operations()
    listeners = [(engine, "after_cursor_execute", counters.after_sql),
                 (Session, "before_flush", counters.before_flush),
                 (Session, "after_commit", counters.after_commit),
                 (Session, "after_rollback", counters.after_rollback),
                 (Message, "load", counters.loaded_message)]
    for target, name, callback in listeners:
        event.listen(target, name, callback)
    try:
        yield counters
    finally:
        for target, name, callback in listeners:
            event.remove(target, name, callback)


class StackSampler:
    def __init__(self) -> None:
        self.stop = threading.Event()
        self.samples: Counter[str] = Counter()
        self.thread = threading.Thread(target=self.sample, daemon=True)

    def sample(self) -> None:
        while not self.stop.wait(0.002):
            frames = sys._current_frames()
            for thread_id, frame in frames.items():
                if thread_id != threading.get_ident():
                    stack = traceback.extract_stack(frame)
                    if any("/app/" in row.filename.replace("\\", "/") for row in stack):
                        self.samples[";".join(f"{row.filename}:{row.lineno}:{row.name}" for row in stack)] += 1
            del frames

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *_args):
        self.stop.set()
        self.thread.join()


@contextmanager
def api_client(engine: Any):
    import httpx
    from fastapi import FastAPI
    from sqlalchemy.orm import Session

    from app.api.v1.evaluation.routes import router
    from app.infrastructure.database.connection import get_db
    from app.infrastructure.security.jwt_tokens import create_access_token

    application = FastAPI()
    application.include_router(router, prefix="/api/v1/evaluations")

    def request_session():
        with Session(engine, autoflush=False, expire_on_commit=False) as db:
            yield db

    application.dependency_overrides[get_db] = request_session
    token, _ = create_access_token(ACTOR, tenant_id=str(TENANT))
    headers = {"Authorization": f"Bearer {token}", "X-Tenant-ID": str(TENANT)}
    with asyncio.Runner() as runner:
        client = httpx.AsyncClient(transport=httpx.ASGITransport(app=application),
                                  base_url="http://asgi.local", trust_env=False)
        try:
            yield client, runner, headers
        finally:
            runner.run(client.aclose())


def request_payload(**overrides) -> dict[str, Any]:
    return {"conversation_ids": [str(value) for value in reversed(CONVERSATIONS)],
            "num_questions": 50, "quality_threshold": 1.0, "auto_save_as_cases": True, **overrides}


def normalize_saved(engine: Any, response: dict[str, Any], *, expected_saved: int) -> dict[str, Any]:
    from sqlalchemy import func, select
    from sqlalchemy.orm import Session

    from app.models.evaluation.results import RagasRegressionCase

    ids = [UUID(value) for value in response["saved_case_ids"]]
    assert len(ids) == expected_saved == len(set(ids))
    with Session(engine) as db:
        rows = list(db.scalars(select(RagasRegressionCase)))
        assert len(rows) == expected_saved, "Work was skipped, duplicated, or leaked from another run"
        by_id = {row.id: row for row in rows}
        normalized_rows = []
        transaction_times = set()
        for index, case_id in enumerate(ids):
            row = by_id[case_id]
            question = response["generated_questions"][index]
            assert (row.tenant_id, row.dataset_id, row.created_by) == (TENANT, None, ACTOR)
            assert row.question == question["question"] and row.expected_answer == question["expected_answer"]
            assert row.extra == question["metadata"]
            assert row.document_ids == row.reference_sources == []
            assert row.tags == ["auto_generated", "from_conversations"]
            assert row.created_at == row.updated_at and row.created_at.tzinfo is not None
            assert datetime.now(UTC) - timedelta(minutes=10) < row.created_at <= datetime.now(UTC)
            transaction_times.add(row.created_at)
            normalized_rows.append({column.name: getattr(row, column.name) for column in row.__table__.columns
                                    if column.name not in {"id", "created_at", "updated_at"}})
        assert len(transaction_times) <= 1, "Atomic save unexpectedly spans transactions"
        assert db.scalar(select(func.count()).select_from(RagasRegressionCase)) == expected_saved
    return {**response, "saved_case_ids": list(range(expected_saved)), "stored_rows": normalized_rows,
            "timestamp_contract": "same non-null UTC transaction timestamp for created_at and updated_at"}


def clear_cases(engine: Any) -> None:
    from sqlalchemy import delete

    from app.models.evaluation.results import RagasRegressionCase

    with engine.begin() as connection:
        connection.execute(delete(RagasRegressionCase))


@contextmanager
def benchmark_case(name: str, engine: Any):
    from sqlalchemy import select
    from sqlalchemy.orm import Session

    from app.api.schemas.evaluation import TestGenFromConversationsRequest
    from app.api.v1.evaluation import routes
    from app.models.conversations.chat import Conversation
    from app.rag.evaluation.generation import test_generator as generator

    if name == "conversation_autosave_50":
        with Session(engine, autoflush=False, expire_on_commit=False) as db:
            request = TestGenFromConversationsRequest(**request_payload())
            with patch.object(routes, "generate_questions_from_conversations", side_effect=lambda **_kwargs:
                              generator._conversation_generated_questions(generated_payload(50))):
                def run():
                    return routes.generate_test_cases_from_conversations(
                        request, tenant_id=TENANT, account_id=ACTOR, db=db).model_dump(mode="json")

                yield run, lambda response: normalize_saved(engine, response, expected_saved=50)
    elif name == "conversation_message_reads_20":
        with Session(engine, autoflush=False, expire_on_commit=False) as db:
            by_id = {row.id: row for row in db.scalars(select(Conversation).where(Conversation.id.in_(CONVERSATIONS)))}
            scoped = [by_id[value] for value in reversed(CONVERSATIONS)]

            def run():
                return generator._collect_high_quality_conversation_turns(
                    db=db, tenant_id=TENANT, scoped_conversations=scoped, quality_threshold=1.0)

            def check(rows):
                normalized = [(user, answer, str(conv_id)) for user, answer, conv_id in rows]
                assert normalized == expected_turns()
                return normalized

            yield run, check
    elif name == "authenticated_generation_api":
        expected_context = generator._conversation_turns_text(
            [(user, answer, UUID(conv_id)) for user, answer, conv_id in expected_turns()])
        calls = []

        def model_boundary(*, conversation_text, num_questions):
            assert conversation_text == expected_context
            assert "FOREIGN TENANT" not in conversation_text
            calls.append(num_questions)
            return generator._conversation_generated_questions(
                generated_payload(num_questions, digest(conversation_text[:8000])))

        with api_client(engine) as (client, runner, headers), patch.object(
                generator, "_generate_questions_from_conversation_text", side_effect=model_boundary):
            def run():
                response = runner.run(client.post(ENDPOINT, headers=headers, json=request_payload()))
                assert response.status_code == 200
                return response.json()

            def check(response):
                assert response["status"] == "completed" and calls[-1] == 50
                assert len(response["generated_questions"]) == 50
                return normalize_saved(engine, response, expected_saved=50)

            yield run, check
    else:
        raise ValueError(name)


def profile_case(name: str, engine: Any, directory: Path, counters: Operations) -> dict[str, Any]:
    directory.mkdir(parents=True, exist_ok=True)
    clear_cases(engine)
    with benchmark_case(name, engine) as (run, check):
        profiler = cProfile.Profile()
        counters.clear()
        counters.active = True
        profiler.enable()
        response = run()
        profiler.disable()
        counters.active = False
        operations = counters.snapshot()
        normalized = check(response)
        profiler.dump_stats(str(directory / f"{name}.pstats"))
        output = io.StringIO()
        pstats.Stats(profiler, stream=output).strip_dirs().sort_stats("cumulative").print_stats(50)
        (directory / f"{name}.txt").write_text(output.getvalue(), encoding="utf-8")
    # Keep the profiler, allocation tracer and sampling thread in separate passes.
    clear_cases(engine)
    with benchmark_case(name, engine) as (run, check):
        tracemalloc.start()
        response = run()
        _, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        assert digest(check(response)) == digest(normalized)
    clear_cases(engine)
    with benchmark_case(name, engine) as (run, check):
        with StackSampler() as sampler:
            response = run()
        assert digest(check(response)) == digest(normalized)
        (directory / f"{name}-stacks.json").write_text(json.dumps(dict(sampler.samples), indent=2), encoding="utf-8")
    clear_cases(engine)
    return {"python_peak_bytes": peak, "operations": operations, "digest": digest(normalized),
            "passes": "cProfile main thread; separate tracemalloc; separate all-thread stack sampler"}


def dbapi_proof(name: str, engine: Any, counters: Operations) -> dict[str, Any]:
    """Count real driver calls separately from reported timings, including FETCH/CLOSE."""
    from psycopg2.extensions import TRANSACTION_STATUS_IDLE, connection, cursor

    calls: Counter[str] = Counter()

    def observe(_frame, event, function):
        if event != "c_call":
            return
        owner = getattr(function, "__self__", None)
        operation = function.__name__
        if isinstance(owner, cursor):
            if operation in {"execute", "executemany", "fetchone", "fetchmany", "fetchall", "close"}:
                kind = "named" if owner.name is not None else "buffered"
                if operation != "close" or not owner.closed:
                    calls[f"cursor.{operation}:{kind}"] += 1
        elif isinstance(owner, connection) and operation in {"commit", "rollback"}:
            kind = "active" if owner.get_transaction_status() != TRANSACTION_STATUS_IDLE else "idle"
            calls[f"connection.{operation}:{kind}"] += 1

    clear_cases(engine)
    with benchmark_case(name, engine) as (run, check):
        counters.clear()
        counters.active = True
        previous, thread_previous = sys.getprofile(), threading.getprofile()
        sys.setprofile(observe)
        threading.setprofile(observe)
        try:
            response = run()
        finally:
            sys.setprofile(previous)
            threading.setprofile(thread_previous)
            counters.active = False
        normalized = check(response)
    server_calls = sum(value for key, value in calls.items() if key in {
        "cursor.execute:buffered", "cursor.execute:named", "cursor.executemany:buffered",
        "cursor.executemany:named", "cursor.fetchone:named", "cursor.fetchmany:named",
        "cursor.fetchall:named", "cursor.close:named", "connection.commit:active", "connection.rollback:active",
    })
    clear_cases(engine)
    return {"driver_calls": dict(calls), "explicit_server_requests_lower_bound": server_calls,
            "excludes": "Driver-internal implicit BEGIN, network packets and retransmissions; buffered fetches are local",
            "operations": counters.snapshot(), "output_sha256": digest(normalized)}


def worker(args) -> dict[str, Any]:
    sys.path.insert(0, str(ROOT))
    sys.path.insert(0, str(args.source_root))
    os.environ["MIMIRQ_OPENAPI_EXPORT"] = "1"
    from sqlalchemy import create_engine
    from sqlalchemy.engine import make_url

    database = make_url(os.environ["DATABASE_URL"]).database
    if database is None or re.fullmatch(r"ragvia_wave5_[0-9a-f]{32}", database) is None:
        raise ValueError("A worker requires a disposable ragvia_wave5_<32 hex> database")

    from app.api.v1.evaluation import routes
    from app.infrastructure.config import settings
    from app.rag.evaluation.generation import test_generator

    assert settings.AUTH_MODE == "jwt" and not settings.LOCAL_DEV_TENANT_BOOTSTRAP_ENABLED
    engine = create_engine(os.environ["DATABASE_URL"], pool_pre_ping=settings.DB_POOL_PRE_PING,
                           pool_size=settings.DB_POOL_SIZE, max_overflow=settings.DB_MAX_OVERFLOW)
    results = {"source_root": str(args.source_root), "cases": {}, "failures": 0}
    results["source_files"] = {}
    for relative, module in (("app/api/v1/evaluation/routes.py", routes),
                             ("app/rag/evaluation/generation/test_generator.py", test_generator)):
        path = Path(module.__file__).resolve()
        assert path == (args.source_root / relative).resolve(), "Wrong source imported"
        results["source_files"][relative] = hashlib.sha256(path.read_bytes()).hexdigest()
    try:
        prepare_fixture(engine)
        with operation_counts(engine) as counters:
            for name in args.cases:
                samples = []
                agreement = set()
                last_normalized = None
                # A fresh Session per sample matches a request. First sample warms code/pool.
                for iteration in range(args.iterations + 1):
                    clear_cases(engine)
                    with benchmark_case(name, engine) as (run, check):
                        counters.clear()
                        counters.active = True
                        cpu = time.process_time()
                        started = time.perf_counter()
                        response = run()
                        elapsed = (time.perf_counter() - started) * 1000
                        cpu_ms = (time.process_time() - cpu) * 1000
                        counters.active = False
                        counts = counters.snapshot()
                        last_normalized = check(response)
                        agreement.add(digest(last_normalized))
                        if iteration:
                            samples.append({"ms": elapsed, "cpu_ms": cpu_ms, "operations": counts,
                                            "output_sha256": digest(last_normalized)})
                assert len(agreement) == 1
                clear_cases(engine)
                result = {"samples": samples, "output_sha256": next(iter(agreement)),
                          "normalized_output": last_normalized}
                if args.profile_dir is not None:
                    result["profile"] = profile_case(name, engine, args.profile_dir, counters)
                if args.dbapi_proof:
                    result["dbapi_proof"] = dbapi_proof(name, engine, counters)
                    assert result["dbapi_proof"]["output_sha256"] == result["output_sha256"]
                results["cases"][name] = result
            if args.profile_dir is not None:
                plans = []
                with engine.connect() as connection:
                    for statement, parameters in counters.queries.values():
                        plan = connection.exec_driver_sql("EXPLAIN (ANALYZE, BUFFERS, FORMAT JSON) " + statement,
                                                          parameters).scalar_one()
                        plans.append({"statement": statement, "plan": plan})
                (args.profile_dir / "message-query-plans.json").write_text(json.dumps(plans, indent=2), encoding="utf-8")
        assert engine.pool.checkedout() == 0
        results["pool_checked_out_at_end"] = 0
        return results
    finally:
        engine.dispose()
        from app.infrastructure.database.connection import engine as application_engine
        application_engine.dispose()


def summary(samples: list[float]) -> dict[str, float]:
    values = sorted(samples)
    return {"p50_ms": statistics.median(values), "p95_ms": values[math.ceil(len(values) * 0.95) - 1],
            "min_ms": min(values), "max_ms": max(values), "n": len(values)}


def controller(args) -> dict[str, Any]:
    assert (args.baseline_root / "app").is_dir(), "--baseline-root must contain pre-Wave5 app"
    args.output.parent.mkdir(parents=True, exist_ok=True)
    raw_dir = args.output.parent / (args.output.stem + "-raw")
    raw_dir.mkdir(parents=True, exist_ok=True)
    result = {"created_at": datetime.now(UTC).isoformat(), "machine": {"platform": platform.platform(),
              "cpu_count": os.cpu_count(), "python": sys.version}, "pairs": args.pairs,
              "iterations_per_side_per_pair": args.iterations, "runs": [], "summary": {},
              "timed_region": "Warm request/collector including lightweight SQL/session counters; excludes imports, "
              "setup, model service latency, cleanup, readback assertions and profiling",
              "fixture": {"conversations": 20, "turns_each": 5, "questions": 50,
                          "messages_expected_per_generation": 200, "foreign_tenant_message_decoys": 2}}
    try:
        with isolated_database(args.postgres_container, args.pg_port) as (engine, cleanup):
            result["cleanup"] = cleanup
            env = dict(os.environ, DATABASE_URL=engine.url.render_as_string(hide_password=False),
                       MIMIRQ_OPENAPI_EXPORT="1", SECRET_KEY=secrets.token_urlsafe(48), AUTH_MODE="jwt",
                       JWT_TENANT_CLAIM="tenant_id", JWT_ENFORCE_TENANT_HEADER_MATCH="true",
                       LOCAL_DEV_TENANT_BOOTSTRAP_ENABLED="false")
            for pair in range(args.pairs):
                for side, source in (("A", args.baseline_root), ("B", ROOT)):
                    path = raw_dir / f"pair-{pair + 1:02d}-{side}.json"
                    command = [sys.executable, str(Path(__file__).resolve()), "--worker", "--source-root", str(source),
                               "--output", str(path), "--iterations", str(args.iterations), "--cases", *args.cases]
                    if args.profile_dir is not None and pair == 0:
                        command.extend(["--profile-dir", str(args.profile_dir / side)])
                    if args.dbapi_proof:
                        command.append("--dbapi-proof")
                    completed = subprocess.run(command, env=env, capture_output=True, text=True)
                    if completed.returncode:
                        raise RuntimeError(f"Worker {pair + 1}-{side} failed: {completed.stderr[-5000:]}")
                    run = json.loads(path.read_text(encoding="utf-8"))
                    result["runs"].append({"pair": pair + 1, "side": side, "raw": str(path), **run})
                    print(json.dumps({"pair": pair + 1, "side": side,
                                      "p50_ms": {name: statistics.median(s["ms"] for s in item["samples"])
                                                 for name, item in run["cases"].items()}}), flush=True)
            for name in args.cases:
                sides = {side: [sample["ms"] for run in result["runs"] if run["side"] == side
                                for sample in run["cases"][name]["samples"]] for side in ("A", "B")}
                hashes = {run["cases"][name]["output_sha256"] for run in result["runs"]}
                assert len(hashes) == 1, f"Output parity failed for {name}"
                result["summary"][name] = {side: summary(values) for side, values in sides.items()}
                result["summary"][name]["speedup_p50"] = statistics.median(sides["A"]) / statistics.median(sides["B"])
                result["summary"][name]["output_agreement"] = True
        result["failures"] = 0
        return result
    finally:
        args.output.write_text(json.dumps(result, indent=2, default=str), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline-root", type=Path)
    parser.add_argument("--source-root", type=Path, default=ROOT)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--profile-dir", type=Path)
    parser.add_argument("--dbapi-proof", action="store_true", help="Separate untimed driver-call proof pass")
    parser.add_argument("--worker", action="store_true")
    parser.add_argument("--pairs", type=int, default=7)
    parser.add_argument("--iterations", type=int, default=3)
    parser.add_argument("--postgres-container", default="ragvia-local-preview-postgres-recovery")
    parser.add_argument("--pg-port", type=int, default=55590)
    parser.add_argument("--cases", nargs="+", default=["conversation_autosave_50", "conversation_message_reads_20",
                                                       "authenticated_generation_api"])
    args = parser.parse_args()
    if args.worker:
        result = worker(args)
        args.output.write_text(json.dumps(result, indent=2, default=str), encoding="utf-8")
    else:
        result = controller(args)
        print(json.dumps({"summary": result["summary"], "cleanup": result["cleanup"]}, indent=2))


if __name__ == "__main__":
    main()
