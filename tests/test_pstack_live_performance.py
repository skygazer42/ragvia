"""Round-trip regressions; the complete live probe is explicitly opt-in."""

import importlib.util
import json
import os
import subprocess
import sys
from contextlib import nullcontext
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace
from uuid import UUID

import pytest

ROOT = Path(__file__).resolve().parents[1]


def test_manual_import_listing_batches_datasets_and_preserves_permission_trimming(monkeypatch):
    from app.rag.kg import manual_import

    at = datetime(2026, 12, 1, tzinfo=UTC)
    dataset_ids = [UUID(int=index) for index in (10, 11, 12)]
    datasets = [SimpleNamespace(id=identifier) for identifier in dataset_ids[:2]]
    docs = [
        SimpleNamespace(id=UUID(int=1000 + index), dataset_id=dataset_ids[index % 3], doc_metadata={},
                        filename=f"import-{index}", created_at=at, updated_at=at)
        for index in range(199)
    ]
    docs.append(SimpleNamespace(id=UUID(int=9999), dataset_id=None, doc_metadata={}, filename="unscoped",
                                created_at=at, updated_at=at))

    class Query:
        def __init__(self, rows):
            self.rows = rows

        def filter(self, *conditions):
            for condition in conditions:
                if str(condition.left) == "datasets.id":
                    value = condition.right.value
                    self.rows = [row for row in self.rows if row.id in value] if isinstance(value, list) else [
                        row for row in self.rows if row.id == value
                    ]
            return self

        def order_by(self, *_args):
            return self

        def limit(self, limit):
            self.rows = self.rows[:limit]
            return self

        def all(self):
            return self.rows

        def first(self):
            return self.rows[0] if self.rows else None

    queries = []

    def query(model):
        queries.append(model)
        return Query(docs if model is manual_import.Document else datasets)

    checked = []

    def permission(_db, dataset, actor):
        checked.append((dataset.id, actor))
        return dataset.id == dataset_ids[0]

    monkeypatch.setattr(manual_import.dataset_service, "check_dataset_permission", permission)
    result = manual_import.list_manual_imports(
        SimpleNamespace(query=query), tenant_id=UUID(int=1), account_id="actor", limit=200,
    )
    assert len(queries) == 2
    assert checked == [(dataset_ids[0], "actor"), (dataset_ids[1], "actor")]
    assert [item.document_id for item in result.items] == [
        doc.id for doc in docs if doc.dataset_id in (None, dataset_ids[0])
    ]


class RedisPayloads:
    def __init__(self, values, *, batch_error=None):
        self.values = values
        self.calls = []
        self.batch_error = batch_error

    def get(self, key):
        self.calls.append(("GET", [key]))
        return self.values.get(key)

    def mget(self, keys):
        self.calls.append(("MGET", keys))
        if self.batch_error is not None:
            raise self.batch_error
        return [self.values.get(key) for key in keys]


def semantic_lookup(redis, *, hit=19, extra_results=()):
    from app.services.retrieval.semantic_cache import _cached_semantic_payload_from_results

    results = [{"id": f"vector-{index}", "score": 0.99, "metadata": {
        "tenant_id": "tenant", "account_id": "actor", "scope_hash": "scope",
        "corpus_cache_token": "corpus", "embedding_space_hash": "embedding", "expires_at_epoch": 200,
    }} for index in range(hit + 1)]
    deleted = []
    result = _cached_semantic_payload_from_results(
        results=[*extra_results, *results], meta={}, adapter=SimpleNamespace(delete=deleted.extend), client=redis,
        tenant_id="tenant", account_id="actor", scope_hash="scope", corpus_cache_token="corpus",
        threshold=0.95, embedding_space_hash="embedding", now_epoch=100, cleanup_budget=4,
    )
    return result, deleted


@pytest.mark.parametrize("hit,expected_commands", [(0, ["GET"]), (19, ["GET", "MGET"])])
def test_semantic_lookup_keeps_first_hit_fast_and_batches_fallback(monkeypatch, hit, expected_commands):
    from app.infrastructure.config import settings

    monkeypatch.setattr(settings, "SEMANTIC_CACHE_REDIS_PREFIX", "test")
    payload = [{"chunk_id": "readable-evidence"}]
    redis = RedisPayloads({f"test:tenant:vector-{hit}": json.dumps(payload)})
    (result, meta), deleted = semantic_lookup(redis, hit=hit)
    assert result == payload and meta["vector_id"] == f"vector-{hit}"
    assert [command for command, _keys in redis.calls] == expected_commands
    assert deleted == [f"vector-{index}" for index in range(min(hit, 4))]


def test_semantic_batch_only_reads_verified_live_scopes_and_preserves_cleanup_order(monkeypatch):
    from app.infrastructure.config import settings

    monkeypatch.setattr(settings, "SEMANTIC_CACHE_REDIS_PREFIX", "test")
    valid = {"tenant_id": "tenant", "account_id": "actor", "scope_hash": "scope",
             "corpus_cache_token": "corpus", "embedding_space_hash": "embedding", "expires_at_epoch": 200}
    excluded = [
        {"id": "foreign", "score": 1, "metadata": {**valid, "tenant_id": "other"}},
        {"id": "other-actor", "score": 1, "metadata": {**valid, "account_id": "other"}},
        {"id": "stale-corpus", "score": 1, "metadata": {**valid, "corpus_cache_token": "old"}},
        {"id": "expired", "score": 1, "metadata": {**valid, "expires_at_epoch": 99}},
        {"id": "below-threshold", "score": 0.1, "metadata": valid},
    ]
    redis = RedisPayloads({"test:tenant:vector-0": b"invalid json", "test:tenant:vector-2": b"[]"})
    (result, meta), deleted = semantic_lookup(redis, hit=2, extra_results=excluded)
    assert result == [] and meta["hit"]
    assert redis.calls == [("GET", ["test:tenant:vector-0"]),
                           ("MGET", ["test:tenant:vector-1", "test:tenant:vector-2"])]
    assert deleted == ["expired", "vector-1"]
    assert meta["expired_vectors_skipped"] == meta["orphan_vectors_skipped"] == 1


def test_semantic_batch_failure_uses_existing_observable_cache_miss_policy(monkeypatch):
    import app.services.retrieval.semantic_cache as semantic_cache

    monkeypatch.setattr(semantic_cache.settings, "SEMANTIC_CACHE_REDIS_PREFIX", "test")
    invalidated = []
    monkeypatch.setattr(semantic_cache, "_invalidate_redis_client", lambda: invalidated.append(True))
    redis = RedisPayloads({}, batch_error=RuntimeError("cache unavailable"))
    (result, meta), deleted = semantic_lookup(redis)
    assert result is None and meta["skip_reason"] == "redis_read_error"
    assert meta["error"] == "cache unavailable" and invalidated == [True]
    assert deleted == ["vector-0"]


def test_retrieval_migration_rebuilds_invalid_indexes_concurrently(monkeypatch):
    path = ROOT / "alembic/versions/0035_retrieval_read_indexes.py"
    spec = importlib.util.spec_from_file_location("retrieval_read_indexes", path)
    migration = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(migration)
    statements, dropped = [], []
    bind = SimpleNamespace(dialect=SimpleNamespace(name="postgresql"), scalar=lambda *_args: False)
    monkeypatch.setattr(migration, "op", SimpleNamespace(
        get_bind=lambda: bind, get_context=lambda: SimpleNamespace(autocommit_block=nullcontext),
        execute=statements.append, drop_index=lambda name, **kwargs: dropped.append((name, kwargs)),
    ))
    migration.upgrade()
    assert [name for name, _kwargs in dropped] == list(migration.INDEXES)
    assert all(kwargs["postgresql_concurrently"] for _name, kwargs in dropped)
    assert len(statements) == 2 and all("CONCURRENTLY IF NOT EXISTS" in statement for statement in statements)
    bind.dialect.name = "sqlite"
    migration.upgrade()
    assert len(statements) == 2


def test_rpc_probe_counts_hidden_retries_and_each_response_once(monkeypatch):
    from grpc._channel import _UnaryUnaryMultiCallable
    from pymilvus.grpc_gen import common_pb2

    from scripts.perf.pstack_live_stack_bench import Counters, count_milvus_rpc_attempts

    responses = iter([SimpleNamespace(status=common_pb2.Status(error_code=common_pb2.RateLimit)),
                      SimpleNamespace(status=common_pb2.Status())])

    def future(_call):
        response = next(responses)
        return SimpleNamespace(result=lambda: response)

    monkeypatch.setattr(_UnaryUnaryMultiCallable, "future", future)
    monkeypatch.setattr(_UnaryUnaryMultiCallable, "with_call", lambda _call: (
        SimpleNamespace(status=common_pb2.Status()), "rpc-call",
    ))
    counter = Counters()
    call = SimpleNamespace(_method=b"/milvus.proto.milvus.MilvusService/Flush")
    with count_milvus_rpc_attempts(counter):
        first = _UnaryUnaryMultiCallable.future(call)
        first.result()
        first.result()
        _UnaryUnaryMultiCallable.future(call).result()
        assert _UnaryUnaryMultiCallable.with_call(
            SimpleNamespace(_method=b"/milvus.proto.milvus.MilvusService/GetFlushState")
        )[1] == "rpc-call"
    assert counter.milvus_rpc_attempts == {"Flush": 2, "GetFlushState": 1}
    assert counter.milvus_rpc_errors == {"Flush:rate_limit": 1}
    assert _UnaryUnaryMultiCallable.future is future


@pytest.mark.skipif(os.environ.get("MIMIRQ_LIVE_STACK_TESTS") != "1", reason="Set MIMIRQ_LIVE_STACK_TESTS=1 for Docker")
def test_isolated_live_stack_probe(tmp_path):
    try:
        ready = subprocess.run(["docker", "inspect", "--format", "{{.State.Running}}",
                                "ragvia-local-preview-postgres-recovery",
                                "ragvia-local-preview-redis", "ragvia-local-preview-milvus"],
                               capture_output=True, timeout=15)
    except (OSError, subprocess.TimeoutExpired):
        pytest.skip("Docker is unavailable")
    if ready.returncode:
        pytest.skip("Live preview PostgreSQL, Redis and Milvus containers are unavailable")
    output = tmp_path / "live-stack.json"
    completed = subprocess.run([
        sys.executable, "-X", "utf8", str(ROOT / "scripts/perf/pstack_live_stack_bench.py"),
        "--output", str(output), "--repeats", "2", "--documents", "24", "--chunks-per-document", "60", "--no-profile",
    ], cwd=ROOT, capture_output=True, text=True, encoding="utf-8", timeout=240)
    assert completed.returncode == 0, (completed.stdout + completed.stderr)[-4000:]
    report = json.loads(output.read_text(encoding="utf-8"))
    assert report["cleanup_verified"] and report["readback_verified"]
    assert len(report["cases"]) >= 15
    assert all(case["errors"] == 0 and case["successes"] == 2 for case in report["cases"].values())
    assert all(call["sql"] == {"SELECT": 2} for call in report["cases"]["kg_imports"]["counts_per_call"])
    assert all(call["milvus"] == {"upsert": 1} for call in report["cases"]["vector_upsert"]["counts_per_call"])
