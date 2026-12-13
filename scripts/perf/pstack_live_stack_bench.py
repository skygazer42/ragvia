"""Isolated Docker-backed PostgreSQL/Redis/Milvus performance and parity probe.

Run with the project Python. No application lifespan, real user data or external
models are used. --source-root selects an unchanged source snapshot for A/B runs.
Timings exclude setup, tracing, profiling, output hashing and read-back assertions.
The separate profile pass includes SQL EXPLAIN ANALYZE and sampled Python stacks.
"""

import argparse
import asyncio
import cProfile
import hashlib
import importlib.util
import io
import json
import math
import os
import platform
import pstats
import secrets
import statistics
import subprocess
import sys
import threading
import time
import traceback
from collections import Counter
from collections.abc import Callable, Iterator
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from uuid import UUID, uuid4

ROOT = Path(__file__).resolve().parents[2]
TENANT = UUID(int=1)
OTHER_TENANT = UUID(int=2)
ACTOR = "pstack-bench-reader"
ANCHOR = "如何办理企业知识库检索权限申请"


def digest(value: Any) -> str:
    raw = json.dumps(value, sort_keys=True, ensure_ascii=False, default=str, separators=(",", ":"))
    return hashlib.sha256(raw.encode()).hexdigest()


@dataclass
class Counters:
    sql: Counter[str] = field(default_factory=Counter)
    redis: Counter[str] = field(default_factory=Counter)
    milvus: Counter[str] = field(default_factory=Counter)
    milvus_rpc_attempts: Counter[str] = field(default_factory=Counter)
    milvus_rpc_errors: Counter[str] = field(default_factory=Counter)
    statements: dict[str, tuple[str, Any]] = field(default_factory=dict)
    capture: bool = False

    def reset(self) -> None:
        self.sql.clear()
        self.redis.clear()
        self.milvus.clear()
        self.milvus_rpc_attempts.clear()
        self.milvus_rpc_errors.clear()

    def snapshot(self) -> dict[str, dict[str, int]]:
        return {"sql": dict(self.sql), "redis": dict(self.redis), "milvus": dict(self.milvus),
                "milvus_rpc_attempts": dict(self.milvus_rpc_attempts),
                "milvus_rpc_errors": dict(self.milvus_rpc_errors)}

    def before_sql(self, _conn, _cursor, statement, parameters, _context, _many) -> None:
        operation = statement.split(None, 1)[0].upper()
        self.sql[operation] += 1
        if self.capture and operation == "SELECT" and "set_config" not in statement:
            self.statements.setdefault(statement, (statement, parameters))


class StackSampler:
    """Cooperative samples include worker threads used by in-process ASGI calls."""

    def __init__(self) -> None:
        self.stopped = threading.Event()
        self.leaves: Counter[str] = Counter()
        self.folded: Counter[str] = Counter()
        self.thread = threading.Thread(target=self._sample, name="live-pstack", daemon=True)

    def _sample(self) -> None:
        while not self.stopped.wait(0.002):
            frames = sys._current_frames()
            for thread_id, frame in frames.items():
                if thread_id == threading.get_ident():
                    continue
                stack = traceback.extract_stack(frame)
                names = [f"{item.filename}:{item.lineno}:{item.name}" for item in stack]
                if any("/app/" in name.replace("\\", "/") for name in names):
                    self.leaves[names[-1]] += 1
                    self.folded[";".join(names)] += 1
            del frames

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *_args) -> None:
        self.stopped.set()
        self.thread.join()


@contextmanager
def count_methods(owner: Any, names: tuple[str, ...], counter: Counter[str]) -> Iterator[None]:
    originals = {name: getattr(owner, name) for name in names}

    def wrapper(name: str, original: Callable) -> Callable:
        def counted(*args, **kwargs):
            operation = str(args[1]).upper() if name == "execute_command" else name
            counter[operation] += 1
            return original(*args, **kwargs)

        return counted

    for name, original in originals.items():
        setattr(owner, name, wrapper(name, original))
    try:
        yield
    finally:
        for name, original in originals.items():
            setattr(owner, name, original)


@contextmanager
def count_milvus_rpc_attempts(counters: Counters) -> Iterator[None]:
    """Count transport attempts, including retries hidden inside SDK decorators."""
    from grpc._channel import _UnaryUnaryMultiCallable
    from pymilvus.exceptions import ErrorCode
    from pymilvus.grpc_gen import common_pb2

    original_future = _UnaryUnaryMultiCallable.future
    original_call, original_with_call = _UnaryUnaryMultiCallable.__call__, _UnaryUnaryMultiCallable.with_call

    def operation(call) -> str:
        return call._method.decode("ascii").rsplit("/", 1)[-1]

    def record_response(name: str, response) -> None:
        status = response if isinstance(response, common_pb2.Status) else response.status
        if status.code == ErrorCode.RATE_LIMIT or status.error_code == common_pb2.RateLimit:
            counters.milvus_rpc_errors[f"{name}:rate_limit"] += 1
        elif status.code or status.error_code:
            counters.milvus_rpc_errors[f"{name}:{status.code}:{status.error_code}"] += 1

    class CountedFuture:
        def __init__(self, future, name: str) -> None:
            self.future, self.name, self.recorded = future, name, False

        def __getattr__(self, name):
            return getattr(self.future, name)

        def result(self, *args, **kwargs):
            try:
                response = self.future.result(*args, **kwargs)
            except Exception:
                if not self.recorded:
                    counters.milvus_rpc_errors[f"{self.name}:transport_error"] += 1
                    self.recorded = True
                raise
            if not self.recorded:
                record_response(self.name, response)
                self.recorded = True
            return response

    def counted_future(call, *args, **kwargs):
        name = operation(call)
        counters.milvus_rpc_attempts[name] += 1
        return CountedFuture(original_future(call, *args, **kwargs), name)

    def counted_call(call, *args, **kwargs):
        name = operation(call)
        counters.milvus_rpc_attempts[name] += 1
        response = original_call(call, *args, **kwargs)
        record_response(name, response)
        return response

    def counted_with_call(call, *args, **kwargs):
        name = operation(call)
        counters.milvus_rpc_attempts[name] += 1
        response, rpc_call = original_with_call(call, *args, **kwargs)
        record_response(name, response)
        return response, rpc_call

    _UnaryUnaryMultiCallable.future, _UnaryUnaryMultiCallable.__call__ = counted_future, counted_call
    _UnaryUnaryMultiCallable.with_call = counted_with_call
    try:
        yield
    finally:
        _UnaryUnaryMultiCallable.future, _UnaryUnaryMultiCallable.__call__ = original_future, original_call
        _UnaryUnaryMultiCallable.with_call = original_with_call


@contextmanager
def isolated_services(args) -> Iterator[tuple[Any, Any, Any, str]]:
    """Only create/drop a new random database and namespaced collections/keys."""
    from pymilvus import MilvusClient
    from redis import Redis
    from sqlalchemy import create_engine
    from sqlalchemy.engine import URL

    env = json.loads(subprocess.check_output(
        ["docker", "inspect", args.postgres_container, "--format", "{{json .Config.Env}}"], text=True,
    ))
    config = dict(item.split("=", 1) for item in env if "=" in item)
    url = URL.create(
        "postgresql+psycopg2", username=config["POSTGRES_USER"], password=config["POSTGRES_PASSWORD"],
        host="127.0.0.1", port=args.pg_port, database="postgres",
    )
    namespace = f"ragvia_pstack_{uuid4().hex}"
    with ExitStack() as resources:
        admin = create_engine(url, isolation_level="AUTOCOMMIT", connect_args={"connect_timeout": 5})
        resources.callback(admin.dispose)
        redis = Redis.from_url(args.redis_url, socket_timeout=5, socket_connect_timeout=5)
        resources.callback(redis.close)
        milvus = MilvusClient(uri=args.milvus_uri, timeout=30)
        resources.callback(milvus.close)
        with admin.connect() as connection:
            connection.exec_driver_sql(f'CREATE DATABASE "{namespace}"')

        def drop_database() -> None:
            with admin.connect() as connection:
                connection.exec_driver_sql(f'DROP DATABASE "{namespace}"')
                assert not connection.exec_driver_sql(
                    "SELECT 1 FROM pg_database WHERE datname = %s", (namespace,),
                ).first(), "Benchmark database remains"

        resources.callback(drop_database)
        bench_url = url.set(database=namespace)
        os.environ["DATABASE_URL"] = bench_url.render_as_string(hide_password=False)
        os.environ["REDIS_URL"] = args.redis_url
        os.environ["MIMIRQ_OPENAPI_EXPORT"] = "1"  # Disable developer .env loading; no lifespan is entered.
        os.environ["SECRET_KEY"] = secrets.token_urlsafe(48)
        os.environ["AUTH_MODE"] = "jwt"
        os.environ["LOCAL_DEV_TENANT_BOOTSTRAP_ENABLED"] = "false"
        from app.infrastructure.config import settings

        settings.DATABASE_URL = os.environ["DATABASE_URL"]
        engine = create_engine(bench_url, pool_pre_ping=True)
        resources.callback(engine.dispose)

        def dispose_application_pool() -> None:
            module = sys.modules.get("app.infrastructure.database.connection")
            if module is not None:
                module.engine.dispose()

        def clear_keys() -> None:
            keys = list(redis.scan_iter(match=f"{namespace}:*", count=500))
            if keys:
                redis.delete(*keys)
            assert not list(redis.scan_iter(match=f"{namespace}:*")), "Redis benchmark keys remain"

        def drop_collection(name: str) -> None:
            if milvus.has_collection(collection_name=name):
                milvus.drop_collection(collection_name=name)
            assert not milvus.has_collection(collection_name=name), "Benchmark collection remains"

        resources.callback(dispose_application_pool)
        resources.callback(clear_keys)
        for suffix in ("_vectors", "_bm25"):
            resources.callback(drop_collection, namespace + suffix)
        redis.ping()
        yield engine, redis, milvus, namespace


def migrate(source_root: Path, engine) -> dict[str, Any]:
    from alembic.config import Config

    from alembic import command

    config = Config(str(source_root / "alembic.ini"))
    config.set_main_option("script_location", str(source_root / "alembic"))
    command.upgrade(config, "head")
    command.upgrade(config, "head")  # Idempotent application; repeated upgrades do no work.
    migration_path = source_root / "alembic/versions/0035_retrieval_read_indexes.py"
    if migration_path.exists():
        from alembic.migration import MigrationContext
        from alembic.operations import Operations

        spec = importlib.util.spec_from_file_location("live_retrieval_indexes", migration_path)
        migration = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(migration)
        with engine.connect() as connection:
            context = MigrationContext.configure(connection)
            with Operations.context(context), context.begin_transaction():
                migration.upgrade()
                migration.upgrade()  # Exercise the actual IF NOT EXISTS DDL, not just Alembic's revision guard.
    with engine.connect() as connection:
        return {"revision": connection.exec_driver_sql("SELECT version_num FROM alembic_version").scalar(),
                "chunk_indexes": [dict(row) for row in connection.exec_driver_sql(
                    "SELECT c.relname AS name, pg_relation_size(c.oid) AS bytes, i.indisvalid AS valid "
                    "FROM pg_index i JOIN pg_class c ON c.oid=i.indexrelid "
                    "WHERE i.indrelid='document_chunks'::regclass ORDER BY c.relname"
                ).mappings()]}


def seed(engine, *, documents: int, chunks_per_document: int) -> list[dict[str, Any]]:
    from sqlalchemy import insert, text
    from sqlalchemy.orm import Session

    import app.models.registry  # noqa: F401
    from app.models.datasets.records import Dataset
    from app.models.documents.records import Document, DocumentChunk
    from app.models.identity.workspaces import Tenant, TenantMember

    at = datetime(2026, 12, 1, tzinfo=UTC)
    datasets = [UUID(int=100 + index) for index in range(8)]
    chunks = []
    docs = []
    for index in range(documents):
        tenant = OTHER_TENANT if index % 9 == 8 else TENANT
        dataset = datasets[index % 8]
        document_id = UUID(int=1000 + index)
        docs.append({
            "id": document_id, "tenant_id": tenant, "dataset_id": dataset if tenant == TENANT else None,
            "filename": f"policy-{index}.md", "file_type": "md", "file_size": chunks_per_document * 900,
            "file_path": f"bench/{index}.md", "status": "completed", "publication_status": "published",
            "owner_id": ACTOR, "access_mode": "inherit", "chunk_count": chunks_per_document,
            "created_at": at, "updated_at": at, "authority_level": 50,
            "doc_metadata": {"active_pipeline_hash": "bench-v1", "active_pipeline_ready": True,
                             "manual_kg_import": True, "manual_kg_import_id": f"import-{index}"},
        })
        for offset in range(chunks_per_document):
            number = index * chunks_per_document + offset
            chunks.append({
                "id": UUID(int=100000 + number), "tenant_id": tenant, "document_id": document_id,
                "chunk_index": offset, "page_number": offset // 3 + 1, "created_at": at, "updated_at": at,
                "content": f"# Policy {index}\n" + (f"retrieval corpus policy section {number} archive " * 12)
                + ("uniqueneedle" if number % 6000 == 0 else "ordinary"),
                "doc_metadata": {
                    "tenant_id": str(tenant), "document_id": str(document_id), "dataset_id": str(dataset),
                    "pipeline_hash": "bench-v1", "doc_pipeline_key": f"{document_id}:bench-v1",
                    "question": ANCHOR if number % 6000 == 0 else f"文档检索资料说明 {number}",
                    "source": f"policy-{index}.md", "chunk_index": offset,
                },
            })
    with Session(engine) as connection:
        connection.execute(insert(Tenant), [{"id": TENANT, "name": "pstack-main"},
                                            {"id": OTHER_TENANT, "name": "pstack-other"}])
        connection.execute(insert(TenantMember), [{"tenant_id": TENANT, "user_id": ACTOR, "role": "member"}])
        connection.execute(insert(Dataset), [{"id": value, "tenant_id": TENANT, "name": f"bench-{index}",
                                             "owner_id": ACTOR, "created_at": at, "updated_at": at}
                                            for index, value in enumerate(datasets)])
        connection.execute(insert(Document), docs)
        for start in range(0, len(chunks), 2000):
            connection.execute(insert(DocumentChunk), chunks[start:start + 2000])
        connection.commit()
    with engine.connect().execution_options(isolation_level="AUTOCOMMIT") as connection:
        for table in ("datasets", "documents", "document_chunks"):
            connection.execute(text(f"VACUUM ANALYZE {table}"))
    return chunks


def build_cases(engine, redis, milvus, namespace: str, rows, *, milvus_uri: str):
    from langchain_core.documents import Document
    from langchain_core.embeddings import Embeddings
    from sqlalchemy.orm import Session

    from app.infrastructure.config import settings
    from app.rag.retrieval.cache import candidates
    from app.rag.retrieval.recall.enrichment import CandidateEnrichmentMixin
    from app.rag.retrieval.recall.lexical_search import LexicalRequest, search_lexical, search_metadata_exact
    from app.rag.retrieval.recall.runtime_scope import RetrievalScope
    from app.services.datasets.embedding_config import resolve_dataset_embedding_runtime
    from app.services.retrieval import semantic_cache
    from app.services.retrieval.corpus_tokens import resolve_corpus_cache_token
    from app.storage.bm25.milvus import MilvusBM25Store
    from app.storage.vector.milvus import MilvusAdapter, _get_langchain_milvus_cls

    settings.LEXICAL_DB_ENABLED = True
    settings.LEXICAL_DB_TRGM_ENABLED = True
    settings.RETRIEVAL_CANDIDATE_CACHE_ENABLED = True
    settings.RETRIEVAL_CANDIDATE_CACHE_PREFIX = namespace
    settings.SEMANTIC_CACHE_REDIS_PREFIX = namespace
    candidates._redis_client_slot._client = redis
    scope = RetrievalScope(TENANT, ACTOR)
    chosen = [row for row in rows if row["tenant_id"] == TENANT and row["chunk_index"] == 1][:64]
    document_ids = [row["document_id"] for row in chosen]

    class Enricher(CandidateEnrichmentMixin):
        tenant_id, account_id = TENANT, ACTOR
        metadata_filter = None

        @staticmethod
        def _open_session():
            return Session(engine)

        @staticmethod
        def _explicit_dataset_scope_ids():
            return ()

        @staticmethod
        def _resolve_embedding_runtime(**_kwargs):
            return resolve_dataset_embedding_runtime(None)

    enricher = Enricher()
    records = [{"chunk_id": str(row["id"]), "content": row["content"], "score": 0.9,
                "metadata": dict(row["doc_metadata"])} for row in chosen]

    def lexical():
        with Session(engine) as db:
            result = search_lexical(db, LexicalRequest("uniqueneedle", 10, scope, time.perf_counter() + 10))
            assert result.failure is None, type(result.failure).__name__
            assert result.records
            return result.records

    def anchors():
        with Session(engine) as db:
            result = search_metadata_exact(db, LexicalRequest(ANCHOR, 10, scope, time.perf_counter() + 10), enabled=True)
            assert result.failure is None, type(result.failure).__name__
            assert result.records
            return result.records

    def neighbors():
        pairs = {(row["document_id"], offset) for row in chosen for offset in (0, 2)}
        with Session(engine) as db:
            result = enricher._load_neighbor_pairs(db, needed_pairs=pairs, tenant_filter=TENANT,
                                                   desired_pipeline_by_doc={})
            assert len(result) == len(pairs)
            return sorted((str(key), value.content) for key, value in result.items())

    def corpus_token():
        with Session(engine) as db:
            result = resolve_corpus_cache_token(db, tenant_id=TENANT, document_ids=document_ids)
            assert result
            return result

    def kg_imports():
        from app.rag.kg.manual_import import list_manual_imports

        with Session(engine) as db:
            result = list_manual_imports(db, tenant_id=TENANT, account_id=ACTOR, limit=200)
            assert len(result.items) == min(200, sum(row["tenant_id"] == TENANT for row in rows if row["chunk_index"] == 0))
            return result.model_dump(mode="json")

    class Embedding(Embeddings):
        def embed_documents(self, texts):
            return [[1.0, (index + 1) / 100, 0.1, 0.2] for index, _text in enumerate(texts)]

        def embed_query(self, _text):
            return [1.0, 0.01, 0.1, 0.2]

    vector_items = [{"id": str(row["id"]), "content": row["content"], "metadata": dict(row["doc_metadata"])}
                    for row in rows if row["tenant_id"] == TENANT][:64]
    embeddings = Embedding().embed_documents([item["content"] for item in vector_items])
    store = _get_langchain_milvus_cls()(
        embedding_function=Embedding(), collection_name=namespace + "_vectors",
        connection_args={"uri": milvus_uri},
        auto_id=False, primary_field="id", text_field="content", vector_field="embedding",
        index_params={"index_type": "FLAT", "metric_type": "IP", "params": {}},
        search_params={"metric_type": "IP", "params": {}},
    )
    adapter = MilvusAdapter(collection_name=namespace + "_vectors")
    adapter._store = store
    adapter.add_vectors(vector_items, embeddings=embeddings)
    native = MilvusBM25Store(client=milvus, collection_name=namespace + "_bm25")
    bm25_docs = [Document(id=str(row["id"]), page_content=row["content"], metadata=row["doc_metadata"])
                 for row in rows if row["tenant_id"] == TENANT][:256]
    native.upsert(bm25_docs, tenant_id=TENANT)

    def vector_write():
        result = adapter.add_vectors(vector_items, embeddings=embeddings)
        assert result == [item["id"] for item in vector_items]
        return result

    def vector_search():
        result = adapter.search(embeddings[0], top_k=10, expr=f'tenant_id == "{TENANT}"')
        assert len(result) == 10
        return result

    def bm25_search():
        result = native.search("uniqueneedle", tenant_id=TENANT, top_k=10)
        assert result
        return result

    def bm25_write():
        return native.upsert(bm25_docs, tenant_id=TENANT)

    cache_key = f"{namespace}:candidates"
    semantic_results = [
        {"id": f"semantic-{index}", "score": 0.99, "metadata": {
            "tenant_id": str(TENANT), "account_id": ACTOR, "scope_hash": "bench-scope",
            "corpus_cache_token": "bench-version", "embedding_space_hash": "bench-embedding",
            "expires_at_epoch": 2_000_000_000,
        }} for index in range(20)
    ]
    semantic_payload = json.loads(json.dumps(records))
    redis.set(semantic_cache._redis_payload_key(tenant_id=str(TENANT), vector_id="semantic-19"),
              json.dumps(semantic_payload), ex=600)

    def semantic_lookup(*, first_hit: bool):
        result, meta = semantic_cache._cached_semantic_payload_from_results(
            results=semantic_results[-1:] if first_hit else semantic_results, meta={}, adapter=adapter, client=redis,
            tenant_id=str(TENANT), account_id=ACTOR, scope_hash="bench-scope", corpus_cache_token="bench-version",
            threshold=0.9, embedding_space_hash="bench-embedding", now_epoch=1_800_000_000, cleanup_budget=0,
        )
        assert result == semantic_payload and meta["hit"]
        return result, meta

    def cache_roundtrip():
        assert candidates.set_cached_retrieval_candidates(cache_key, records)
        result = candidates.get_cached_retrieval_candidates(cache_key)
        assert result == records
        return result

    def retrieval():
        found = enricher._enrich_results_with_db_metadata(anchors())
        assert found
        assert candidates.set_cached_retrieval_candidates(cache_key, found)
        result = candidates.get_cached_retrieval_candidates(cache_key)
        assert result == found
        return result

    def hybrid_retrieval():
        found = anchors() + bm25_search()
        for result in vector_search():
            found.append({"chunk_id": result["metadata"]["id"], "content": result["content"],
                          "metadata": result["metadata"], "score": result["score"]})
        found = enricher._enrich_results_with_db_metadata(list({row["chunk_id"]: row for row in found}.values()))
        assert len(found) >= 10
        token = corpus_token()
        assert candidates.set_cached_retrieval_candidates(cache_key, found)
        result = candidates.get_cached_retrieval_candidates(cache_key)
        assert result == found
        return {"token": token, "records": result}

    from app.infrastructure.security.jwt_tokens import create_access_token
    from app.main import app

    token, _expiry = create_access_token(ACTOR, tenant_id=str(TENANT))

    async def api_request():
        import httpx

        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://127.0.0.1") as client:
            response = await client.get("/api/v1/datasets/", headers={"Authorization": f"Bearer {token}",
                                                                     "X-Tenant-ID": str(TENANT)})
            assert response.status_code == 200, (response.status_code, response.text[:200])
            result = response.json()
            assert result["total"] == 8
            return result

    async def verify_auth():
        import httpx

        other_token, _expires = create_access_token(ACTOR, tenant_id=str(OTHER_TENANT))
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://127.0.0.1") as client:
            assert (await client.get("/api/v1/datasets/")).status_code == 401
            denied = await client.get("/api/v1/datasets/", headers={"Authorization": f"Bearer {other_token}",
                                                                      "X-Tenant-ID": str(OTHER_TENANT)})
            assert denied.status_code == 403

    asyncio.run(verify_auth())

    cases = {
        "lexical": lexical, "metadata_anchor": anchors,
        "enrichment": lambda: enricher._enrich_results_with_db_metadata(records),
        "neighbors": neighbors, "corpus_token": corpus_token,
        "kg_imports": kg_imports,
        "vector_upsert": vector_write, "vector_search": vector_search,
        "bm25_upsert": bm25_write, "bm25_search": bm25_search,
        "redis_cache": cache_roundtrip, "retrieval": retrieval, "hybrid_retrieval": hybrid_retrieval,
        "semantic_first_hit": lambda: semantic_lookup(first_hit=True),
        "semantic_late_hit": lambda: semantic_lookup(first_hit=False),
        "api_datasets": lambda: asyncio.run(api_request()),
    }
    return cases, store, native, vector_items


def measure(run: Callable, counters: Counters, repeats: int) -> dict[str, Any]:
    expected = digest(run())
    values, counts, outputs = [], [], []
    for _index in range(repeats):
        counters.reset()
        start = time.perf_counter()
        output = run()
        values.append((time.perf_counter() - start) * 1000)
        counts.append(counters.snapshot())
        outputs.append(digest(output))
        assert outputs[-1] == expected, "Non-deterministic or incorrect benchmark output"
    ordered = sorted(values)
    return {
        "p50_ms": statistics.median(values), "p95_ms": ordered[math.ceil(len(ordered) * 0.95) - 1],
        "min_ms": min(values), "max_ms": max(values), "samples_ms": values,
        "attempts": repeats, "successes": repeats, "errors": 0,
        "output_sha256": expected, "counts_per_call": counts,
    }


def profile_case(run: Callable, counters: Counters, engine) -> dict[str, Any]:
    counters.statements.clear()
    counters.capture = True
    profiler = cProfile.Profile()
    try:
        with StackSampler() as sampler:
            profiler.enable()
            run()
            profiler.disable()
    finally:
        profiler.disable()
        counters.capture = False
    stream = io.StringIO()
    pstats.Stats(profiler, stream=stream).strip_dirs().sort_stats("cumulative").print_stats(25)
    plans = []
    with engine.connect() as connection:
        for statement, parameters in list(counters.statements.values())[:12]:
            plan = connection.exec_driver_sql("EXPLAIN (ANALYZE, BUFFERS, FORMAT JSON) " + statement, parameters).scalar()
            plans.append({"statement": statement, "parameters": str(parameters), "plan": plan})
    return {"cprofile": stream.getvalue(), "stack_leaves": sampler.leaves.most_common(20),
            "stack_samples": sampler.folded.most_common(25), "explain_analyze": plans}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", type=Path, default=ROOT)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--repeats", type=int, default=9)
    parser.add_argument("--documents", type=int, default=300)
    parser.add_argument("--chunks-per-document", type=int, default=120)
    parser.add_argument("--postgres-container", default="ragvia-local-preview-postgres-recovery")
    parser.add_argument("--pg-port", type=int, default=55590)
    parser.add_argument("--redis-url", default="redis://127.0.0.1:6379/0")
    parser.add_argument("--milvus-uri", default="http://127.0.0.1:19530")
    parser.add_argument("--cases", nargs="+")
    parser.add_argument("--no-profile", action="store_true")
    args = parser.parse_args()
    if args.repeats < 1 or args.documents < 12 or args.chunks_per_document < 3:
        parser.error("Need repeats >= 1, documents >= 12, chunks-per-document >= 3")
    source_root = args.source_root.resolve()
    sys.path.insert(0, str(source_root))
    report: dict[str, Any] = {"schema": "ragvia.live-pstack.v1", "source_root": str(source_root),
                              "python": sys.version, "platform": platform.platform(), "cpus": os.cpu_count(),
                              "documents": args.documents, "chunks": args.documents * args.chunks_per_document,
                              "cases": {}, "cleanup_verified": False}
    with isolated_services(args) as (engine, redis, milvus, namespace):
        from pymilvus.client.grpc_handler import GrpcHandler
        from redis import Redis
        from sqlalchemy import event, text

        report["migration"] = migrate(source_root, engine)
        rows = seed(engine, documents=args.documents, chunks_per_document=args.chunks_per_document)
        counters = Counters()
        event.listen(engine, "before_cursor_execute", counters.before_sql)
        from app.infrastructure.database.connection import engine as app_engine

        event.listen(app_engine, "before_cursor_execute", counters.before_sql)
        with engine.connect() as connection:
            report["postgres"] = connection.scalar(text("SHOW server_version"))
        report["redis"] = redis.info()["redis_version"]
        report["milvus"] = milvus.get_server_version()
        with engine.connect() as connection:
            report["chunk_index_bytes"] = connection.exec_driver_sql(
                "SELECT pg_indexes_size('document_chunks')"
            ).scalar()
        cases, store, native, vector_items = build_cases(
            engine, redis, milvus, namespace, rows, milvus_uri=args.milvus_uri,
        )
        # SDK transport operations include LangChain ORM and native BM25 control-plane calls.
        rpc_names = ("search", "insert_rows", "batch_insert", "upsert_rows", "upsert", "delete",
                     "has_collection", "describe_collection", "load_collection", "get_load_state", "flush",
                     "get_flush_state")
        with count_milvus_rpc_attempts(counters), count_methods(GrpcHandler, rpc_names, counters.milvus), count_methods(
            Redis, ("execute_command",), counters.redis,
        ):
            for name in args.cases or cases:
                print(f"Measuring {name}", flush=True)
                result = measure(cases[name], counters, args.repeats)
                if not args.no_profile:
                    result["profile"] = profile_case(cases[name], counters, engine)
                report["cases"][name] = result
                print(f"{name}: p50={result['p50_ms']:.3f}ms p95={result['p95_ms']:.3f}ms", flush=True)
        persisted = store.col.query(expr=f'tenant_id == "{TENANT}"', output_fields=["id", "content"],
                                    consistency_level="Strong")
        assert sorted(row["id"] for row in persisted) == sorted(item["id"] for item in vector_items)
        adapter_items = {row["id"]: row["content"] for row in persisted}
        assert adapter_items == {row["id"]: row["content"] for row in vector_items}
        from app.storage.vector.milvus import MilvusAdapter

        maintenance = MilvusAdapter(collection_name=namespace + "_vectors")
        maintenance._store = store
        counters.reset()
        with count_milvus_rpc_attempts(counters), count_methods(GrpcHandler, rpc_names, counters.milvus):
            started = time.perf_counter()
            maintenance.delete([item["id"] for item in vector_items])
            report["vector_delete"] = {"ms": (time.perf_counter() - started) * 1000,
                                        "counts": counters.snapshot(), "rows": len(vector_items)}
            assert not store.col.query(expr=f'tenant_id == "{TENANT}"', output_fields=["id"],
                                       consistency_level="Strong")
            counters.reset()
            started = time.perf_counter()
            deleted = native.delete(tenant_id=TENANT, metadata_filter={"document_id": str(rows[0]["document_id"])})
            report["bm25_delete"] = {"ms": (time.perf_counter() - started) * 1000,
                                      "counts": counters.snapshot(), "rows": deleted}
        assert deleted > 0
        assert not native.search("uniqueneedle", tenant_id=TENANT, document_ids=(rows[0]["document_id"],))
        report["readback_verified"] = True
    report["cleanup_verified"] = True
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Report: {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
