"""Wave 3 transport/ingestion probe; deterministic loopback by default.

--baseline compares an immutable pre-edit source snapshot in alternating workers.
Timing excludes imports, setup, validation, hashing and the separate profile pass.
--stack uses a disposable PostgreSQL database plus namespaced Redis/Milvus resources.
--live performs a bounded real-provider smoke test (never a throughput test).
Reports contain counts/hashes, never credentials, HTTP headers or provider payloads.
"""

import argparse
import asyncio
import cProfile
import hashlib
import io
import json
import logging
import math
import os
import platform
import pstats
import socket
import statistics
import subprocess
import sys
import tempfile
import threading
import time
import traceback
from collections import Counter
from collections.abc import Iterator
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from uuid import UUID, uuid4

ROOT = Path(__file__).resolve().parents[2]
TENANT = UUID("a0000000-0000-0000-0000-000000000001")


def digest(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                     separators=(",", ":"), default=str).encode()).hexdigest()


def percentile(values: list[float], fraction: float) -> float:
    return sorted(values)[max(0, math.ceil(len(values) * fraction) - 1)]


def vector_for(text: str) -> list[float]:
    return [float(byte + 1) for byte in hashlib.sha256(text.encode()).digest()[:4]]


class ModelServer(ThreadingHTTPServer):
    daemon_threads = True
    block_on_close = False
    request_queue_size = 128

    def __init__(self) -> None:
        super().__init__(("127.0.0.1", 0), ModelHandler)
        self.counts: Counter[str] = Counter()
        self.lock = threading.Lock()

    def get_request(self):
        connection, address = super().get_request()
        connection.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        self.increment("tcp_connections")
        return connection, address

    def increment(self, key: str, count: int = 1) -> None:
        with self.lock:
            self.counts[key] += count


class ModelHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *_args) -> None:
        pass

    def do_POST(self) -> None:
        payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        self.server.increment("http_requests")
        if self.path == "/embeddings":
            texts = payload["input"]
            self.server.increment("embedding_texts", len(texts))
            # Controlled per-input service time; no public network or quota use.
            time.sleep(len(texts) * 0.0005)
            result = {"data": [{"index": index, "embedding": vector_for(text)}
                               for index, text in enumerate(texts)]}
        else:
            documents = payload["documents"]
            self.server.increment("rerank_documents", len(documents))
            result = {"results": [{"index": index, "relevance_score": len(text) / 1000}
                                  for index, text in enumerate(documents)]}
        body = json.dumps(result).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


@contextmanager
def loopback_server() -> Iterator[ModelServer]:
    server = ModelServer()
    thread = threading.Thread(target=server.serve_forever, name="wave3-http", daemon=True)
    thread.start()
    try:
        yield server
    finally:
        server.shutdown()
        server.server_close()
        thread.join()


class StackSampler:
    """Sample all app threads plus coroutine await chains on the active loop."""

    def __init__(self, loop: asyncio.AbstractEventLoop) -> None:
        self.loop = loop
        self.stopped = threading.Event()
        self.threads: Counter[str] = Counter()
        self.tasks: Counter[str] = Counter()
        self.thread = threading.Thread(target=self.sample, name="wave3-pstack", daemon=True)

    def sample_tasks(self) -> None:
        for task in asyncio.all_tasks(self.loop):
            names = []
            coroutine = task.get_coro()
            while coroutine is not None:
                frame = getattr(coroutine, "cr_frame", None)
                if frame is not None:
                    names.append(f"{frame.f_code.co_filename}:{frame.f_lineno}:{frame.f_code.co_name}")
                coroutine = getattr(coroutine, "cr_await", None)
            if names:
                self.tasks[";".join(names)] += 1

    def sample(self) -> None:
        while not self.stopped.wait(0.005):
            frames = sys._current_frames()
            for identifier, frame in frames.items():
                if identifier == threading.get_ident():
                    continue
                stack = traceback.extract_stack(frame)
                names = [f"{item.filename}:{item.lineno}:{item.name}" for item in stack]
                if any("/app/" in name.replace("\\", "/") for name in names):
                    self.threads[";".join(names)] += 1
            del frames, frame
            self.loop.call_soon_threadsafe(self.sample_tasks)

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *_args) -> None:
        self.stopped.set()
        self.thread.join()


@contextmanager
def count_tls_contexts(counts: Counter[str]) -> Iterator[None]:
    import ssl

    original = ssl.create_default_context

    def counted(*args, **kwargs):
        counts["tls_contexts"] += 1
        return original(*args, **kwargs)

    ssl.create_default_context = counted
    try:
        yield
    finally:
        ssl.create_default_context = original


async def controlled_http(*, profile: bool) -> dict[str, Any]:
    import httpx
    from fastapi import FastAPI

    from app.infrastructure.config import settings
    from app.infrastructure.http.client import close_http_client_pool
    from app.infrastructure.http.environment import ensure_local_no_proxy
    from app.infrastructure.runtime.async_bridge import run_blocking_in_thread
    from app.rag.embedding.adapter import LangChainEmbeddingsAdapter
    from app.rag.embedding.providers.openai import OpenAICompatibleEmbedding
    from app.rag.retrieval.reranking.api import OpenAIReranker

    settings.EMBEDDING_CACHE_ENABLED = False
    settings.EMBEDDING_API_BATCH_SIZE = 64
    settings.RERANKER_API_MAX_RETRIES = 0
    settings.RERANKER_API_RATE_LIMIT_QPS = 0
    settings.RERANKER_API_MAX_CONCURRENCY = 4
    ensure_local_no_proxy()
    output: dict[str, Any] = {}
    with loopback_server() as server:
        url = f"http://127.0.0.1:{server.server_port}"
        reranker = OpenAIReranker(model_name="fixture", api_key="loopback-only", base_url=url + "/rerank")
        model = OpenAICompatibleEmbedding(model="fixture", dimension=4, base_url=url + "/embeddings")
        adapter = LangChainEmbeddingsAdapter(model, normalize=False, use_cache=False)
        # The pool is application-owned. Both sides receive the same warm setup.
        assert model.encode(["warmup"]) == [vector_for("warmup")]
        assert await model.aencode(["warmup"]) == [vector_for("warmup")]
        application = FastAPI()

        @application.post("/rerank")
        async def rerank_request(body: dict):
            return await run_blocking_in_thread(reranker.compute_score, "query", body["documents"], normalize=False)

        async def asgi_rerank():
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=application),
                                         base_url="http://asgi.local") as client:
                async def request(index: int):
                    documents = [f"request-{index}-document-{offset}" for offset in range(8)]
                    started = time.perf_counter()
                    response = await client.post("/rerank", json={"documents": documents})
                    elapsed = (time.perf_counter() - started) * 1000
                    response.raise_for_status()
                    result = response.json()
                    assert result == [len(text) / 1000 for text in documents]
                    return elapsed, result

                results = await asyncio.gather(*(request(index) for index in range(16)))
                return [row[0] for row in results], [row[1] for row in results]

        async def batches():
            docs = [f"candidate-{index}" for index in range(128)]
            result = await run_blocking_in_thread(reranker.compute_score, "query", docs, batch_size=8, normalize=False)
            assert result == [len(text) / 1000 for text in docs]
            return [], result

        texts = [f"shared-chunk-{index % 16}" for index in range(512)]
        expected = [vector_for(text) for text in texts]

        async def embedding_sync():
            result = await run_blocking_in_thread(adapter.embed_documents, texts)
            assert result == expected and len({id(row) for row in result}) == len(texts)
            return [], result

        async def embedding_async():
            result = await adapter.aembed_documents(texts)
            assert result == expected and len({id(row) for row in result}) == len(texts)
            return [], result

        cases = {"rerank_asgi_c16": asgi_rerank, "rerank_batches_c4": batches,
                 "embedding_repeated_sync": embedding_sync, "embedding_repeated_async": embedding_async}
        try:
            for name, case in cases.items():
                server.counts.clear()
                counts: Counter[str] = Counter()
                lag = []

                async def heartbeat():
                    loop = asyncio.get_running_loop()
                    while True:
                        deadline = loop.time() + 0.005
                        await asyncio.sleep(0.005)
                        lag.append(max(0.0, loop.time() - deadline) * 1000)

                heartbeat_task = asyncio.create_task(heartbeat())
                try:
                    with count_tls_contexts(counts):
                        started = time.perf_counter()
                        latencies, result = await case()
                        elapsed = (time.perf_counter() - started) * 1000
                finally:
                    heartbeat_task.cancel()
                    await asyncio.gather(heartbeat_task, return_exceptions=True)
                attempts = 16 if name == "rerank_asgi_c16" else 1
                output[name] = {"elapsed_ms": elapsed, "latencies_ms": latencies or [elapsed],
                                "output_hash": digest(result), "errors": 0, "attempts": attempts,
                                "successes": attempts, "event_loop_lag_p95_ms": percentile(lag, 0.95) if lag else None,
                                "completed": 16 if name == "rerank_asgi_c16" else len(result),
                                "counts": {"tls_handshakes": 0, **dict(server.counts | counts)}}
                if profile:
                    with StackSampler(asyncio.get_running_loop()) as sampler:
                        await case()
                    profiler = cProfile.Profile()
                    # Separate profiling uses the same operation; timing above excludes it.
                    if name.startswith("embedding"):
                        profiler.runcall(adapter.embed_documents, texts)
                    else:
                        profiler.runcall(reranker.compute_score, "query", ["profile"], normalize=False)
                    stream = io.StringIO()
                    pstats.Stats(profiler, stream=stream).sort_stats("cumulative").print_stats(18)
                    output[name]["profile"] = {"threads": sampler.threads.most_common(15),
                                                "async_tasks": sampler.tasks.most_common(15),
                                                "cprofile": stream.getvalue()}
        finally:
            await close_http_client_pool()
    return output


def controlled_entities(engine, *, profile: bool) -> dict[str, Any]:
    from sqlalchemy import event, select
    from sqlalchemy.orm import Session

    import app.models.registry  # noqa: F401
    from app.models.knowledge_graph.entities import KgEntity
    from app.rag.ingestion.indexing.indexer import Indexer
    from app.types.indexing import IndexingOptions

    KgEntity.__table__.create(engine)
    counts: Counter[str] = Counter()

    def before_sql(_conn, _cursor, statement, _parameters, _context, _many):
        counts["sql_" + statement.split(None, 1)[0].lower()] += 1

    event.listen(engine, "before_cursor_execute", before_sql)
    items = [{"name": f"Entity {index}", "normalized_name": f"entity-{index}", "type": "fixture",
              "description": f"Description {index}", "extra_data": {"index": index}} for index in range(256)]
    samples = []
    try:
        for name in ("entities_insert_256", "entities_existing_256"):
            with Session(engine, expire_on_commit=False) as db:
                indexer = Indexer(db)
                counts.clear()
                started = time.perf_counter()
                result = indexer.upsert_entities(tenant_id=TENANT, entities=items,
                                                options=IndexingOptions(entity_vector_enabled=False))
                elapsed = (time.perf_counter() - started) * 1000
                measured_counts = dict(counts)
                value = [(row.normalized_name, row.name, row.type, row.description, row.extra_data) for row in result]
                assert value == [(row["normalized_name"], row["name"], row["type"], row["description"], row["extra_data"])
                                 for row in items]
                persisted = db.scalars(select(KgEntity).where(KgEntity.tenant_id == TENANT)).all()
                assert len(persisted) == 256 and {row.id for row in result} == {row.id for row in persisted}
                samples.append((name, {"elapsed_ms": elapsed, "latencies_ms": [elapsed],
                                       "output_hash": digest(value), "completed": len(value), "errors": 0,
                                       "counts": measured_counts}))
        if profile:
            profiler = cProfile.Profile()
            with Session(engine, expire_on_commit=False) as db:
                profiler.runcall(Indexer(db).upsert_entities, tenant_id=TENANT, entities=items,
                                 options=IndexingOptions(entity_vector_enabled=False))
            stream = io.StringIO()
            pstats.Stats(profiler, stream=stream).sort_stats("cumulative").print_stats(20)
            samples[-1][1]["profile"] = {"cprofile": stream.getvalue()}
    finally:
        event.remove(engine, "before_cursor_execute", before_sql)
    return dict(samples)


def run_worker(args) -> dict[str, Any]:
    sys.path.insert(0, str(args.source_root.resolve()))
    # Controlled workers must not load the developer's real endpoints/credentials.
    os.environ["MIMIRQ_OPENAPI_EXPORT"] = "1"
    os.environ["SECRET_KEY"] = "wave3-isolated-benchmark-signing-key"
    logging.disable(logging.WARNING)
    report = {"source_root": str(args.source_root), "python": sys.version, "platform": platform.platform(),
              "cpus": os.cpu_count(), "cases": asyncio.run(controlled_http(profile=args.profile))}
    if args.stack:
        from scripts.perf.pstack_live_stack_bench import isolated_services

        with isolated_services(args) as (engine, _redis, _milvus, _namespace):
            report["cases"].update(controlled_entities(engine, profile=args.profile))
            report["namespace"] = _namespace
        report["cleanup_verified"] = True
    else:
        from sqlalchemy import create_engine

        engine = create_engine("sqlite://")
        try:
            report["cases"].update(controlled_entities(engine, profile=args.profile))
        finally:
            engine.dispose()
    return report


async def live_pipeline(engine, redis, milvus, namespace: str) -> dict[str, Any]:
    import httpx
    from sqlalchemy import insert, select
    from sqlalchemy.orm import Session

    from app.infrastructure.http.client import close_http_client_pool, get_http_client_pool
    from app.models.documents.records import Document, DocumentChunk
    from app.models.identity.workspaces import Tenant, TenantMember
    from app.rag.ingestion.indexing.indexer import Indexer
    from app.rag.llm.client import OpenAIChatClient
    from app.rag.llm.models import LLMMessage, LLMRole
    from app.rag.retrieval.recall.retriever import HybridRetriever
    from app.storage.vector.milvus import milvus_store
    from app.types.indexing import ChunkInput, IndexingOptions

    tenant, document_id = uuid4(), uuid4()
    actor = "wave3-live-reader"
    texts = ["Ragvia audit retention policy: the approved retention period is 17 days. Policy code WAVE3.",
             "Ragvia support policy: support hours are Monday through Friday, 9 AM to 5 PM.",
             "Ragvia workspace policy: workspace owners approve membership requests."]
    counts: Counter[str] = Counter()

    def trace(name, _info):
        if name.endswith("connect_tcp.started"):
            counts["tcp_connects"] += 1
        elif name.endswith("start_tls.started"):
            counts["tls_handshakes"] += 1

    async def atrace(name, info):
        trace(name, info)

    def on_request(request):
        counts["http_" + request.url.path.rsplit("/", 1)[-1]] += 1
        request.extensions["trace"] = trace

    async def on_async_request(request):
        counts["http_" + request.url.path.rsplit("/", 1)[-1]] += 1
        request.extensions["trace"] = atrace

    pool = get_http_client_pool()
    pool.get_external_sync_client().event_hooks["request"].append(on_request)
    llm = OpenAIChatClient(model_config={"max_retries": 0, "timeout": 30})
    llm._owned_http_async_client.event_hooks["request"].append(on_async_request)
    stages = {}
    try:
        with Session(engine, expire_on_commit=False) as db:
            db.execute(insert(Tenant), [{"id": tenant, "name": "Wave 3 isolated smoke"}])
            db.execute(insert(TenantMember), [{"tenant_id": tenant, "user_id": actor, "role": "member"}])
            db.add(Document(id=document_id, tenant_id=tenant, filename="wave3-policy.md", file_type="md",
                            file_size=sum(map(len, texts)), file_path="benchmark/wave3-policy.md",
                            status="completed", publication_status="published", owner_id=actor,
                            access_mode="only_me", chunk_count=3,
                            doc_metadata={"pipeline_hash": "wave3", "active_pipeline_hash": "wave3",
                                          "active_pipeline_ready": True}))
            db.commit()
            # Verify the real request contract before spending any provider quota.
            from app.infrastructure.security.jwt_tokens import create_access_token
            from app.main import app

            token, _expiry = create_access_token(actor, tenant_id=str(tenant))
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://127.0.0.1") as client:
                path = f"/api/v1/documents/{document_id}/chunks"
                unauthorized = await client.get(path)
                authorized = await client.get(path, headers={"Authorization": f"Bearer {token}",
                                                             "X-Tenant-ID": str(tenant)})
                assert unauthorized.status_code == 401 and authorized.status_code == 200
            started = time.perf_counter()
            # The complete session-owned operation stays on this thread.
            result = Indexer(db).index_chunks(
                document_id=document_id, tenant_id=tenant,
                chunks=[ChunkInput(content=text, metadata={"pipeline_hash": "wave3"}) for text in texts],
                default_source="wave3-policy.md",
                options=IndexingOptions(chunk_vector_enabled=True, bm25_index_enabled=True,
                                        embedding_context_prefix_enabled=False,
                                        embedding_contextual_retrieval_enabled=False,
                                        embedding_field_aware_enabled=False),
            )
            stages["ingest_ms"] = (time.perf_counter() - started) * 1000
            assert len(result.db_chunks) == 3 and all(result.vector_ids)
            persisted = db.scalars(select(DocumentChunk).where(DocumentChunk.tenant_id == tenant)).all()
            assert [row.content for row in sorted(persisted, key=lambda row: row.chunk_index)] == texts
        stored = milvus_store._store.col.query(expr=f'tenant_id == "{tenant}"',
                                              output_fields=["id", "content"], consistency_level="Strong")
        assert {row["id"] for row in stored} == {str(identifier) for identifier in result.chunk_ids}
        keys = list(redis.scan_iter(match=namespace + ":*"))
        assert keys and any(len(json.loads(redis.get(key))) == 1024 for key in keys)
        # Exercise the actual optional API reranker through the production retriever.
        retriever = HybridRetriever(tenant_id=tenant, account_id=actor, document_ids=[document_id],
                                    k=3, score_threshold=0.0, retrieval_mode="hybrid", enable_reranker=True,
                                    reranker_provider="openai", reranker_top_n=3,
                                    context_neighbor_window=0)
        started = time.perf_counter()
        documents = await retriever.ainvoke("What is the approved Ragvia audit retention period?")
        stages["retrieve_rerank_ms"] = (time.perf_counter() - started) * 1000
        assert documents and "17 days" in documents[0].page_content
        assert all(str(doc.metadata["tenant_id"]) == str(tenant) for doc in documents)
        assert all("reranker_error" not in doc.metadata for doc in documents)
        assert counts["http_rerank"] == 1 and counts["http_embeddings"] <= 3
        context = "\n".join(doc.page_content for doc in documents)
        started = time.perf_counter()
        chunks = []
        async for content, _reasoning in llm.chat_stream(
            [LLMMessage(role=LLMRole.SYSTEM, content="Answer using only the supplied evidence, in one short sentence."),
             LLMMessage(role=LLMRole.USER,
                        content=f"Evidence:\n{context}\nQuestion: What is the approved Ragvia audit retention period?")],
            temperature=0, max_tokens=768 if llm.model_name == "glm-5.3-flash" else 48,
        ):
            if not chunks:
                stages["provider_first_content_ms"] = (time.perf_counter() - started) * 1000
            chunks.append(content)
        stages["answer_complete_ms"] = (time.perf_counter() - started) * 1000
        answer = "".join(chunks)
        assert "17" in answer and "day" in answer.lower() and counts["http_completions"] == 1
        return {"passed": True, "stages": stages, "provider_counts": dict(counts), "chunks": 3,
                "embedding_dimensions": 1024, "answer_hash": digest(answer), "answer_chars": len(answer),
                "fact_verified": True, "storage_readback_verified": True, "auth_verified": True}
    finally:
        await llm.aclose()
        await close_http_client_pool()


def run_live(args) -> dict[str, Any]:
    sys.path.insert(0, str(args.source_root.resolve()))
    # Load configured credentials before the fixture disables .env loading.
    from app.infrastructure.config import settings
    from app.infrastructure.http.environment import ensure_local_no_proxy

    assert not settings.LLM_MOCK_ENABLED
    assert settings.LLM_MODEL == "glm-4-flash-250414" or (
        settings.LLM_MODEL == "glm-5.3-flash" and settings.LLM_API_BASE.rstrip("/") == "https://api.site/v1"
    )
    assert settings.EMBEDDING_MODEL == "embedding-2" and settings.RERANKER_MODEL == "rerank"
    assert settings.VECTOR_BACKEND == "milvus"
    ensure_local_no_proxy()
    logging.disable(logging.CRITICAL)
    from redis import Redis
    from sqlalchemy import event

    from scripts.perf.pstack_live_stack_bench import (
        Counters,
        count_methods,
        count_milvus_rpc_attempts,
        isolated_services,
        migrate,
    )

    report: dict[str, Any] = {"schema": "ragvia.wave3.live.v1", "passed": False, "cleanup_verified": False}
    try:
        with isolated_services(args) as (engine, redis, milvus, namespace):
            settings.MILVUS_COLLECTION_NAME = namespace + "_vectors"
            settings.MILVUS_BM25_COLLECTION_NAME = namespace + "_bm25"
            # Keep every optional Redis feature inside the fixture's cleanup prefix.
            for key in type(settings).model_fields:
                if key.endswith("_PREFIX") and ("REDIS" in key or "CACHE" in key):
                    if isinstance(getattr(settings, key), str):
                        setattr(settings, key, namespace + ":" + key.lower())
            settings.RERANKER_API_MAX_RETRIES = 0
            settings.EMBEDDING_API_MAX_RETRIES = 0
            settings.RERANKER_API_CACHE_ENABLED = False
            counters = Counters()
            event.listen(engine, "before_cursor_execute", counters.before_sql)
            try:
                migrate(args.source_root, engine)
                from app.infrastructure.database.connection import engine as app_engine

                event.listen(app_engine, "before_cursor_execute", counters.before_sql)
                counters.reset()
                with count_milvus_rpc_attempts(counters), count_methods(Redis, ("execute_command",), counters.redis):
                    report.update(asyncio.run(live_pipeline(engine, redis, milvus, namespace)))
                report["counts"] = counters.snapshot()
            except Exception as exc:
                report["error_type"] = type(exc).__name__
                report["error_frames"] = [{"file": Path(frame.filename).name, "line": frame.lineno,
                                            "function": frame.name} for frame in traceback.extract_tb(exc.__traceback__)]
            finally:
                event.remove(engine, "before_cursor_execute", counters.before_sql)
        report["cleanup_verified"] = True
    except Exception as exc:
        report["error_type"] = type(exc).__name__
    return report


def compare(args) -> dict[str, Any]:
    all_runs: dict[str, list[dict]] = {"before": [], "after": []}
    profiles = {}
    with tempfile.TemporaryDirectory(prefix="ragvia-wave3-results-") as temp:
        def execute_worker(side: str, source: Path, label: str, *, profile: bool = False) -> dict:
            target = Path(temp) / f"{side}-{label}.json"
            command = [sys.executable, "-X", "utf8", str(Path(__file__).resolve()), "--worker",
                       "--source-root", str(source), "--output", str(target)]
            if args.stack:
                command.extend(["--stack", "--postgres-container", args.postgres_container,
                                "--pg-port", str(args.pg_port), "--redis-url", args.redis_url,
                                "--milvus-uri", args.milvus_uri])
            if profile:
                command.append("--profile")
            completed = subprocess.run(command, cwd=ROOT, capture_output=True, timeout=240)
            if completed.returncode:
                # Never echo a provider error body or credential-bearing traceback.
                raise RuntimeError(f"{side} worker failed with exit {completed.returncode}; no report produced")
            return json.loads(target.read_text(encoding="utf-8"))

        for repeat in range(args.repeats):
            for side, source in (("before", args.baseline), ("after", args.source_root)):
                all_runs[side].append(execute_worker(side, source, str(repeat)))
                print(f"Completed {side} round {repeat + 1}/{args.repeats}", flush=True)
        if args.profile:
            for side, source in (("before", args.baseline), ("after", args.source_root)):
                profiles[side] = execute_worker(side, source, "profile", profile=True)
                print(f"Completed separate {side} profile", flush=True)
    summary = {}
    for name in all_runs["before"][0]["cases"]:
        samples = {side: [run["cases"][name] for run in runs] for side, runs in all_runs.items()}
        hashes = {row["output_hash"] for rows in samples.values() for row in rows}
        assert len(hashes) == 1, f"Output parity failed: {name}"
        summary[name] = {"parity": True}
        for side, rows in samples.items():
            times = [row["elapsed_ms"] for row in rows]
            latency = [value for row in rows for value in row["latencies_ms"]]
            summary[name][side] = {"p50_ms": statistics.median(latency), "p95_ms": percentile(latency, 0.95),
                                   "elapsed_median_ms": statistics.median(times), "range_ms": [min(times), max(times)],
                                   "throughput_per_sec": statistics.median([row["completed"] * 1000 / row["elapsed_ms"]
                                                                           for row in rows]),
                                   "counts_per_round": [row["counts"] for row in rows], "errors": 0}
        summary[name]["speedup"] = (summary[name]["before"]["elapsed_median_ms"] /
                                    summary[name]["after"]["elapsed_median_ms"])
    return {"schema": "ragvia.wave3.v1", "repeats": args.repeats, "summary": summary,
            "runs": all_runs, "profiles": profiles}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", type=Path, default=ROOT)
    parser.add_argument("--baseline", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--worker", action="store_true")
    parser.add_argument("--profile", action="store_true")
    parser.add_argument("--stack", action="store_true")
    parser.add_argument("--live", action="store_true")
    parser.add_argument("--postgres-container", default="ragvia-local-preview-postgres-recovery")
    parser.add_argument("--pg-port", type=int, default=55590)
    parser.add_argument("--redis-url", default="redis://127.0.0.1:6379/0")
    parser.add_argument("--milvus-uri", default="http://127.0.0.1:19530")
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("repeats must be positive")
    if args.live:
        report = run_live(args)
    else:
        report = compare(args) if args.baseline is not None else run_worker(args)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Report: {args.output}", flush=True)
    return 1 if args.live and not report["passed"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
