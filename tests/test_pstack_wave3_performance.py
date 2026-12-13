"""Offline regression coverage for Wave 3; real providers are explicitly opt-in."""

import asyncio
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4

import httpx
import pytest
from sqlalchemy import create_engine, event, select
from sqlalchemy.orm import Session

ROOT = Path(__file__).resolve().parents[1]


class CountingEmbedding:
    dimension = 2
    model = "fixture"
    base_url = "https://embedding.invalid/embeddings"

    def __init__(self) -> None:
        self.calls = []

    def encode(self, texts):
        self.calls.append(list(texts))
        return [[float(len(text)), 1.0] for text in texts]

    async def aencode(self, texts):
        return self.encode(texts)


@pytest.mark.parametrize("asynchronous", [False, True])
def test_embedding_coalesces_exact_duplicates_and_restores_independent_rows(monkeypatch, asynchronous):
    from app.rag.embedding import adapter as module

    monkeypatch.setattr(module.settings, "EMBEDDING_CACHE_ENABLED", False)
    model = CountingEmbedding()
    adapter = module.LangChainEmbeddingsAdapter(model, normalize=False)
    texts = ["alpha", "beta", "alpha", " alpha", "beta"]
    result = (asyncio.run(adapter.aembed_documents(texts)) if asynchronous else adapter.embed_documents(texts))
    assert result == [[5.0, 1.0], [4.0, 1.0], [5.0, 1.0], [6.0, 1.0], [4.0, 1.0]]
    assert model.calls == [["alpha", "beta", " alpha"]]
    result[0][0] = 0
    assert result[2] == [5.0, 1.0]


def test_reranker_borrows_one_transport_with_request_local_credentials(monkeypatch):
    from app.rag.retrieval.reranking import base as module
    from app.rag.retrieval.reranking.api import OpenAIReranker

    requests = []

    def respond(request):
        requests.append(request)
        return httpx.Response(200, headers={"Set-Cookie": "provider-session=private; Path=/"},
                              json={"results": [{"index": 0, "relevance_score": 0.25}]})

    client = httpx.Client(transport=httpx.MockTransport(respond), follow_redirects=True)
    pool = SimpleNamespace(get_external_sync_client=lambda: client)
    monkeypatch.setattr(module, "get_http_client_pool", lambda: pool, raising=False)
    monkeypatch.setattr(module.settings, "RERANKER_API_RATE_LIMIT_QPS", 0)
    monkeypatch.setattr(module.settings, "RERANKER_API_MAX_RETRIES", 0)

    def unexpected_transport(**_kwargs):
        pytest.fail("A rerank invocation constructed its own HTTP transport")

    monkeypatch.setattr(module.httpx, "Client", unexpected_transport)
    try:
        rerankers = [OpenAIReranker(model_name="fixture", api_key=key, base_url="https://rerank.invalid/rerank")
                     for key in ("first-fixture-key", "second-fixture-key")]
        with ThreadPoolExecutor(max_workers=4) as threads:
            results = list(threads.map(lambda index: rerankers[index % 2].compute_score(
                "query", ["document"], normalize=False), range(8)))
        assert results == [[0.25]] * 8
        assert {request.headers["authorization"] for request in requests} == {
            "Bearer first-fixture-key", "Bearer second-fixture-key"}
        assert all("cookie" not in request.headers for request in requests)
        assert all("x-tenant-id" not in request.headers and "x-user-id" not in request.headers for request in requests)
        assert not client.is_closed and "authorization" not in client.headers
    finally:
        client.close()


def test_entity_ingestion_batches_lookups_and_writes_without_cross_tenant_reuse(monkeypatch):
    import app.models.registry  # noqa: F401
    from app.models.knowledge_graph.entities import KgEntity
    from app.rag.ingestion.indexing import indexer as module
    from app.types.indexing import IndexingOptions

    monkeypatch.setattr(module, "get_milvus_adapter", lambda **_kwargs: SimpleNamespace())
    engine = create_engine("sqlite://")
    KgEntity.__table__.create(engine)
    statements = []
    event.listen(engine, "before_cursor_execute", lambda _c, _cu, statement, *_args: statements.append(statement))
    options = IndexingOptions(entity_vector_enabled=False)
    tenant, other_tenant = uuid4(), uuid4()
    items = [{"name": f"Entity {index}", "normalized_name": f"entity-{index}", "type": "fixture"}
             for index in range(64)]
    try:
        with Session(engine, expire_on_commit=False) as db:
            other = module.Indexer(db).upsert_entities(tenant_id=other_tenant, entities=items, options=options)
            statements.clear()
            result = module.Indexer(db).upsert_entities(tenant_id=tenant, entities=items, options=options)
            assert len(result) == 64 and all(row.tenant_id == tenant for row in result)
            assert not {row.id for row in result} & {row.id for row in other}
            assert sum(statement.startswith("SELECT") for statement in statements) == 1
            assert sum(statement.startswith("INSERT") for statement in statements) == 1
            # Existing identities, enrichment, input order and first-write semantics survive batching.
            enriched = [{**row, "description": "new", "extra_data": {"kept": True}} for row in reversed(items)]
            enriched += [{**items[0], "description": "must not overwrite"}]
            again = module.Indexer(db).upsert_entities(tenant_id=tenant, entities=enriched, options=options)
            assert [row.id for row in again] == [row.id for row in reversed(result)]
            assert all(row.description == "new" and row.extra_data == {"kept": True} for row in again)
            assert len(db.scalars(select(KgEntity)).all()) == 128
    finally:
        engine.dispose()


def test_event_ingestion_batches_entity_identity_and_keeps_links_transactional(monkeypatch):
    import app.models.registry  # noqa: F401
    from app.models.knowledge_graph.entities import KgEntity, KgEventEntity, KgSourceEvent
    from app.rag.ingestion.indexing import indexer as module
    from app.types.indexing import EventEntityInput, EventInput, IndexingOptions

    monkeypatch.setattr(module, "get_milvus_adapter", lambda **_kwargs: SimpleNamespace())
    engine = create_engine("sqlite://")
    for model in (KgEntity, KgSourceEvent, KgEventEntity):
        model.__table__.create(engine)
    statements = []
    event.listen(engine, "before_cursor_execute", lambda _c, _cu, statement, *_args: statements.append(statement))
    tenant = uuid4()
    entities = [EventEntityInput(name=f"Entity {index}", normalized_name=f"entity-{index}", type="concept",
                                vector=[1.0], role="subject", evidence_quote="source evidence")
                for index in range(32)]
    events = [EventInput(title=f"Event {index}", content="body", summary="summary", document_id=None, chunk_id=None,
                         references={"pipeline_hash": "wave3"},
                         entities=[*entities, EventEntityInput(name=" ", normalized_name="", type="")])
              for index in range(2)]
    try:
        with Session(engine, expire_on_commit=False) as db:
            result = module.Indexer(db).index_events(tenant_id=tenant, events=events, commit=False,
                                                     options=IndexingOptions(event_vector_enabled=False,
                                                                             entity_vector_enabled=False))
            assert len(result.entities) == 32 and len(set(result.entity_ids)) == 32
            assert all(row.vector == [1.0] and row.tenant_id == tenant for row in result.entities)
            assert sum(statement.startswith("SELECT") for statement in statements) == 1
            links = db.scalars(select(KgEventEntity)).all()
            assert len(links) == 64 and {row.entity_id for row in links} == set(result.entity_ids)
            assert all(row.role == "subject" and row.extra_data["evidence_quote"] == "source evidence" for row in links)
            assert all(row.pipeline_hash == "wave3" for row in result.events)
            db.rollback()
            assert db.scalars(select(KgSourceEvent)).all() == db.scalars(select(KgEntity)).all() == []
            assert db.scalars(select(KgEventEntity)).all() == []
    finally:
        engine.dispose()


@pytest.mark.parametrize("status,expected_calls", [(401, 1), (429, 2), (503, 2), (302, 1)])
def test_pooled_reranker_keeps_retry_redirect_timeout_and_failure_contracts(monkeypatch, status, expected_calls):
    from app.rag.retrieval.reranking import base as module
    from app.rag.retrieval.reranking.api import OpenAIReranker

    requests = []

    def respond(request):
        requests.append(request)
        code = status if len(requests) == 1 else 200
        return httpx.Response(code, headers={"Location": "https://elsewhere.invalid/rerank"},
                              json={"results": [{"index": 0, "relevance_score": 0.5}]})

    with httpx.Client(transport=httpx.MockTransport(respond), follow_redirects=True) as client:
        monkeypatch.setattr(module, "get_http_client_pool", lambda: SimpleNamespace(get_external_sync_client=lambda: client))
        monkeypatch.setattr(module.settings, "RERANKER_API_MAX_RETRIES", 1)
        monkeypatch.setattr(module.settings, "RERANKER_API_RATE_LIMIT_QPS", 0)
        monkeypatch.setattr(module.settings, "RERANKER_API_RETRY_BACKOFF_SEC", 0)
        reranker = OpenAIReranker(model_name="fixture", api_key="fixture", base_url="https://rerank.invalid", timeout=2)
        if status in {401, 302}:
            with pytest.raises(httpx.HTTPStatusError):
                reranker.compute_score("query", ["doc"], normalize=False)
            assert reranker._cb_failures == 1
        else:
            assert reranker.compute_score("query", ["doc"], normalize=False) == [0.5]
            assert reranker._cb_failures == 0
        assert len(requests) == expected_calls
        assert all(request.url.host == "rerank.invalid" and request.extensions["timeout"]["read"] == 2
                   for request in requests)


def test_embedding_duplicates_keep_cache_hit_corruption_and_failure_policies(monkeypatch):
    from redis.exceptions import RedisError

    from app.rag.embedding import adapter as module

    model = CountingEmbedding()
    adapter = module.LangChainEmbeddingsAdapter(model, normalize=False)
    writes, metrics = [], []
    monkeypatch.setattr(module.settings, "EMBEDDING_CACHE_ENABLED", True)
    monkeypatch.setattr(module, "_get_redis_client", lambda: SimpleNamespace(
        mget=lambda keys: [b"[5.0,1.0]", b"bad json", None, None],
        pipeline=lambda **_kwargs: (_ for _ in ()).throw(RedisError("fixture cache write failure"))))
    monkeypatch.setattr(module, "_invalidate_redis_client", lambda: writes.append("invalidated"))
    monkeypatch.setattr(module, "_log_cache_metrics", lambda **values: metrics.append(values))
    result = adapter.embed_documents(["alpha", "beta", "beta", "alpha"])
    assert result == [[5.0, 1.0], [4.0, 1.0], [4.0, 1.0], [5.0, 1.0]]
    assert model.calls == [["beta", "alpha"]] and writes == ["invalidated"]
    assert metrics == [{"op": "documents", "total": 4, "hits": 1, "misses": 3, "corrupt": 1}]


@pytest.mark.skipif(os.environ.get("MIMIRQ_WAVE3_LIVE_TESTS") != "1", reason="Explicit opt-in for bounded Zhipu calls")
def test_live_wave3_pipeline(tmp_path):
    output = tmp_path / "wave3-live.json"
    completed = subprocess.run([sys.executable, "-X", "utf8", str(ROOT / "scripts/perf/pstack_wave3_bench.py"),
                                "--live", "--output", str(output)], cwd=ROOT, capture_output=True, timeout=240)
    assert completed.returncode == 0, "Live smoke failed; inspect its credential-free report"
    report = json.loads(output.read_text(encoding="utf-8"))
    assert report["passed"] and report["cleanup_verified"] and report["auth_verified"]
    assert report["fact_verified"] and report["embedding_dimensions"] == 1024
    assert report["provider_counts"]["http_rerank"] == report["provider_counts"]["http_completions"] == 1
