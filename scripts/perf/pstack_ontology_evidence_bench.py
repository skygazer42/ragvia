"""Compare ontology evidence reads against a source snapshot on disposable PostgreSQL.

Use --baseline-root pointing at an unpacked git archive of app/ and scripts/.
Each side runs a fresh process with the same Python, data and JWT settings.
Concepts use the published shortcut. Object requests use a fixed planner response.
Both exercise the real ASGI route, JWT, authorization and source validation.
"""

import argparse
import asyncio
import cProfile
import hashlib
import json
import os
import re
import secrets
import statistics
import subprocess
import sys
import time
import tracemalloc
from datetime import UTC, datetime
from pathlib import Path
from unittest.mock import patch
from uuid import UUID

ROOT = Path(__file__).resolve().parents[2]
DATASET = UUID(int=9701)
WORKSPACE = UUID(int=9702)
VERSION = UUID(int=9703)
POLICY = UUID(int=9704)
CHUNK = UUID(int=9705)
POLICY_TEXT = "设备 E-102 的保养应每月进行一次。"
QUESTION = "请说明月度维保制度的要求。"
OBSERVED = datetime(2026, 12, 1, tzinfo=UTC)
LOOKUPS = {"key_hit": "E-102", "key_miss": "E-987654321", "key_recent": "E-1000001"}
SCOPE = [DATASET, *(UUID(int=50_000 + i) for i in range(19))]
CASES = {"policy": 1, "policy_concurrent": 4, "auto_many": 1, "object_selection": 0, **dict.fromkeys(LOOKUPS, 1)}


def seed(engine, count, *, dense=False):
    from sqlalchemy import text
    from sqlalchemy.orm import Session

    import app.models.registry  # noqa: F401
    from app.infrastructure.database.connection import Base
    from app.models.datasets.records import Dataset
    from app.models.documents.records import Document, DocumentChunk
    from app.models.identity.workspaces import Tenant, TenantMember
    from app.models.knowledge_graph.enterprise_ontology import (
        EnterpriseOntology,
        EnterpriseOntologyDataset,
        EnterpriseOntologyDocument,
        EnterpriseOntologyVersion,
    )
    from app.rag.kg.enterprise_ontology.activation import switch_dataset_version
    from app.rag.kg.enterprise_ontology.definition import OntologyDefinition
    from app.rag.kg.enterprise_ontology.documents import save_document_evidence
    from app.rag.kg.enterprise_ontology.preview import ChunkPreview, PreviewEntity, chunk_source_hash
    from app.rag.kg.extraction.evidence import EvidenceSpan
    from scripts.perf.pstack_ontology_chain_bench import ACTOR, TENANT

    models = (
        Tenant,
        TenantMember,
        Dataset,
        Document,
        DocumentChunk,
        EnterpriseOntology,
        EnterpriseOntologyVersion,
        EnterpriseOntologyDataset,
        EnterpriseOntologyDocument,
    )
    Base.metadata.create_all(engine, tables=[model.__table__ for model in models])
    definition = OntologyDefinition.model_validate(
        {
            "schema_version": 1,
            "ontology": "maintenance",
            "object_types": {"equipment": {"key": ["id"], "properties": {"id": "string"}}},
            "concepts": {"schedule": {"label": "月度维保", "description": "保养周期", "sources": [str(POLICY)]}},
        }
    ).model_dump(mode="json", by_alias=True)
    with Session(engine, expire_on_commit=False) as db:
        db.add(Tenant(id=TENANT, name="evidence"))
        db.add(TenantMember(tenant_id=TENANT, user_id=ACTOR, role="owner", is_active=True))
        dataset = Dataset(id=DATASET, tenant_id=TENANT, owner_id="publisher", name="manuals")
        workspace = EnterpriseOntology(
            id=WORKSPACE, tenant_id=TENANT, code="maintenance", draft=definition, created_by=ACTOR
        )
        db.add_all([dataset, workspace])
        db.flush()
        version = EnterpriseOntologyVersion(
            id=VERSION, ontology_id=WORKSPACE, number=1, draft_revision=1, definition=definition, created_by=ACTOR
        )
        document = Document(
            id=POLICY,
            tenant_id=TENANT,
            dataset_id=DATASET,
            filename="schedule.md",
            file_path="schedule.md",
            file_type="md",
            file_size=len(POLICY_TEXT.encode()),
            status="completed",
            publication_status="published",
            updated_at=OBSERVED,
            doc_metadata={"effective_at": "2025-01-01"},
        )
        db.add_all([document, version])
        db.flush()
        chunk = DocumentChunk(
            id=CHUNK,
            tenant_id=TENANT,
            document_id=POLICY,
            chunk_index=0,
            content=POLICY_TEXT,
            page_number=1,
            doc_metadata={},
        )
        db.add(chunk)
        db.flush()
        span = EvidenceSpan(quote=POLICY_TEXT, start_char=0, end_char=len(POLICY_TEXT), source="quote")
        preview = ChunkPreview(
            document_id=POLICY,
            chunk_id=CHUNK,
            page=1,
            source_hash=chunk_source_hash(chunk),
            entities=[PreviewEntity(id="eq", name="E-102", object_type="equipment", evidence=span)],
        )
        save_document_evidence(
            db, tenant_id=TENANT, document=document, version_id=VERSION, pipeline_hash="legacy", previews=[preview]
        )
        switch_dataset_version(db, dataset, workspace, version, account_id=ACTOR)

    # Model incremental ingestion of short records sharing a standard acknowledgement.
    note = "巡检已记录，状态正常。"
    source_hash = chunk_source_hash(DocumentChunk(content=note, page_number=1, doc_metadata={}))
    params = dict(count=count - 1, tenant=TENANT, dataset=DATASET, version=VERSION, note=note, fingerprint=source_hash)
    with engine.begin() as conn:
        conn.execute(
            text("""
            INSERT INTO documents (id, tenant_id, dataset_id, filename, file_path, file_type,
                                   file_size, status, publication_status, processing_attempts, updated_at, metadata)
            SELECT md5(i::text)::uuid, :tenant, :dataset, i || '.md', i || '.md', 'md',
                   octet_length(CAST(:note AS text)), 'completed', 'published', 0,
                   timestamptz '2026-12-01' + i * interval '1 second', '{}'::jsonb
            FROM generate_series(1, :count) AS i
        """),
            params,
        )
        conn.execute(
            text("""
            INSERT INTO document_chunks (id, tenant_id, document_id, chunk_index, content, page_number, metadata)
            SELECT md5('chunk' || i)::uuid, :tenant, md5(i::text)::uuid, 0, :note, 1, '{}'::jsonb
            FROM generate_series(1, :count) AS i
        """),
            params,
        )
        conn.execute(
            text("""
            INSERT INTO enterprise_ontology_documents (version_id, document_id, pipeline_hash, tenant_id, dataset_id, chunks)
            SELECT :version, md5(i::text)::uuid, 'legacy', :tenant, :dataset, jsonb_build_array(
                jsonb_build_object('document_id', md5(i::text)::uuid, 'chunk_id', md5('chunk' || i)::uuid,
                                   'page', 1, 'source_hash', CAST(:fingerprint AS text)))
            FROM generate_series(1, :count) AS i
        """),
            params,
        )
        conn.exec_driver_sql(
            "CREATE INDEX ix_document_chunks_tenant_document_chunk_index "
            "ON document_chunks (tenant_id, document_id, chunk_index)"
        )
        if dense:
            _seed_equipment(conn, count)
        for table in ("documents", "document_chunks", "enterprise_ontology_documents"):
            conn.exec_driver_sql(f"ANALYZE {table}")
            assert conn.exec_driver_sql(f"SELECT count(*) FROM {table}").scalar_one() == count


def _seed_equipment(conn, count):
    """Every document names a different device. Preserve the oldest policy as the late hit."""
    from sqlalchemy import text

    from app.models.documents.records import DocumentChunk
    from app.rag.kg.enterprise_ontology.preview import chunk_source_hash

    conn.exec_driver_sql("CREATE TEMP TABLE readings (i int, key text, note text, fingerprint text) ON COMMIT DROP")
    for start in range(1, count, 1000):
        batch = []
        for index in range(start, min(start + 1000, count)):
            key = f"E-{1_000_000 + count - index}"
            note = f"巡检记录，设备 {key} 已完成日常保养。"
            fingerprint = chunk_source_hash(DocumentChunk(content=note, page_number=1, doc_metadata={}))
            batch.append({"i": index, "key": key, "note": note, "fingerprint": fingerprint})
        conn.execute(text("INSERT INTO readings VALUES (:i, :key, :note, :fingerprint)"), batch)
    conn.exec_driver_sql(
        "UPDATE document_chunks c SET content=r.note FROM readings r WHERE c.id=md5('chunk'||r.i)::uuid"
    )
    conn.exec_driver_sql("""
        UPDATE enterprise_ontology_documents d
        SET chunks = jsonb_build_array(d.chunks->0 || jsonb_build_object(
            'source_hash', r.fingerprint,
            'entities', jsonb_build_array(jsonb_build_object(
                'object_type', 'equipment', 'id', 'eq', 'name', r.key,
                'evidence', jsonb_build_object('start_char', 0, 'end_char', length(r.note),
                                               'quote', r.note, 'source', 'quote')
            ))
        ))
        FROM readings r WHERE d.document_id=md5(r.i::text)::uuid
    """)
    conn.exec_driver_sql("CREATE EXTENSION IF NOT EXISTS pg_trgm")
    conn.exec_driver_sql(
        "CREATE INDEX ix_document_chunks_content_trgm_active ON document_chunks "
        "USING GIN (content gin_trgm_ops) WHERE disabled_at IS NULL"
    )
    assert (
        conn.exec_driver_sql("""
        SELECT count(*) FROM enterprise_ontology_documents d JOIN document_chunks c ON c.document_id=d.document_id
        WHERE d.chunks->0->'entities'->0->>'object_type'='equipment'
          AND d.chunks->0->'entities'->0->'evidence'->>'quote'=c.content
    """).scalar_one()
        == count
    )


def _bind_scope(engine):
    from sqlalchemy.orm import Session

    from app.models.datasets.records import Dataset
    from app.models.knowledge_graph.enterprise_ontology import EnterpriseOntologyDataset
    from scripts.perf.pstack_ontology_chain_bench import TENANT

    with Session(engine) as db:
        for i, key in enumerate(SCOPE[1:]):
            db.add(Dataset(id=key, tenant_id=TENANT, name=f"manual-{i}", owner_id="publisher"))
        db.flush()
        for key in SCOPE[1:]:
            db.add(
                EnterpriseOntologyDataset(
                    dataset_id=key, tenant_id=TENANT, version_id=VERSION, updated_by="publisher", updated_at=OBSERVED
                )
            )
        db.commit()


def worker(args):
    sys.path.insert(0, str(args.source_root))
    from sqlalchemy import create_engine, event, text
    from sqlalchemy.orm import Session

    from app.infrastructure.config import settings
    from app.models.knowledge_graph.enterprise_ontology import EnterpriseOntologyVersion
    from app.rag.kg.enterprise_ontology import consumption
    from app.rag.kg.enterprise_ontology.definition import OntologyDefinition
    from scripts.perf.pstack_ontology_chain_bench import ACTOR, BASE, TENANT, api_client, digest
    from scripts.perf.pstack_wave6_bench import dbapi_counts

    assert Path(consumption.__file__).resolve().is_relative_to(args.source_root.resolve())
    assert settings.AUTH_MODE == "jwt" and not settings.LOCAL_DEV_TENANT_BOOTSTRAP_ENABLED
    engine = create_engine(os.environ["DATABASE_URL"], pool_pre_ping=settings.DB_POOL_PRE_PING)
    if engine.url.host != "127.0.0.1" or not re.fullmatch(r"ragvia_wave5_[0-9a-f]{32}", engine.url.database):
        raise ValueError("Expected a local disposable database")
    with Session(engine) as db:
        definition = OntologyDefinition.model_validate(db.get(EnterpriseOntologyVersion, VERSION).definition)
        ids = list(db.scalars(text("SELECT id FROM documents ORDER BY updated_at DESC LIMIT 255")))
    request = consumption.OntologyQuestion(question=QUESTION, dataset_ids=[DATASET], observed_at=OBSERVED)
    selected = request.model_copy(update={"document_ids": list(dict.fromkeys([*ids, POLICY]))})
    plan = consumption.QuestionPlan(object_type="equipment", business_key="E-102", include_documents=True)

    def citations():
        with Session(engine, autoflush=False) as db:
            result, errors = consumption.read_ontology_citations(
                db,
                tenant_id=TENANT,
                account_id=ACTOR,
                version_id=VERSION,
                request=selected,
                plan=plan,
                definition=definition,
                observed_at=OBSERVED,
            )
            assert not errors and len(result) == 1 and result[0].chunk_id == CHUNK
            return [result[0].model_dump(mode="json")]

    class Planner:
        async def chat_with_schema(self, messages, **_options):
            [key] = [key for key in LOOKUPS.values() if key in messages[-1].content]
            return {"object_type": "equipment", "business_key": key, "include_documents": True}

        async def aclose(self):
            pass

    async def planner_factory():
        return Planner()

    output = {}
    with (
        api_client(engine) as (client, runner, headers),
        patch("app.api.v1.knowledge_graph.enterprise_ontology.create_llm_client", planner_factory),
    ):

        async def ask(n, question, case):
            body = {"question": question, "observed_at": OBSERVED.isoformat()}
            endpoint = f"{BASE}/datasets/{DATASET}/ask"
            if case == "auto_many":
                body["dataset_ids"] = [str(key) for key in SCOPE]
                endpoint = f"{BASE}/ask"
            return await asyncio.gather(*(client.post(endpoint, headers=headers, json=body) for _ in range(n)))

        for name in args.cases:
            concurrency = CASES[name]
            question = f"请查设备 {LOOKUPS[name]} 的原文依据。" if name in LOOKUPS else QUESTION

            def run(n=concurrency, query=question, case=name):
                return runner.run(ask(n, query, case)) if n else citations()

            def verify(rows, n=concurrency, case=name):
                if not n:
                    assert rows[0]["evidence"]["quote"] == POLICY_TEXT
                    return digest(rows)
                assert len(rows) == n
                for response in rows:
                    assert response.status_code == 200, response.text[:400]
                    body = response.json()
                    assert body["ontology_version_id"] == str(VERSION)
                    if case in LOOKUPS:
                        assert body["plan"]["business_key"] == LOOKUPS[case] and body["plan"]["include_documents"]
                        if case == "key_miss":
                            assert body["citations"] == [] and body["unavailable"] == ["未找到可核验的文档证据"]
                            continue
                        if case == "key_recent":
                            [citation] = body["citations"]
                            assert not body["unavailable"] and LOOKUPS[case] in citation["evidence"]["quote"]
                            assert citation["evidence"]["quote"] in body["answer"]
                            assert citation["document_id"] == str(ids[0])
                            continue
                    else:
                        assert body["plan"]["concept_ids"] == ["schedule"]
                    assert not body["unavailable"]
                    [citation] = body["citations"]
                    assert citation["chunk_id"] == str(CHUNK) and citation["document_id"] == str(POLICY)
                    assert citation["evidence"]["quote"] == POLICY_TEXT and POLICY_TEXT in body["answer"]
                return digest([response.json() for response in rows])

            expected = verify(run())
            samples, cpu = [], []
            for _ in range(args.iterations):
                cpu_start = time.process_time_ns()
                start = time.perf_counter_ns()
                rows = run()
                samples.append((time.perf_counter_ns() - start) / 1e6)
                cpu.append((time.process_time_ns() - cpu_start) / 1e6)
                assert verify(rows) == expected
            entry = {"ms": samples, "process_cpu_ms": cpu, "digest": expected}
            if args.diagnostic:
                counts = []

                def count(_conn, cursor, *_args):
                    counts.append(cursor.rowcount)

                event.listen(engine, "after_cursor_execute", count)
                try:
                    with dbapi_counts() as driver:
                        assert verify(run()) == expected
                finally:
                    event.remove(engine, "after_cursor_execute", count)
                entry.update(statements=len(counts), max_rows=max(counts), driver=driver)
                if concurrency != 4:
                    profile = cProfile.Profile()
                    assert verify(profile.runcall(run)) == expected
                    profile.dump_stats(str(args.output.with_suffix(f".{name}.prof")))
                    tracemalloc.start()
                    assert verify(run()) == expected
                    entry["peak_bytes"] = tracemalloc.get_traced_memory()[1]
                    tracemalloc.stop()
            output[name] = entry
    assert engine.pool.checkedout() == 0
    engine.dispose()
    args.output.write_text(json.dumps(output), encoding="utf-8")


def compare(args):
    sys.path.insert(0, str(ROOT))
    from scripts.perf.pstack_wave5_bench import isolated_database

    report = {"documents": args.documents, "pairs": args.pairs, "dense": args.dense, "runs": [], "summary": {}}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with isolated_database(args.container, args.port) as (engine, cleanup):
        seed(engine, args.documents, dense=args.dense)
        if "auto_many" in args.cases:
            _bind_scope(engine)
        print(f"Prepared {args.documents} documents, chunks and evidence rows", flush=True)
        env = dict(os.environ, DATABASE_URL=engine.url.render_as_string(hide_password=False))
        for pair in range(args.pairs):
            sides = [("before", args.baseline_root), ("after", ROOT)]
            for side, source in sides[::-1] if pair % 2 else sides:
                hashes = {
                    name: hashlib.sha256((source / name).read_bytes()).hexdigest()
                    for name in (
                        "app/rag/kg/enterprise_ontology/consumption.py",
                        "app/rag/kg/enterprise_ontology/documents.py",
                        "app/rag/kg/enterprise_ontology/activation.py",
                        "app/services/documents/read_scope.py",
                        "app/api/v1/knowledge_graph/enterprise_ontology.py",
                    )
                }
                assert hashes == report.setdefault("source_hashes", {}).setdefault(side, hashes)
                path = args.output.with_suffix(f".{pair}.{side}.json")
                cmd = [
                    sys.executable,
                    "-B",
                    "-X",
                    "utf8",
                    str(Path(__file__).resolve()),
                    "--source-root",
                    str(source),
                    "--output",
                    str(path),
                    "--iterations",
                    str(args.iterations),
                    "--cases",
                    *args.cases,
                ]
                if pair == args.pairs - 1:
                    cmd.append("--diagnostic")
                subprocess.run(cmd, env=env, check=True)
                result = json.loads(path.read_text(encoding="utf-8"))
                report["runs"].append({"side": side, "pair": pair, "cases": result})
                print(pair, side, {name: data["ms"] for name, data in result.items()}, flush=True)
    report["cleanup"] = cleanup
    for name in report["runs"][0]["cases"]:
        assert len({row["cases"][name]["digest"] for row in report["runs"]}) == 1
        summary = {}
        for side in ("before", "after"):
            samples = [ms for row in report["runs"] if row["side"] == side for ms in row["cases"][name]["ms"]]
            summary[side] = {"median_ms": statistics.median(samples), "min_ms": min(samples), "max_ms": max(samples)}
        report["summary"][name] = summary
    report["failures"] = 0
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report["summary"], indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline-root", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--source-root", type=Path)
    parser.add_argument("--diagnostic", action="store_true")
    parser.add_argument("--dense", action="store_true", help="Seed a different equipment identifier in every document")
    parser.add_argument(
        "--cases", choices=CASES, nargs="+", default=["policy", "policy_concurrent", "object_selection"]
    )
    parser.add_argument("--documents", type=int, default=100_000)
    parser.add_argument("--iterations", type=int, default=2)
    parser.add_argument("--pairs", type=int, default=5)
    parser.add_argument("--container", default="ragvia-local-preview-postgres-recovery")
    parser.add_argument("--port", type=int, default=55590)
    args = parser.parse_args()
    if min(args.documents, args.iterations, args.pairs) < 1:
        parser.error("Counts must be positive")
    os.environ.update(
        MIMIRQ_OPENAPI_EXPORT="1",
        SECRET_KEY=secrets.token_urlsafe(48),
        AUTH_MODE="jwt",
        LOCAL_DEV_TENANT_BOOTSTRAP_ENABLED="false",
        JWT_TENANT_CLAIM="tenant_id",
        JWT_ENFORCE_TENANT_HEADER_MATCH="true",
    )
    if args.source_root:
        worker(args)
    elif args.baseline_root:
        if "key_recent" in args.cases and (not args.dense or args.documents < 2):
            parser.error("key_recent requires --dense and at least two documents")
        compare(args)
    else:
        parser.error("Supply --baseline-root")
