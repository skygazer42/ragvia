"""Four-hop ontology citation fixtures and snapshot performance comparisons."""

import argparse
import cProfile
import hashlib
import json
import math
import os
import re
import secrets
import statistics
import subprocess
import sys
import time
import tracemalloc
from collections import defaultdict
from contextlib import contextmanager
from datetime import UTC, datetime, timedelta
from pathlib import Path
from unittest.mock import patch
from uuid import UUID

ROOT = Path(__file__).resolve().parents[2]
PATH = [f"hop_{index}" for index in range(4)]
DATASET = UUID(int=9300)
WORKSPACE = UUID(int=9400)
VERSION = UUID(int=9401)
CASES = ("path_simple", "path_missing", "path_late", "api_missing", "api_late")


def path_definition():
    from app.rag.kg.enterprise_ontology.definition import OntologyDefinition

    return OntologyDefinition.model_validate({
        "schema_version": 1,
        "ontology": "path_scaling",
        "object_types": {f"node_{index}": {"key": ["id"], "properties": {"id": "string"}} for index in range(5)},
        "relations": {f"hop_{index}": {"from": f"node_{index}", "to": f"node_{index + 1}",
            "cardinality": "many_to_many"} for index in range(4)},
    })


def edge_source(index, subject, predicate, target, *, document_id=None):
    from app.models.documents.records import DocumentChunk
    from app.rag.kg.enterprise_ontology.consumption import _CitationSource
    from app.rag.kg.enterprise_ontology.metadata import GroundedValue
    from app.rag.kg.enterprise_ontology.preview import ChunkPreview, PreviewEntity, PreviewRelation
    from app.rag.kg.extraction.evidence import EvidenceSpan

    text = f"{subject[0]} {subject[1]} {predicate} {target[0]} {target[1]}"
    evidence = EvidenceSpan(quote=text, start_char=0, end_char=len(text), source="quote")
    entities = [
        PreviewEntity(id=ident, name=key, object_type=kind, evidence=evidence, key_fields=["id"],
            attributes={"id": [GroundedValue(value=key, value_type="string", evidence=evidence)]})
        for ident, (kind, key) in zip(("source", "target"), (subject, target), strict=True)
    ]
    chunk = DocumentChunk(id=UUID(int=100000 + index), document_id=document_id or UUID(int=200000 + index),
        chunk_index=index, content=text, page_number=index + 1)
    preview = ChunkPreview(document_id=chunk.document_id, chunk_id=chunk.id, page=chunk.page_number,
        entities=entities, relations=[PreviewRelation(subject_id="source", predicate=predicate,
            object_id="target", evidence=evidence)])
    return _CitationSource(preview, chunk, f"source-{chunk.document_id}.txt", "path-fixture", "applicable", {})


def path_fixture(branches=128, *, complete=False):
    sources = []
    for step in range(4):
        for _mention in range(branches if step < 3 else 1):
            source_key = f"key_{step}" if step < 3 else "unconnected"
            sources.append(edge_source(len(sources), (f"node_{step}", source_key), f"hop_{step}",
                (f"node_{step + 1}", f"key_{step + 1}"), document_id=UUID(int=300000 + step)))
    expected = []
    if complete:
        for step in range(4):
            source = edge_source(len(sources), (f"node_{step}", "key_0" if step == 0 else f"live_{step}"),
                f"hop_{step}", (f"node_{step + 1}", f"live_{step + 1}"),
                document_id=UUID(int=300004 + step))
            sources.append(source)
            expected.append(source.cite(source.preview.relations[0].evidence))
    return path_definition(), sources, expected


def signature(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def prepare_database(engine, branches):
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
    from app.rag.kg.enterprise_ontology.documents import save_document_evidence
    from scripts.perf.pstack_ontology_chain_bench import ACTOR, TENANT

    models = (Tenant, TenantMember, Dataset, Document, DocumentChunk, EnterpriseOntology,
        EnterpriseOntologyVersion, EnterpriseOntologyDataset, EnterpriseOntologyDocument)
    Base.metadata.create_all(engine, tables=[model.__table__ for model in models])
    definition, sources, expected = path_fixture(branches, complete=True)
    with Session(engine, expire_on_commit=False) as db:
        db.add(Tenant(id=TENANT, name="ontology-path-fixture"))
        db.add(TenantMember(tenant_id=TENANT, user_id=ACTOR, role="owner", is_active=True))
        db.add(Dataset(id=DATASET, tenant_id=TENANT, owner_id=ACTOR, name="path-fixture"))
        db.flush()
        db.add(EnterpriseOntology(id=WORKSPACE, tenant_id=TENANT, code=definition.ontology,
            draft=definition.model_dump(mode="json", by_alias=True), created_by=ACTOR))
        db.flush()
        db.add(EnterpriseOntologyVersion(id=VERSION, ontology_id=WORKSPACE, number=1, draft_revision=1,
            definition=definition.model_dump(mode="json", by_alias=True), created_by=ACTOR))
        db.flush()
        grouped = defaultdict(list)
        for source in sources:
            grouped[source.chunk.document_id].append(source)
        for index, (document_id, group) in enumerate(grouped.items()):
            document = Document(id=document_id, tenant_id=TENANT, dataset_id=DATASET,
                owner_id=ACTOR, filename=group[0].filename, file_path="path-fixture.txt", file_type="txt",
                file_size=sum(len(source.chunk.content.encode()) for source in group), status="completed",
                publication_status="published", updated_at=datetime(2026, 1, 1, tzinfo=UTC) - timedelta(seconds=index),
                doc_metadata={"active_pipeline_hash": "path-fixture", "effective_at": "2025-01-01"})
            db.add(document)
            db.flush()
            for source in group:
                source.chunk.tenant_id = TENANT
                source.chunk.doc_metadata = {"pipeline_hash": "path-fixture"}
                db.add(source.chunk)
            db.commit()
            save_document_evidence(db, tenant_id=TENANT, document=document, version_id=VERSION,
                pipeline_hash="path-fixture", previews=[source.preview for source in group])
        switch_dataset_version(db, db.get(Dataset, DATASET), db.get(EnterpriseOntology, WORKSPACE),
            db.get(EnterpriseOntologyVersion, VERSION), account_id=ACTOR)
    return {"documents": len(grouped), "chunks": len(sources), "expected_citations": len(expected)}


def persisted_fixture(engine, branches):
    from sqlalchemy import func, select
    from sqlalchemy.orm import Session

    from app.models.documents.records import Document, DocumentChunk
    from app.models.knowledge_graph.enterprise_ontology import EnterpriseOntologyDocument
    from app.rag.kg.enterprise_ontology.documents import current_document_previews

    with Session(engine) as db:
        chunks = db.scalar(select(func.count()).select_from(DocumentChunk))
        rows = db.execute(select(EnterpriseOntologyDocument, Document).join(Document,
            Document.id == EnterpriseOntologyDocument.document_id)).all()
        readable = sum(len(current_document_previews(db, row, document)) for row, document in rows)
    assert chunks == readable == 3 * branches + 5
    assert len(rows) == 8
    return {"chunks": chunks, "current_evidence_chunks": readable, "evidence_documents": len(rows)}


@contextmanager
def case(name, engine, branches):
    from app.rag.kg.enterprise_ontology import consumption
    from scripts.perf.pstack_ontology_chain_bench import BASE, api_client

    complete = name.endswith("late") or name == "path_simple"
    definition, sources, expected = path_fixture(0 if name == "path_simple" else branches, complete=complete)
    expected = [item.model_dump(mode="json") for item in expected]
    if name.startswith("path_"):
        def run():
            return consumption._path_citations(sources, definition, path=PATH,
                object_type="node_0", business_key="key_0")

        def check(result):
            citations, issue = result
            actual = [item.model_dump(mode="json") for item in citations]
            assert actual == expected and issue is None
            return signature({"citations": actual, "issue": issue})

        yield run, check
        return

    class Planner:
        async def chat_with_schema(self, *_args, **_kwargs):
            return {"object_type": "node_0", "business_key": "key_0", "relation_path": PATH, "include_documents": True}

        async def aclose(self):
            pass

    async def client_factory():
        return Planner()

    docs = list(dict.fromkeys(str(source.preview.document_id) for source in sources))
    with patch("app.api.v1.knowledge_graph.enterprise_ontology.create_llm_client", client_factory):
        with api_client(engine) as (client, runner, headers):
            def run():
                return runner.run(client.post(f"{BASE}/datasets/{DATASET}/ask", headers=headers, json={
                    "question": "Trace key_0 along hop_0, hop_1, hop_2, hop_3 with original evidence.",
                    "observed_at": "2026-12-01T12:00:00Z", "document_ids": docs,
                }))

            def check(response):
                assert response.status_code == 200, response.text
                body = response.json()
                assert body["ontology_version_id"] == str(VERSION)
                assert body["plan"]["relation_path"] == PATH
                assert body["citations"] == expected
                return signature(body)

            yield run, check


def controls(engine, branches):
    from sqlalchemy import update
    from sqlalchemy.orm import Session

    from app.models.documents.records import DocumentChunk
    from app.rag.kg.enterprise_ontology import consumption
    from scripts.perf.pstack_ontology_chain_bench import membership_control

    result = membership_control(engine)
    with case("api_late", engine, branches) as (run, check):
        expected = check(run())
    last_chunk = UUID(int=100000 + 3 * branches + 4)
    with Session(engine) as db:
        original = db.get(DocumentChunk, last_chunk).content
        db.execute(update(DocumentChunk).where(DocumentChunk.id == last_chunk).values(content="Changed current source"))
        db.commit()
    try:
        with case("api_late", engine, branches) as (run, _check):
            response = run()
            assert response.status_code == 200 and response.json()["citations"] == []
    finally:
        with engine.begin() as db:
            db.execute(update(DocumentChunk).where(DocumentChunk.id == last_chunk).values(content=original))
    with case("api_late", engine, branches) as (run, check):
        assert check(run()) == expected
    with case("api_missing", engine, branches) as (run, check):
        check(run())
    definition, sources, expected = path_fixture(branches, complete=True)
    seen = []

    def consumed():
        for source in sources:
            seen.append(source.chunk.id)
            yield source

    citations, issue = consumption._path_citations(consumed(), definition, path=PATH,
        object_type="node_0", business_key="key_0")
    assert citations == expected and issue is None and len(seen) == len(sources)
    return {**result, "changed_source_has_no_citations": True, "restored_source_matches": True,
        "selected_incomplete_documents_have_no_path": True, "source_chunks_consumed": len(seen)}


def worker(args):
    sys.path.insert(0, str(ROOT))
    sys.path.insert(0, str(args.source_root))
    from sqlalchemy import create_engine
    from sqlalchemy.engine import make_url

    database = make_url(os.environ["DATABASE_URL"]).database
    if database is None or re.fullmatch(r"ragvia_wave5_[0-9a-f]{32}", database) is None:
        raise ValueError("Worker requires this harness's disposable database")
    from app.infrastructure.config import settings
    from app.rag.kg.enterprise_ontology import consumption
    from scripts.perf.pstack_wave5_bench import operation_counts
    from scripts.perf.pstack_wave6_bench import dbapi_counts

    assert settings.AUTH_MODE == "jwt" and not settings.LOCAL_DEV_TENANT_BOOTSTRAP_ENABLED
    source = Path(consumption.__file__).resolve()
    assert source == (args.source_root / "app/rag/kg/enterprise_ontology/consumption.py").resolve()
    engine = create_engine(os.environ["DATABASE_URL"], pool_pre_ping=settings.DB_POOL_PRE_PING,
        pool_size=settings.DB_POOL_SIZE, max_overflow=settings.DB_MAX_OVERFLOW)
    report = {"source_root": str(args.source_root), "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "cases": {}, "failures": 0}
    try:
        report["persisted_fixture"] = persisted_fixture(engine, args.branches)
        if args.diagnostic:
            for name in ("path_missing", "api_late"):
                with case(name, engine, args.branches) as (run, check):
                    check(run())
                    stages = []
                    original = consumption._path_citations

                    def observed(sources, *positional, **keywords):
                        count = 0

                        def consumed():
                            nonlocal count
                            for source in sources:
                                count += 1
                                yield source

                        started = time.perf_counter()
                        value = original(consumed(), *positional, **keywords)
                        stages.append({"path_search_ms": (time.perf_counter() - started) * 1000,
                            "source_chunks": count})
                        return value

                    with patch.object(consumption, "_path_citations", observed):
                        started = time.perf_counter()
                        check(run())
                        total_ms = (time.perf_counter() - started) * 1000
                    assert len(stages) == 1 and stages[0]["source_chunks"] == 3 * args.branches + (5 if name == "api_late" else 1)
                    tracemalloc.start()
                    value = run()
                    _current, peak = tracemalloc.get_traced_memory()
                    tracemalloc.stop()
                    digest = check(value)
                with case(name, engine, args.branches) as (run, check):
                    with dbapi_counts() as driver:
                        value = run()
                    assert check(value) == digest
                report["cases"][name] = {"peak_python_bytes": peak, "driver_proof": driver, "output_sha256": digest,
                    "untimed_stage_trace": {"total_ms": total_ms, **stages[0]}}
            with case("path_missing", engine, 32) as (run, check):
                profile = cProfile.Profile()
                check(profile.runcall(run))
                profile.dump_stats(str(args.output.with_suffix(".prof")))
                report["profile_32_branches_calls"] = sum(entry.callcount for entry in profile.getstats())
        else:
            with operation_counts(engine) as counters:
                for name in args.cases:
                    with case(name, engine, args.branches) as (run, check):
                        samples, hashes = [], set()
                        for index in range(args.iterations + 1):
                            counters.clear()
                            counters.active = True
                            cpu, started = time.process_time(), time.perf_counter()
                            value = run()
                            elapsed, cpu_ms = (time.perf_counter() - started) * 1000, (time.process_time() - cpu) * 1000
                            counters.active = False
                            digest = check(value)
                            hashes.add(digest)
                            if index:
                                samples.append({"ms": elapsed, "cpu_ms": cpu_ms, "operations": counters.snapshot()})
                        assert len(hashes) == 1
                        report["cases"][name] = {"samples": samples, "output_sha256": digest,
                            "successes": len(samples), "errors": 0}
            report["controls"] = controls(engine, args.branches)
        assert engine.pool.checkedout() == 0
        report["pool_checked_out_at_end"] = 0
    finally:
        engine.dispose()
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")


def controller(args):
    sys.path.insert(0, str(ROOT))
    from scripts.perf.pstack_wave5_bench import isolated_database

    args.output.parent.mkdir(parents=True, exist_ok=True)
    report = {"pairs": args.pairs, "iterations": args.iterations, "branches": args.branches,
        "runs": [], "diagnostics": [], "summary": {}}
    cleanup = {}
    try:
        with isolated_database(args.container, args.port) as (engine, cleanup):
            report["fixture_setup"] = prepare_database(engine, args.branches)
            env = dict(os.environ, DATABASE_URL=engine.url.render_as_string(hide_password=False))

            def child(side, source, path, *, diagnostic=False):
                command = [sys.executable, str(Path(__file__).resolve()), "--worker", "--source-root", str(source),
                    "--output", str(path), "--branches", str(args.branches), "--iterations", str(args.iterations),
                    "--cases", *args.cases]
                if diagnostic:
                    command.append("--diagnostic")
                completed = subprocess.run(command, env=env, capture_output=True, text=True)
                assert completed.returncode == 0, completed.stderr[-4000:]
                return {"side": side, **json.loads(path.read_text(encoding="utf-8"))}

            for pair in range(args.pairs):
                sides = [("before", args.baseline_root), ("after", ROOT)]
                if pair % 2:
                    sides.reverse()
                for side, source in sides:
                    run = child(side, source, args.output.with_name(f"pair-{pair}-{side}.json"))
                    report["runs"].append({"pair": pair, **run})
                    print(json.dumps({"pair": pair, "side": side, "complete": True}), flush=True)
            for name in args.cases:
                assert len({run["cases"][name]["output_sha256"] for run in report["runs"]}) == 1
                summary = {}
                for side in ("before", "after"):
                    values = sorted(sample["ms"] for run in report["runs"] if run["side"] == side
                        for sample in run["cases"][name]["samples"])
                    summary[side] = {"n": len(values), "p50_ms": statistics.median(values),
                        "p95_ms": values[math.ceil(len(values) * .95) - 1], "min_ms": min(values), "max_ms": max(values)}
                report["summary"][name] = summary
            for side, source in (("before", args.baseline_root), ("after", ROOT)):
                report["diagnostics"].append(child(side, source, args.output.with_name(f"diagnostic-{side}.json"), diagnostic=True))
                print(json.dumps({"diagnostic": side, "complete": True}), flush=True)
        report["failures"] = 0
    finally:
        report["cleanup"] = cleanup
        args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report["summary"], indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline-root", type=Path)
    parser.add_argument("--source-root", type=Path, default=ROOT)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--worker", action="store_true")
    parser.add_argument("--diagnostic", action="store_true")
    parser.add_argument("--pairs", type=int, default=5)
    parser.add_argument("--iterations", type=int, default=3)
    parser.add_argument("--branches", type=int, default=128)
    parser.add_argument("--cases", nargs="+", choices=CASES, default=list(CASES))
    parser.add_argument("--container", default="ragvia-local-preview-postgres-recovery")
    parser.add_argument("--port", type=int, default=55590)
    args = parser.parse_args()
    os.environ.update(MIMIRQ_OPENAPI_EXPORT="1", SECRET_KEY=secrets.token_urlsafe(48), AUTH_MODE="jwt",
        LOCAL_DEV_TENANT_BOOTSTRAP_ENABLED="false", JWT_TENANT_CLAIM="tenant_id", JWT_ENFORCE_TENANT_HEADER_MATCH="true")
    if args.worker:
        worker(args)
    else:
        assert args.baseline_root is not None
        controller(args)


if __name__ == "__main__":
    main()
