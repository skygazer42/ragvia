"""Dependency-free orchestration for local, deterministic Ragvia CPU/import profiling.

Run with the project's Python. Timings exclude profiling, setup and output hashing.
Import cases use fresh interpreters; runtime cases warm once, then measure repeats.
Sampling is cooperative under the GIL: stacks locate work, not unbiased CPU shares.
"""

import argparse
import cProfile
import hashlib
import importlib
import io
import json
import math
import os
import platform
import pstats
import random
import statistics
import subprocess
import sys
import threading
import time
import traceback
from collections import Counter
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
IMPORTS = {
    "import_app": "app.main",
    "import_worker": "app.tasks.worker",
    "import_mcp": "app.rag.agents.tools.mcp_client",
    "import_tokenizer": "app.rag.ingestion.governance.text.tokenization",
}
CASES = (
    *IMPORTS,
    "mmr_fusion",
    "mmr_reranker",
    "retrieval_dedup",
    "lexical_cjk",
    "citations",
    "metadata_filter",
    "token_estimate",
    "simhash",
    "paragraph_dedup",
    "sentence_chunking",
    "markdown_chunking",
    "ontology_validation",
)


@dataclass(frozen=True)
class Workload:
    run: Callable[[], Any]
    units: int
    description: str


class StackSampler:
    """Sample the calling thread without attaching to another process."""

    def __init__(self, interval: float = 0.002) -> None:
        self.interval = interval
        self.target = threading.get_ident()
        self.stopped = threading.Event()
        self.folded: Counter[str] = Counter()
        self.leaves: Counter[str] = Counter()
        self.thread = threading.Thread(target=self._sample, name="pstack-sampler", daemon=True)

    def _sample(self) -> None:
        while not self.stopped.wait(self.interval):
            frames = sys._current_frames()
            stack = traceback.extract_stack(frames[self.target])
            del frames
            names = [f"{frame.filename}:{frame.lineno}:{frame.name}" for frame in stack]
            self.folded[";".join(names)] += 1
            self.leaves[names[-1]] += 1

    def start(self) -> None:
        self.thread.start()

    def stop(self) -> None:
        self.stopped.set()
        self.thread.join()


def _candidates(count: int = 240) -> list[dict[str, Any]]:
    rng = random.Random(20261211)
    vocabulary = ["".join(rng.choices("abcdefghijklmnopqrstuvwxyz", k=9)) for _ in range(480)]
    return [
        {
            "chunk_id": f"chunk-{index}",
            "content": "retrieval knowledge policy " + " ".join(rng.sample(vocabulary, 36)),
            "score": 1.0 - (index % 37) / 100,
            "metadata": {"document_id": f"doc-{index % 4}", "chunk_index": index},
        }
        for index in range(count)
    ]


def build_workload(name: str) -> Workload:
    if name in IMPORTS:
        def import_module() -> dict[str, Any]:
            module = importlib.import_module(IMPORTS[name])
            if name == "import_app":
                return {"routes": len(module.app.routes)}
            return {"module": module.__name__}

        return Workload(import_module, 1, f"fresh interpreter import {IMPORTS[name]}; no lifespan")

    if name in {"mmr_fusion", "retrieval_dedup"}:
        from app.rag.ingestion.governance.text.tokenization import warmup_lexical_tokenizer
        from app.rag.retrieval.ranking.channels import FusionMixin
        from app.rag.retrieval.ranking.diversity import DedupDiversityMixin

        class Ranker(FusionMixin, DedupDiversityMixin):
            dedup_enabled = True
            dedup_jaccard_threshold = 0.92
            dedup_max_compare = 50
            max_chunks_per_record_identity = 0
            _last_channel_metrics: dict[str, Any] = {}

        warmup_lexical_tokenizer()
        ranker = Ranker()
        records = _candidates()
        if name == "mmr_fusion":
            return Workload(
                lambda: [doc["chunk_id"] for doc in ranker._mmr_rerank(records, "retrieval policy", top_k=120)],
                len(records),
                "240 candidates x 39 tokens, complete fusion MMR top_k=120 (includes tokenization)",
            )
        return Workload(
            lambda: [doc["chunk_id"] for doc in ranker._deduplicate_results(records)],
            len(records),
            "240 candidates, four documents, Jaccard threshold=.92, suffix=50",
        )

    if name == "mmr_reranker":
        from app.rag.ingestion.governance.text.tokenization import warmup_lexical_tokenizer
        from app.rag.retrieval.reranking.mmr import MMRReranker
        from app.rag.retrieval.reranking.types import RerankCandidate

        warmup_lexical_tokenizer()
        candidates = [RerankCandidate(id=row["chunk_id"], text=row["content"]) for row in _candidates()]
        reranker = MMRReranker()
        return Workload(
            lambda: asdict(reranker.rerank("retrieval knowledge policy", candidates, top_n=120)),
            len(candidates),
            "240 candidates x 39 tokens, complete provider MMR top_n=120 (includes tokenization)",
        )

    if name == "lexical_cjk":
        from app.rag.ingestion.governance.text.tokenization import warmup_lexical_tokenizer
        from app.rag.retrieval.recall.lexical_search import _lexical_cjk_token_terms

        warmup_lexical_tokenizer()
        queries = [f"知识库检索办理材料人才政策 httpServerV2 路径/api/v1 ２０２６ 编号{index}" for index in range(80)]
        return Workload(lambda: [_lexical_cjk_token_terms(query) for query in queries], 80, "80 mixed CJK/ASCII queries")

    if name == "citations":
        from langchain_core.documents import Document

        from app.rag.retrieval.evidence.citations import build_citations_from_docs

        docs = [Document(page_content=row["content"] * 8, metadata={**row["metadata"], "chunk_id": row["chunk_id"]})
                for row in _candidates(120)]
        return Workload(
            lambda: build_citations_from_docs(docs, retrieval_elapsed_sec=0.25, retrieval_mode="hybrid", query="policy"),
            len(docs),
            "complete citation construction for 120 3KB chunks",
        )

    if name == "metadata_filter":
        from app.infrastructure.metadata_filters import apply_metadata_filter_with_stats

        items = [{"metadata": {"dataset_id": str(index % 12), "nested": {"kind": "policy"}, "year": index % 25}}
                 for index in range(4000)]
        spec = {"$and": [{"dataset_id": {"$in": ["1", "3", "5"]}}, {"nested.kind": "policy"}, {"year": {"$gte": 10}}]}
        return Workload(lambda: apply_metadata_filter_with_stats(items, spec), len(items), "4000 records; nested AND/in/range filter")

    if name == "token_estimate":
        from app.infrastructure.tokens import estimate_tokens

        text = ("知识检索和文档治理需要准确统计字符。" * 100 + " API version 2026\n") * 300
        return Workload(lambda: estimate_tokens(text), len(text), "540K-character CJK-heavy ingestion text; exact legacy heuristic")

    if name == "simhash":
        from app.rag.ingestion.governance.deduplication.simhash import simhash64

        texts = [row["content"] for row in _candidates(240)]
        return Workload(lambda: [simhash64(text) for text in texts], len(texts), "240 distinct 39-token chunk fingerprints")

    if name == "paragraph_dedup":
        from app.rag.ingestion.governance.deduplication.paragraph_dedup import drop_duplicate_paragraphs

        text = "\n\n".join(row["content"] for row in _candidates(1500))
        return Workload(lambda: asdict(drop_duplicate_paragraphs(text)), 1500, "1500 paragraphs; normalization and duplicate governance")

    if name in {"sentence_chunking", "markdown_chunking"}:
        from langchain_core.documents import Document

        from app.rag.ingestion.chunking.strategies.markup.markdown_table import MarkdownTableChunker
        from app.rag.ingestion.chunking.strategies.text.sentence_window import SentenceWindowChunker

        if name == "sentence_chunking":
            text = "".join(f"Knowledge retrieval sentence {index} has stable offsets.\n" for index in range(6000))
            chunker = SentenceWindowChunker(900, 120)
        else:
            text = "# Results\n\n| Name | Value |\n| --- | --- |\n" + "".join(f"| record{index} | {index} |\n" for index in range(6000))
            chunker = MarkdownTableChunker(900, 120)
        docs = [Document(page_content=text, metadata={"document_id": "benchmark"})]

        def split() -> list[dict[str, Any]]:
            chunks = chunker.split_documents(docs)
            assert chunks
            for chunk in chunks:
                assert chunk.page_content == text[chunk.metadata["start_char"]:chunk.metadata["end_char"]]
            return [{"text": chunk.page_content, "metadata": chunk.metadata} for chunk in chunks]

        return Workload(split, 6000, "6000 source lines; complete chunks plus source offset validation")

    if name == "ontology_validation":
        from app.rag.kg.enterprise_ontology.definition import OntologyDefinition

        definition = {
            "schema_version": 1,
            "ontology": "benchmark",
            "object_types": {f"type_{index}": {"label": f"Type {index}", "key": ["name"], "properties": {"name": "string"}}
                             for index in range(180)},
            "relations": {f"rel_{index}": {"source_type": f"type_{index}", "target_type": f"type_{index + 1}",
                                          "cardinality": "many_to_many"}
                          for index in range(179)},
        }
        return Workload(lambda: OntologyDefinition.model_validate(definition).model_dump(mode="json"), 359,
                        "validate and serialize 180 object types and 179 relations")
    raise ValueError(f"Unknown workload: {name}")


def output_digest(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True).encode()).hexdigest()


def _worker(args: argparse.Namespace) -> dict[str, Any]:
    sys.path.insert(0, str(args.source_root))
    # Export mode only suppresses monitoring side effects. No lifespan/DB/model calls.
    os.environ.setdefault("MIMIRQ_OPENAPI_EXPORT", "1")
    os.environ.setdefault("SECRET_KEY", "local-cpu-benchmark-not-for-production")
    workload = build_workload(args.worker)
    artifact_dir = args.out / args.worker
    artifact_dir.mkdir(parents=True, exist_ok=True)
    if args.mode == "timing":
        if args.worker not in IMPORTS:
            workload.run()
        durations = []
        digests = []
        for _ in range(1 if args.worker in IMPORTS else args.repeats):
            started = time.perf_counter()
            result = workload.run()
            durations.append(time.perf_counter() - started)
            digests.append(output_digest(result))
        assert len(set(digests)) == 1, "Workload produced different outputs between repeats"
        return {"durations_sec": durations, "output_sha256": digests[0], "units": workload.units,
                "description": workload.description, "errors": 0, "completed_calls": len(durations)}
    if args.mode == "sample":
        sampler = StackSampler()
        sampler.start()
        calls = 0
        started = time.perf_counter()
        try:
            while True:
                result = workload.run()
                calls += 1
                if args.worker in IMPORTS or time.perf_counter() - started >= 0.4:
                    break
        finally:
            sampler.stop()
        (artifact_dir / "stacks.folded").write_text(
            "\n".join(f"{stack} {count}" for stack, count in sampler.folded.most_common()), encoding="utf-8")
        return {"samples": sum(sampler.leaves.values()), "top_frames": sampler.leaves.most_common(15),
                "completed_calls": calls, "output_sha256": output_digest(result)}
    profiler = cProfile.Profile()
    result = profiler.runcall(workload.run)
    profiler.dump_stats(str(artifact_dir / "cpu.pstats"))
    stream = io.StringIO()
    pstats.Stats(profiler, stream=stream).sort_stats("cumulative").print_stats(35)
    (artifact_dir / "cprofile.txt").write_text(stream.getvalue(), encoding="utf-8")
    return {"output_sha256": output_digest(result)}


def percentile(values: list[float], quantile: float) -> float:
    ordered = sorted(values)
    return ordered[max(0, math.ceil(len(ordered) * quantile) - 1)]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", nargs="+", choices=CASES, default=list(CASES))
    parser.add_argument("--out", type=Path, required=True, help="Report and profile directory")
    parser.add_argument("--source-root", type=Path, default=ROOT, help="Import app from this unchanged source snapshot")
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--profile", action="store_true", help="Separate sampled/cProfile/importtime runs")
    parser.add_argument("--worker", choices=CASES, help=argparse.SUPPRESS)
    parser.add_argument("--mode", choices=("timing", "sample", "cprofile"), default="timing", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    args.out = args.out.resolve()
    args.source_root = args.source_root.resolve()
    args.out.mkdir(parents=True, exist_ok=True)
    if args.worker:
        result = _worker(args)
        (args.out / args.worker / f"{args.mode}.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
        return 0

    report: dict[str, Any] = {
        "python": sys.version, "platform": platform.platform(), "cpu_count": os.cpu_count(),
        "source_root": str(args.source_root), "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "timing": "unprofiled; setup/hash excluded; runtime warmup=1; imports=fresh process; p95 descriptive only",
        "cases": {},
    }
    for case in args.cases:
        command = [sys.executable, str(Path(__file__).resolve()), "--worker", case, "--out", str(args.out),
                   "--repeats", str(args.repeats), "--source-root", str(args.source_root)]
        runs = []
        for _ in range(args.repeats if case in IMPORTS else 1):
            completed = subprocess.run(command, cwd=ROOT, capture_output=True, text=True, timeout=300, check=True)
            (args.out / case / "stderr.txt").write_text(completed.stderr, encoding="utf-8")
            runs.append(json.loads((args.out / case / "timing.json").read_text(encoding="utf-8")))
        durations = [duration for run in runs for duration in run["durations_sec"]]
        assert len({run["output_sha256"] for run in runs}) == 1
        summary = {**runs[0], "durations_sec": durations, "p50_sec": statistics.median(durations),
                   "p95_sec": percentile(durations, .95), "min_sec": min(durations), "max_sec": max(durations),
                   "completed_calls": len(durations), "units_per_sec": runs[0]["units"] / statistics.median(durations)}
        report["cases"][case] = summary
        print(f"{case}: p50={summary['p50_sec']:.6f}s p95={summary['p95_sec']:.6f}s digest={summary['output_sha256'][:12]}", flush=True)
        (args.out / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        if args.profile:
            for mode in ("sample", "cprofile"):
                subprocess.run([*command, "--mode", mode], cwd=ROOT, capture_output=True, text=True, timeout=300, check=True)
                profile = json.loads((args.out / case / f"{mode}.json").read_text(encoding="utf-8"))
                assert profile["output_sha256"] == summary["output_sha256"], f"Different output under {mode}"
            if case in IMPORTS:
                env = {**os.environ, "MIMIRQ_OPENAPI_EXPORT": "1", "SECRET_KEY": "local-cpu-benchmark-not-for-production"}
                code = f"import sys; sys.path.insert(0, {str(args.source_root)!r}); import {IMPORTS[case]}"
                imported = subprocess.run([sys.executable, "-X", "importtime", "-c", code], cwd=ROOT,
                                          env=env, capture_output=True, text=True, timeout=300, check=True)
                (args.out / case / "importtime.txt").write_text(imported.stderr, encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
