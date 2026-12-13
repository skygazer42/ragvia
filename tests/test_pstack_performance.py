"""Behavioral and operation-count regressions for measured local CPU bottlenecks."""

import json
import math
import os
import random
import re
import subprocess
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import pytest

from app.rag.retrieval.ranking.channels import FusionMixin
from app.rag.retrieval.ranking.diversity import DedupDiversityMixin
from app.rag.retrieval.reranking import mmr
from app.rag.retrieval.reranking.types import RerankCandidate


class _Ranker(FusionMixin, DedupDiversityMixin):
    pass


def _similarity(left: set[str], right: set[str]) -> float:
    if not left or not right:
        return 0.0
    return len(left.intersection(right)) / len(left.union(right))


def _reference_fusion(docs: list[dict[str, Any]], top_k: int, weight: float) -> list[dict[str, Any]]:
    weight = max(min(weight, 1.0), 0.0)
    remaining = list(docs)
    selected: list[dict[str, Any]] = []
    while remaining and len(selected) < top_k:
        best_index = None
        best_score = -1e9
        for index, doc in enumerate(remaining):
            penalty = max((_similarity(set(doc["content"].split()), set(other["content"].split()))
                           for other in selected), default=0.0)
            score = weight * float(doc.get("score", 0.0)) - (1 - weight) * penalty
            if score > best_score:
                best_index, best_score = index, score
        if best_index is None:
            break
        selected.append(remaining.pop(best_index))
    return selected


def _reference_provider(query: str, docs: list[RerankCandidate], top_n: int, weight: float) -> tuple[list[str], dict[str, float]]:
    tokens = {doc.id: set(doc.text.split()) for doc in docs}
    relevance = {doc.id: _similarity(set(query.split()), tokens[doc.id]) for doc in docs}
    remaining = [doc.id for doc in docs]
    selected: list[str] = []
    scores: dict[str, float] = {}
    while remaining and len(selected) < top_n:
        best_id, best_score = "", -math.inf
        for key in remaining:
            penalty = max((_similarity(tokens[key], tokens[other]) for other in selected), default=0.0)
            score = relevance[key] if not selected else weight * relevance[key] - (1 - weight) * penalty
            if score > best_score:
                best_id, best_score = key, score
        if not best_id:
            break
        selected.append(best_id)
        scores[best_id] = best_score
        remaining = [key for key in remaining if key != best_id]
    return selected, scores


@pytest.mark.parametrize("weight", [-1.0, 0.0, 0.3, 0.7, 1.0, 2.0])
@pytest.mark.parametrize("top_k", [-1, 0, 1, 8, 40])
def test_fusion_mmr_preserves_greedy_order_and_ties(monkeypatch, weight: float, top_k: int) -> None:
    monkeypatch.setattr(_Ranker, "_tokenize_for_similarity", staticmethod(lambda text: set(text.split())))
    rng = random.Random(23)
    docs = [{"content": " ".join(rng.sample(["alpha", "beta", "gamma", "delta", "epsilon"], rng.randrange(6))),
             "score": rng.choice([0, .5, 1, -1e10, float("nan")])} for _ in range(30)]
    docs.append(docs[0])  # The same object can occur more than once in a channel.
    actual = _Ranker()._mmr_rerank(docs, "alpha", top_k=top_k, lambda_mult=weight)
    expected = _reference_fusion(docs, top_k, weight)
    assert [id(doc) for doc in actual] == [id(doc) for doc in expected]
    assert len(docs) == 31


@pytest.mark.parametrize("weight", [0.0, .3, .7, 1.0])
@pytest.mark.parametrize("top_n", [1, 8, 40])
def test_provider_mmr_preserves_ids_scores_duplicates_and_ties(monkeypatch, weight: float, top_n: int) -> None:
    monkeypatch.setattr(mmr, "_token_set", lambda text: set(text.split()))
    rng = random.Random(42)
    docs = [RerankCandidate(id=f"doc-{index % 19}", text=" ".join(rng.sample(["alpha", "beta", "gamma", "delta"], rng.randrange(5))))
            for index in range(30)]
    actual = mmr.MMRReranker(lambda_mult=weight).rerank("alpha beta", docs, top_n=top_n)
    ids, scores = _reference_provider("alpha beta", docs, top_n, weight)
    assert actual.ordered_ids == ids
    assert actual.score_map == scores
    assert actual.stats["candidates_considered"] == len(docs)
    assert actual.stats["top_n"] == top_n


def test_fusion_mmr_computes_each_selected_pair_once(monkeypatch) -> None:
    ranker = _Ranker()
    original = ranker._jaccard
    calls = 0

    def count(left, right):
        nonlocal calls
        calls += 1
        return original(left, right)

    monkeypatch.setattr(ranker, "_jaccard", count)
    monkeypatch.setattr(ranker, "_tokenize_for_similarity", lambda text: set(text.split()))
    docs = [{"content": f"common token-{index}", "score": 1.0} for index in range(80)]
    actual = ranker._mmr_rerank(docs, "common", top_k=40)
    assert len(actual) == 40
    assert calls <= len(docs) * 40


def test_provider_mmr_computes_each_selected_pair_once(monkeypatch) -> None:
    original = mmr._jaccard
    calls = 0

    def count(left, right):
        nonlocal calls
        calls += 1
        return original(left, right)

    monkeypatch.setattr(mmr, "_jaccard", count)
    monkeypatch.setattr(mmr, "_token_set", lambda text: set(text.split()))
    docs = [RerankCandidate(id=f"doc-{index}", text=f"common token-{index}") for index in range(80)]
    result = mmr.MMRReranker().rerank("common", docs, top_n=40)
    assert len(result.ordered_ids) == 40
    assert calls <= len(docs) * 41  # Includes query relevance, computed once per input.


@pytest.mark.parametrize("module,forbidden", [
    ("app.rag.agents.tools.mcp_client", ["app.rag.agents.rag_agent", "app.rag.agents.multi_agent", "langchain_core", "openai"]),
    ("app.rag.evaluation.scanning.length_distribution", ["app.rag.evaluation.regression.ragas", "langchain_openai", "openai"]),
    ("app.rag.ingestion.governance.text.tokenization", ["jieba", "langchain_core", "openai"]),
])
def test_leaf_imports_do_not_load_unrelated_runners(module: str, forbidden: list[str]) -> None:
    code = f"import importlib, json, sys; importlib.import_module({module!r}); print(json.dumps([name for name in {forbidden!r} if name in sys.modules]))"
    env = {**os.environ, "SECRET_KEY": "test-only-signing-key-not-for-production"}
    result = subprocess.run([sys.executable, "-c", code], cwd=Path(__file__).resolve().parents[1], env=env,
                            capture_output=True, text=True, check=True, timeout=300)
    assert json.loads(result.stdout) == []


def test_token_estimate_preserves_unicode_ranges_and_flooring() -> None:
    from app.infrastructure.tokens import estimate_tokens

    rng = random.Random(52)
    alphabet = "A1 知识中文あカ한글é🙂\n\t" + "\u4dff\u4e00\u9fff\ua000\u303f\u3040\u30ff\u3100\uabff\uac00\ud7af\ud7b0"
    for length in [0, 1, 2, 3, 4, 10, 99, 2048]:
        for _ in range(20):
            text = "".join(rng.choices(alphabet, k=length))
            cjk = sum(0x4E00 <= ord(char) <= 0x9FFF or 0x3040 <= ord(char) <= 0x30FF or 0xAC00 <= ord(char) <= 0xD7AF
                      for char in text)
            expected = max(1, cjk + (len(text) - cjk) // 4) if text else 0
            assert estimate_tokens(text) == expected


def test_token_estimate_does_not_iterate_every_character_in_python() -> None:
    from app.infrastructure.tokens import estimate_tokens

    class CountingText(str):
        iterations = 0

        def __iter__(self):
            type(self).iterations += 1
            return super().__iter__()

    text = CountingText("知识检索" * 10000)
    assert estimate_tokens(text) == len(text)
    assert CountingText.iterations == 0


def _reference_simhash(text: str) -> int:
    import hashlib

    from app.rag.ingestion.governance.deduplication.simhash import _TOKEN_RE

    weights = Counter(match.group().casefold() for match in _TOKEN_RE.finditer(text))
    if not weights:
        return 0
    vector = [0] * 64
    for token, weight in weights.items():
        fingerprint = int.from_bytes(hashlib.blake2b(token.encode("utf-8", "ignore"), digest_size=8).digest(), "big")
        for bit in range(64):
            vector[bit] += weight if fingerprint & (1 << bit) else -weight
    return sum(1 << bit for bit, weight in enumerate(vector) if weight >= 0)


def test_simhash_preserves_weighted_votes_zeroes_and_ties() -> None:
    from app.rag.ingestion.governance.deduplication.simhash import simhash64

    rng = random.Random(64)
    vocabulary = ["api", "API", "knowledge", "检索", "文档", "ß", "１２", "42", "Ё", "one", "two", "three"]
    texts = ["", "!", "api", "api knowledge", "api " * 129, "检索\u0000文档", "\ud800invalid"]
    texts.extend(" ".join(rng.choices(vocabulary, k=rng.randrange(1, 250))) for _ in range(160))
    assert all(simhash64(text) == _reference_simhash(text) for text in texts)


@pytest.mark.parametrize("total", [1, 2, 3, 7, 8, 15, 16, 127, 128, 255, 256, 1023, 1024])
def test_simhash_weighted_counters_do_not_carry_between_bits(total: int) -> None:
    from app.rag.ingestion.governance.deduplication.simhash import simhash64

    text = "api " * (total // 2) + "knowledge " * (total - total // 2)
    assert simhash64(text) == _reference_simhash(text)


@pytest.mark.parametrize("threshold", [.5, math.nextafter(.5, 1), 1.0])
def test_retrieval_dedup_preserves_jaccard_threshold_boundaries(monkeypatch, threshold: float) -> None:
    ranker = _Ranker()
    monkeypatch.setattr(ranker, "_tokenize_for_similarity", lambda text: set(text.split()))
    previous = [{"alpha", "beta"}, set(), {"other"}]
    for content in ["alpha", "alpha beta", "gamma", "alpha gamma beta delta"]:
        expected = any(_similarity(set(content.split()), tokens) >= threshold for tokens in previous if tokens)
        actual = ranker._is_jaccard_duplicate(
            content=content, doc_id="doc", threshold=threshold, max_compare=0,
            kept_tokens_by_doc={"doc": list(previous)},
        )
        assert actual is expected


def test_retrieval_dedup_skips_impossible_length_ratios(monkeypatch) -> None:
    ranker = _Ranker()
    monkeypatch.setattr(ranker, "_tokenize_for_similarity", lambda text: set(text.split()))
    calls = []
    monkeypatch.setattr(ranker, "_jaccard", lambda left, right: calls.append((left, right)) or _similarity(left, right))
    assert not ranker._is_jaccard_duplicate(
        content="alpha", doc_id="doc", threshold=.92, max_compare=0,
        kept_tokens_by_doc={"doc": [{"alpha", "beta"}]},
    )
    assert calls == []


def test_paragraph_signatures_preserve_whitespace_and_structural_exclusions() -> None:
    from app.rag.ingestion.governance.deduplication.paragraph_dedup import (
        _HEADING_RE,
        _TABLE_ROW_RE,
        _eligible_paragraph_signature,
    )

    rng = random.Random(81)
    whitespace = " \t\n\r\v\f\x1c\x85\u00a0\u2003\u2028\u3000"
    texts = ["", "  ", " # Heading", "body\n | a | b |\n", "not#heading", "plain | pipe"]
    texts.extend("".join(rng.choices("Alphaß字" + whitespace, k=100)) for _ in range(100))
    for text in texts:
        expected = None
        if text.strip() and not (_HEADING_RE.search(text) or _TABLE_ROW_RE.search(text)):
            signature = re.sub(r"\s+", " ", text.strip()).casefold()
            if 4 <= len(signature) <= 80:
                expected = signature
        assert _eligible_paragraph_signature(text, min_chars=4, max_chars=80) == expected
        assert _Ranker._fingerprint(text) == re.sub(r"\s+", " ", text.strip()).casefold()


@pytest.mark.parametrize("expand,numeric", [(False, False), (False, True), (True, False), (True, True)])
def test_ascii_token_expansion_preserves_plain_words_and_technical_tokens(expand: bool, numeric: bool) -> None:
    from app.rag.ingestion.governance.text import tokenization as lexical

    options = lexical._LexicalTokenizationSettings(expand, numeric, False, 16, 32)
    rng = random.Random(99)
    vocabulary = ["retrieval", "knowledge", "POLICY", "API", "HTTPServerV2", "httpServer", "fooBar",
                  "42", "v1.2.3", "3.10.0", "/api/v1", "a_B", "1,234", "12_345", "x", "the", "ß字"]
    for _ in range(100):
        text = " ".join(rng.choices(vocabulary, k=25))
        tokens: list[str] = []
        seen: set[str] = set()
        for token in lexical._ASCII_TOKEN_RE.findall(text):
            raw = token.strip()
            norm = raw.casefold()
            if not lexical._keep_token(norm):
                continue
            tokens.append(norm)
            seen.add(norm)
            if expand:
                lexical._expand_ascii_parts(norm, tokens=tokens, seen=seen)
                for sub in [*lexical._camel_subtokens(raw), *lexical._version_subtokens(norm)]:
                    lexical._append_unique_token(tokens, seen, sub)
        for number in lexical._numeric_normalization_tokens(text, enabled=numeric):
            lexical._append_unique_token(tokens, seen, number)
        assert lexical._tokenize_ascii_text(text, options=options) == tokens


def test_plain_ascii_words_skip_redundant_subtoken_expansion(monkeypatch) -> None:
    from app.rag.ingestion.governance.text import tokenization as lexical

    calls = []
    original = lexical._expand_ascii_parts

    def expand(norm, *, tokens, seen):
        calls.append(norm)
        original(norm, tokens=tokens, seen=seen)

    monkeypatch.setattr(lexical, "_expand_ascii_parts", expand)
    options = lexical._LexicalTokenizationSettings(True, True, False, 16, 32)
    assert lexical._tokenize_ascii_text("knowledge API retrieval POLICY", options=options) == [
        "knowledge", "api", "retrieval", "policy",
    ]
    assert calls == []
