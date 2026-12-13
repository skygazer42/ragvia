"""Observable chunk selection and operation regressions for Wave6."""

from copy import deepcopy

import pytest
from langchain_core.documents import Document

from app.rag.ingestion.indexing.support.chunk_postprocess import (
    _truncate_asset_uniform_chunks,
    _truncate_chunks_for_limit,
)


def chunks_with_assets(size: int, assets: tuple[int, ...] = ()) -> list[Document]:
    return [Document(page_content=f"Chunk {index}", id=str(index), metadata={
        "page_index": index + 1, "image_id": str(index) if index in assets else None,
        "start_char": index * 10, "end_char": index * 10 + 7,
    }) for index in range(size)]


@pytest.mark.parametrize(("assets", "budget", "indices"), [
    ((), 1, [0]), ((), 2, [0, 5]), ((), 4, [0, 1, 5, 9]),
    ((3, 7), 1, [0]), ((3, 7), 2, [0, 3]), ((3, 7), 4, [0, 3, 5, 7]),
    ((0, 1, 2, 3, 4, 5, 6, 7, 8, 9), 4, [0, 1, 2, 3]),
])
def test_asset_selection_preserves_priority_order_identity_and_metadata(assets, budget, indices):
    chunks = chunks_with_assets(10, assets)
    snapshot = deepcopy(chunks)
    selected, stats = _truncate_chunks_for_limit(chunks, max_chunks=budget, strategy=" ASSET_UNIFORM ")
    assert [int(chunk.id) for chunk in selected] == indices
    assert all(chunk is chunks[index] for index, chunk in zip(indices, selected, strict=True))
    assert chunks == snapshot
    assert selected is not chunks
    assert stats == {"strategy": "asset_uniform", "asset_total": len(assets),
                     "asset_kept": len(set(assets).intersection(indices))}


@pytest.mark.parametrize("budget", [-2, 0, 1, 10, 11])
def test_unlimited_and_satisfied_limits_return_original_list(budget):
    chunks = chunks_with_assets(1 if budget == 1 else 10, (0,))
    selected, stats = _truncate_chunks_for_limit(chunks, max_chunks=budget, strategy="asset_uniform")
    assert selected is chunks
    assert stats == {"strategy": "asset_uniform", "asset_total": 0, "asset_kept": 0}


def test_record_identity_bypasses_limit_and_head_fallback_keeps_statistics():
    chunks = chunks_with_assets(10, (0, 5, 9))
    for strategy in ("head", "unknown"):
        selected, stats = _truncate_chunks_for_limit(chunks, max_chunks=3, strategy=strategy)
        assert selected == chunks[:3]
        assert stats == {"strategy": "head", "asset_total": 3, "asset_kept": 1}
    chunks[9].metadata["_record_identity"] = {"key": "record-1"}
    for strategy in ("head", "asset_uniform"):
        selected, stats = _truncate_chunks_for_limit(chunks, max_chunks=1, strategy=strategy)
        assert selected is chunks
        assert stats == {"strategy": "record_identity_preserved", "asset_total": 3,
                         "asset_kept": 3, "truncation_skipped": True}


def test_empty_input_returns_the_original_list():
    chunks = []
    selected, stats = _truncate_chunks_for_limit(chunks, max_chunks=1, strategy="asset_uniform")
    assert selected is chunks
    assert stats == {"strategy": "asset_uniform", "asset_total": 0, "asset_kept": 0}


@pytest.mark.parametrize(("identity", "error"), [({}, KeyError), ({"key": "  "}, ValueError)])
def test_invalid_record_identity_remains_visible_only_when_limit_is_checked(identity, error):
    chunks = chunks_with_assets(10)
    chunks[5].metadata["_record_identity"] = identity
    with pytest.raises(error):
        _truncate_chunks_for_limit(chunks, max_chunks=1, strategy="asset_uniform")
    selected, _stats = _truncate_chunks_for_limit(chunks, max_chunks=0, strategy="asset_uniform")
    assert selected is chunks


@pytest.mark.parametrize(("budget", "indices"), [(1, [0]), (3, [0, 3, 7]), (4, [0, 3, 5, 7]),
                                                (0, []), (-1, [0, 7])])
def test_duplicate_asset_indices_keep_first_seen_priority_and_duplicate_statistics(budget, indices):
    chunks = chunks_with_assets(10, (0, 3, 7))
    assets = [7, 3, 7, 0, 3]
    selected, stats = _truncate_asset_uniform_chunks(chunks, max_chunks=budget, asset_indices=assets)
    # Priority is [0, 7, 3]; output is always in original source order.
    assert [int(chunk.id) for chunk in selected] == indices
    assert stats == {"strategy": "asset_uniform", "asset_total": 5,
                     "asset_kept": sum(index in indices for index in assets)}


def test_large_asset_selection_uses_linear_comparison_work():
    class CountedIndex(int):
        comparisons = 0
        __hash__ = int.__hash__

        def __eq__(self, other):
            CountedIndex.comparisons += 1
            return int.__eq__(self, other)

    size = 1000
    chunks = chunks_with_assets(size)
    selected, stats = _truncate_asset_uniform_chunks(
        chunks, max_chunks=300, asset_indices=[CountedIndex(index) for index in range(size)])
    assert selected == chunks[:300]
    assert stats == {"strategy": "asset_uniform", "asset_total": size, "asset_kept": 300}
    assert CountedIndex.comparisons < 10 * size
