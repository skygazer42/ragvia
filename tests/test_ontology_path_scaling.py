"""Citation paths preserve ordered evidence while avoiding repeated dead ends."""

import cProfile
import itertools
import random

import pytest

from app.rag.kg.enterprise_ontology.consumption import _path_citations
from app.rag.kg.enterprise_ontology.definition import OntologyDefinition
from scripts.perf.pstack_ontology_paths_bench import edge_source, path_fixture

PATH = [f"hop_{index}" for index in range(4)]


@pytest.mark.parametrize("complete", [False, True])
def test_repeated_document_mentions_keep_the_first_complete_path(complete):
    definition, sources, expected = path_fixture(12, complete=complete)
    result, issue = _path_citations(iter(sources), definition, path=PATH, object_type="node_0", business_key="key_0")
    assert issue is None
    assert result == expected


def test_incomplete_four_hop_path_has_bounded_python_work():
    definition, sources, _expected = path_fixture(32)
    profile = cProfile.Profile()
    result = profile.runcall(_path_citations, sources, definition, path=PATH,
        object_type="node_0", business_key="key_0")
    assert result == ([], None)
    calls = sum(entry.callcount for entry in profile.getstats())
    assert calls <= 200 * len(sources), f"{calls} Python/builtin calls for {len(sources)} source chunks"


def node_definition():
    return OntologyDefinition.model_validate({
        "schema_version": 1, "ontology": "path_cycles",
        "object_types": {"node": {"key": ["id"], "properties": {"id": "string"}}},
        "relations": {name: {"from": "node", "to": "node", "cardinality": "many_to_many"} for name in ("a", "b")},
    })


def node_sources(edges):
    return [edge_source(index, ("node", subject), predicate, ("node", target))
        for index, (subject, predicate, target) in enumerate(edges)]


def test_repeated_predicate_keeps_used_edges_in_search_state():
    sources = node_sources([("R", "a", "U"), ("U", "a", "M"), ("R", "a", "V"),
        ("V", "a", "M"), ("M", "b", "U")])
    citations, issue = _path_citations(sources, node_definition(), path=["a", "a", "b", "a"],
        object_type="node", business_key="R")
    assert issue is None
    assert [citation.chunk_id for citation in citations] == [sources[index].chunk.id for index in (2, 3, 4, 1)]


def test_an_exact_edge_cannot_be_reused_but_separate_mentions_can():
    sources = node_sources([("R", "a", "U"), ("U", "a", "R"), ("R", "a", "U"), ("U", "a", "R")])
    options = {"path": ["a"] * 4, "object_type": "node", "business_key": "R"}
    assert _path_citations(sources[:2], node_definition(), **options) == ([], None)
    citations, issue = _path_citations(sources, node_definition(), **options)
    assert issue is None
    assert [citation.chunk_id for citation in citations] == [source.chunk.id for source in sources]


def test_terminal_evidence_can_omit_a_business_key_but_join_mentions_cannot():
    definition, sources, expected = path_fixture(1, complete=True)
    sources[-1].preview.entities[1].attributes = {}
    assert _path_citations(sources, definition, path=PATH, object_type="node_0", business_key="key_0") == (expected, None)
    sources[-2].preview.entities[1].attributes = {}
    assert _path_citations(sources, definition, path=PATH, object_type="node_0", business_key="key_0") == ([], None)


def test_search_results_do_not_leak_between_calls():
    definition, missing, _expected = path_fixture(3)
    _definition, complete, expected = path_fixture(3, complete=True)
    for sources, result in ((missing, []), (complete, expected), (missing, [])):
        assert _path_citations(sources, definition, path=PATH, object_type="node_0", business_key="key_0") == (result, None)


@pytest.mark.parametrize("seed", range(30))
def test_small_graphs_match_ordered_edge_trail_enumeration(seed):
    randomizer = random.Random(seed)
    edges = [(randomizer.choice("RUV"), randomizer.choice("ab"), randomizer.choice("RUV")) for _ in range(7)]
    path = randomizer.choice((["a", "b"], ["a", "a", "b"], ["a", "a", "b", "a"], ["b", "a", "b", "a"]))
    expected = []
    for trail in itertools.product(range(len(edges)), repeat=len(path)):
        if len(set(trail)) != len(trail):
            continue
        node = "R"
        for step, index in enumerate(trail):
            subject, predicate, target = edges[index]
            if subject != node or predicate != path[step]:
                break
            node = target
        else:
            expected = list(trail)
            break
    sources = node_sources(edges)
    citations, issue = _path_citations(sources, node_definition(), path=path, object_type="node", business_key="R")
    assert issue is None
    assert [citation.chunk_id for citation in citations] == [sources[index].chunk.id for index in expected]
