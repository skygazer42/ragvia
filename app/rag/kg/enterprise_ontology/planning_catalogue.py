"""Select a lexical, dependency-closed view for the question planner.

This is a prompt projection, not a new published ontology or an execution scope.
Retained definitions (including every property and data constraint) are shared with
the original. Callers must treat the result as read-only, validate the plan against
it, and execute against the original definition.
"""

import re
import unicodedata
from collections.abc import Mapping, Sequence

from app.rag.kg.enterprise_ontology.definition import (
    ActionDefinition,
    ActionWorkflowDefinition,
    ConceptDefinition,
    FunctionDefinition,
    MetricDefinition,
    NamedQueryDefinition,
    ObjectDefinition,
    OntologyDefinition,
    RelationDefinition,
    RuleDefinition,
)

__all__ = ["select_planning_catalogue"]

_SMALL_CATALOGUE_ITEMS = 64
# QuestionPlan.relation_path supports two to four forward hops.
_MAX_RELATION_HOPS = 4
_WORDS = re.compile(r"[^\W_]+", re.UNICODE)
_CAMEL_BOUNDARY = re.compile(r"(?<=[a-z0-9])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])")
_IDENTIFIER_CHARACTERS = frozenset("abcdefghijklmnopqrstuvwxyz0123456789_")
_Entry = (
    ObjectDefinition
    | MetricDefinition
    | RelationDefinition
    | NamedQueryDefinition
    | ConceptDefinition
    | RuleDefinition
    | FunctionDefinition
    | ActionDefinition
    | ActionWorkflowDefinition
)


def _words(text: str) -> list[str]:
    return _WORDS.findall(_CAMEL_BOUNDARY.sub(" ", unicodedata.normalize("NFKC", text)).casefold())


def _contains_phrase(phrase: str, turns: Sequence[str]) -> bool:
    if not phrase:
        return False
    for turn in turns:
        start = turn.find(phrase)
        while start >= 0:
            end = start + len(phrase)
            if (start == 0 or turn[start - 1] not in _IDENTIFIER_CHARACTERS) and (
                end == len(turn) or turn[end] not in _IDENTIFIER_CHARACTERS
            ):
                return True
            start = turn.find(phrase, start + 1)
    return False


class _QuestionTerms:
    def __init__(self, turns: Sequence[str]) -> None:
        self.raw_turns = tuple(unicodedata.normalize("NFKC", turn).casefold() for turn in turns)
        self.turns = tuple(" ".join(_words(turn)) for turn in turns)
        self.words = {word for turn in self.turns for word in turn.split()}

    def mentions(self, phrase: str) -> bool:
        raw = unicodedata.normalize("NFKC", phrase).casefold()
        if _contains_phrase(raw, self.raw_turns):
            return True
        normalized = " ".join(_words(phrase))
        # ASCII word boundaries also permit labels embedded in unspaced scripts.
        return _contains_phrase(normalized, self.turns)

    def matches(
        self,
        identifier: str,
        label: str | None,
        aliases: Sequence[str] = (),
        description: str | None = None,
    ) -> bool:
        if self.mentions(identifier):
            return True
        phrases = [*aliases]
        if label is not None:
            phrases.append(label)
        if any(self.mentions(phrase) or self.words.intersection(_words(phrase)) for phrase in phrases):
            return True
        return description is not None and bool(self.words.intersection(_words(description)))


def _catalogues(definition: OntologyDefinition) -> dict[str, Mapping[str, _Entry]]:
    return {
        "object_types": definition.object_types,
        "metrics": definition.metrics,
        "relations": definition.relations,
        "named_queries": definition.named_queries,
        "concepts": definition.concepts,
        "rules": definition.rules,
        "functions": definition.functions,
        "actions": definition.actions,
        "action_workflows": definition.action_workflows,
    }


def _lexical_selection(catalogues: Mapping[str, Mapping[str, _Entry]], terms: _QuestionTerms) -> dict[str, set[str]]:
    selected = {name: set() for name in catalogues}
    for name, catalogue in catalogues.items():
        for identifier, item in catalogue.items():
            aliases = item.aliases if isinstance(item, (ObjectDefinition, MetricDefinition, ConceptDefinition)) else ()
            description = item.description if isinstance(item, (NamedQueryDefinition, ConceptDefinition)) else None
            if terms.matches(identifier, item.label, aliases, description):
                selected[name].add(identifier)
    return selected


def _close_dependencies(definition: OntologyDefinition, selected: dict[str, set[str]]) -> None:
    while True:
        previous_size = sum(map(len, selected.values()))
        for name in tuple(selected["metrics"]):
            metric = definition.metrics[name]
            selected["object_types"].add(metric.object_type)
            if metric.formula is not None:
                selected["metrics"].add(metric.formula.metric)
        # Functions are the planner's callable names for their retained metrics.
        selected["functions"].update(
            name for name, function in definition.functions.items() if function.metric in selected["metrics"]
        )
        for name in selected["functions"]:
            selected["metrics"].add(definition.functions[name].metric)
        for name in selected["rules"]:
            rule = definition.rules[name]
            selected["object_types"].add(rule.object_type)
            selected["functions"].update(
                condition.function for condition in rule.conditions if condition.function is not None
            )
        for name in selected["actions"]:
            action = definition.actions[name]
            selected["object_types"].add(action.object_type)
            selected["rules"].update(action.preconditions)
        selected["action_workflows"].update(
            name
            for name, workflow in definition.action_workflows.items()
            if selected["actions"].intersection(workflow.actions)
        )
        for name in selected["action_workflows"]:
            selected["actions"].update(definition.action_workflows[name].actions)
        for name in selected["named_queries"]:
            selected["object_types"].update(definition.named_queries[name].objects)
        for name in selected["relations"]:
            relation = definition.relations[name]
            selected["object_types"].update((relation.source_type, relation.target_type))
        if sum(map(len, selected.values())) == previous_size:
            return


def _relation_neighbourhood(definition: OntologyDefinition, roots: set[str]) -> set[str]:
    """Keep every supported path starting or ending at a resolved object.

    Traverse each direction separately: mixing directions would treat an
    unsupported reverse hop as part of a forward path. Frontiers bound work by
    the graph size and supported hop count, without enumerating every path.
    """
    outgoing: dict[str, list[tuple[str, str]]] = {}
    incoming: dict[str, list[tuple[str, str]]] = {}
    for name, relation in definition.relations.items():
        outgoing.setdefault(relation.source_type, []).append((name, relation.target_type))
        incoming.setdefault(relation.target_type, []).append((name, relation.source_type))
    selected = set()
    for adjacency in (outgoing, incoming):
        frontier = roots
        for _ in range(_MAX_RELATION_HOPS):
            following = set()
            for object_type in frontier:
                for name, neighbour in adjacency.get(object_type, ()):
                    selected.add(name)
                    following.add(neighbour)
            frontier = following
    return selected


def _include_object_context(
    definition: OntologyDefinition, selected: dict[str, set[str]], object_types: set[str]
) -> None:
    for catalogue_name, catalogue in (
        ("metrics", definition.metrics),
        ("rules", definition.rules),
        ("actions", definition.actions),
    ):
        selected[catalogue_name].update(name for name, item in catalogue.items() if item.object_type in object_types)
    selected["named_queries"].update(
        name for name, query in definition.named_queries.items() if object_types.intersection(query.objects)
    )


def select_planning_catalogue(definition: OntologyDefinition, turns: list[str]) -> OntologyDefinition:
    """Return an order-preserving, shallow prompt projection of a large catalogue.

    All lexical matches are retained without ranking or a top-k cutoff. Object
    and property matches retain the object's whole metric/behaviour family;
    specific metric/function matches retain their dependencies. User turns are
    combined so a follow-up keeps earlier objects, metrics and filter fields.

    Lexical selection cannot resolve unstated synonyms or opaque identifiers.
    Empty/unresolved questions retain the full definition. Common words, duplicate
    labels and dense relation graphs can also retain the entire catalogue; this
    deliberately favours ambiguity preservation over a fixed prompt-size limit.
    """
    catalogues = _catalogues(definition)
    if sum(map(len, catalogues.values())) <= _SMALL_CATALOGUE_ITEMS or not any(turn.strip() for turn in turns):
        return definition
    terms = _QuestionTerms(turns)
    selected = _lexical_selection(catalogues, terms)
    object_matches = selected["object_types"].copy()
    _close_dependencies(definition, selected)

    # Resolve fields within already resolved owners first. A shared filter label
    # alone must preserve every possible owner rather than choose one arbitrarily.
    property_scope = selected["object_types"] if selected["object_types"] else definition.object_types.keys()
    for name in property_scope:
        obj = definition.object_types[name]
        if any(
            terms.matches(field, prop.label, prop.aliases) or any(terms.mentions(value) for value in prop.enum)
            for field, prop in obj.properties.items()
        ):
            object_matches.add(name)
    selected["object_types"].update(object_matches)
    _include_object_context(definition, selected, object_matches)
    _close_dependencies(definition, selected)
    if not selected["object_types"]:
        return definition
    selected["relations"].update(_relation_neighbourhood(definition, selected["object_types"]))
    _close_dependencies(definition, selected)
    # A relation may scope a metric on another object. Its retained endpoints
    # need their complete families even when their labels were not in the turns.
    relation_objects = {
        endpoint
        for name in selected["relations"]
        for endpoint in (definition.relations[name].source_type, definition.relations[name].target_type)
    }
    _include_object_context(definition, selected, relation_objects)
    _close_dependencies(definition, selected)
    if all(len(selected[name]) == len(catalogue) for name, catalogue in catalogues.items()):
        return definition

    projection = {
        name: {identifier: item for identifier, item in catalogue.items() if identifier in selected[name]}
        for name, catalogue in catalogues.items()
    }
    return definition.model_copy(
        update={
            **projection,
            "bindings": [binding for binding in definition.bindings if binding.object_type in selected["object_types"]],
            "relation_bindings": {
                name: binding for name, binding in definition.relation_bindings.items() if name in selected["relations"]
            },
        }
    )
