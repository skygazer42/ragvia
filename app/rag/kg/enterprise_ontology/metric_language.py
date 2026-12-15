"""Resolve explicit business filters in the current question and its follow-up chain."""

import re
from collections import defaultdict
from dataclasses import dataclass
from decimal import Decimal

from app.rag.kg.enterprise_ontology.definition import ObjectDefinition, OntologyDefinition, Scalar
from app.rag.kg.enterprise_ontology.metrics import MetricCondition
from app.rag.kg.enterprise_ontology.question_values import QuestionValues

_RESET = re.compile(r"重新查询|重置条件|清除(?:所有)?(?:筛选|条件)|\bstart over\b", re.I)
_FOLLOW_UP = re.compile(
    r"^(?:那|再|改为|改成|换成|还是|沿用|继续|只看|只要|其中|这个|这些|这笔|那笔|同样|它|该|上面|刚才|加上|排除|不限|取消|不限制)"
    r"|其他条件不变"
    r"|再(?:查|核对|算|看)|呢[？?。]?$|\b(?:what about|how about|same as|instead|those|that one|only include)\b",
    re.I,
)
_ADD = re.compile(r"再加|另外|同时|并且|还要|同时满足|\balso\b", re.I)
_OR = re.compile(r"或者|或是|或|\bor\b", re.I)
_OPS = {
    "不少于": "ge",
    "不大于": "le",
    "不高于": "le",
    "不足": "lt",
    "不低于": "ge",
    "大于等于": "ge",
    "至少": "ge",
    ">=": "ge",
    "≥": "ge",
    "不超过": "le",
    "小于等于": "le",
    "至多": "le",
    "<=": "le",
    "≤": "le",
    "高于": "gt",
    "大于": "gt",
    "超过": "gt",
    ">": "gt",
    "低于": "lt",
    "小于": "lt",
    "少于": "lt",
    "<": "lt",
    "不等于": "ne",
    "!=": "ne",
    "≠": "ne",
    "等于": "eq",
    "=": "eq",
    "为": "eq",
}
_NUMBER = r"([+-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?)\s*([万亿千]?)(?!\d|\.\d|\s*[万亿千百%％])"
_OPERATOR = r"\s*(" + "|".join(map(re.escape, _OPS)) + r")\s*"
_LIMIT = re.compile(_OPERATOR + _NUMBER)
_INCOMPLETE = re.compile(_OPERATOR)
_CLEAR_BEFORE = re.compile(r"(?:不限|清除|取消|不限制)\s*$")
_CLEAR_AFTER = re.compile(r"\s*不限")
_EXCLUDE = re.compile(r"(?:排除|剔除|不含|除去)\s*$")
_SUFFIX = re.compile(r"\s*" + _NUMBER + r"\s*元?\s*(以上|以下)")
_BETWEEN = re.compile(r"\s*在?\s*" + _NUMBER + r"\s*(元?)\s*(?:至|到|~|～)\s*" + _NUMBER)
_SAME_FIELD = re.compile(r"^\s*(?:元|件|笔|台|张)?\s*[,，、]?\s*(?:并且|且|同时|并|和|以及|and)\s*", re.I)
_OMITTED_FIELD = re.compile(r"^\s*(?:那|再加上?|加上|改为|改成|只看|同时|且)\s*")
_SCALE = {"": 1, "千": 1000, "万": 10000, "亿": 100000000}
_VALUE = re.compile(r"(?:\s*(?:为|是|等于|=|:|：)\s*|\s+)([A-Za-z0-9_-]+)(?![A-Za-z0-9_-])")
_ALTERNATIVE = re.compile(r"\s*(?:或者|或是|或|\bor\b)\s*([A-Za-z0-9_-]+)(?![A-Za-z0-9_-])", re.I)
_DIRECT_WORDS = re.compile(
    r"[\s，、。？,?]|查询|请查|统计|查看|请问|是多少|多少|本月|这个月|其他条件不变|改为|改成|再加上|加上|"
    r"只看|其中|并且|同时|那|查|且|的|呢|元"
)


def question_turns(history: list[str], question: str) -> list[str]:
    turns = [question]
    for previous in reversed(history):
        current = turns[-1].strip()
        if _RESET.search(current) or not _FOLLOW_UP.search(current):
            break
        turns.append(previous)
    return list(reversed(turns))


def _number(raw: str, scale: str) -> Decimal:
    return Decimal(raw.replace(",", "")) * _SCALE[scale]


def _bounds(text: str) -> tuple[list[tuple[str, Decimal]], int]:
    length = len(text)
    consumed = 0
    result = []
    while text:
        if match := _BETWEEN.match(text):
            lower_unit = match[2] or ("" if match[3] else match[5])
            result.extend((("ge", _number(match[1], lower_unit)), ("le", _number(match[4], match[5]))))
        elif match := _LIMIT.match(text):
            result.append((_OPS[match[1]], _number(match[2], match[3])))
        elif match := _SUFFIX.match(text):
            result.append(("ge" if match[3] == "以上" else "le", _number(match[1], match[2])))
        elif (op := _INCOMPLETE.match(text)) and op[1] != "为":
            raise ValueError("Supply a numeric value and an unambiguous unit for the comparison")
        else:
            break
        rest = text[match.end() :]
        consumed = length - len(rest)
        connector = _SAME_FIELD.match(rest)
        if not connector:
            break
        text = rest[connector.end() :]
    return result, consumed


@dataclass(frozen=True)
class UserConditions:
    filters: dict[str, Scalar]
    comparisons: list[MetricCondition]
    cleared: set[str]
    remaining: list[str]


def explicit_conditions(obj: ObjectDefinition, fields: set[str], turns: list[str]) -> UserConditions:
    names: dict[str, set[str]] = defaultdict(set)
    for field in fields:
        names[field].add(field)
        if label := obj.properties[field].label:
            names[label].add(field)
    if not names:
        return UserConditions({}, [], set(), turns)
    expression = re.compile(
        r"(?<![A-Za-z0-9_])(?:" + "|".join(map(re.escape, sorted(names, key=len, reverse=True))) + r")(?![A-Za-z0-9_])"
    )
    resolved: dict[str, list[MetricCondition]] = {}
    cleared = set()
    remaining = []
    for turn in turns:
        text = QuestionValues(turn).quantities
        cursor = 0
        unparsed = []
        found: dict[str, list[MetricCondition]] = defaultdict(list)
        if prefix := _OMITTED_FIELD.match(text):
            bounds, end = _bounds(text[prefix.end() :])
            if bounds:
                cursor = prefix.end() + end
                prior = [name for name in resolved if obj.properties[name].type in {"number", "integer"}]
                if len(prior) != 1:
                    raise ValueError("Supply the field for the numeric filter")
                [field] = prior
                for op, number in bounds:
                    found[field].append(
                        MetricCondition(field=field, operator=op, values=[obj.properties[field].parse(number)])
                    )
        alternatives = set()
        for match in expression.finditer(text):
            if match.start() < cursor:
                continue
            remainder = text[match.end() :]
            candidates = names[match[0]]
            if len(candidates) != 1:
                if _LIMIT.match(remainder) or _BETWEEN.match(remainder):
                    raise ValueError("Ambiguous metric property label")
                continue
            field = next(iter(candidates))
            prop = obj.properties[field]
            before = text[cursor : match.start()]
            prefix_clear = _CLEAR_BEFORE.search(before)
            suffix_clear = _CLEAR_AFTER.match(remainder)
            if prefix_clear or suffix_clear:
                unparsed.append(before[: prefix_clear.start()] if prefix_clear else before)
                cursor = match.end() + (suffix_clear.end() if suffix_clear else 0)
                resolved.pop(field, None)
                found.pop(field, None)
                cleared.add(field)
                continue
            if prop.type in {"number", "integer"}:
                bounds, end = _bounds(remainder)
                if bounds:
                    unparsed.append(before)
                    cursor = match.end() + end
                for operator, raw in bounds:
                    parsed = prop.parse(raw)
                    found[field].append(MetricCondition(field=field, operator=operator, values=[parsed]))
            elif prop.type == "string":
                value = _VALUE.match(remainder)
                if not value and prop.enum:
                    vocabulary = "|".join(map(re.escape, sorted(prop.enum, key=len, reverse=True)))
                    value = re.match(r"\s*(?:为|是|等于|=|:|：)?\s*(" + vocabulary + r")", remainder)
                if value:
                    excluded = _EXCLUDE.search(before)
                    values = [prop.parse(value[1])]
                    rest = remainder[value.end() :]
                    while (alternative := _ALTERNATIVE.match(rest)) and alternative[1] not in names:
                        alternatives.add(match.end() + len(remainder) - len(rest) + _OR.search(rest).start())
                        values.append(prop.parse(alternative[1]))
                        rest = rest[alternative.end() :]
                    unparsed.append(before[: excluded.start()] if excluded else before)
                    cursor = len(text) - len(rest)
                    op = ("not_in" if excluded else "in") if len(values) > 1 else ("ne" if excluded else "eq")
                    found[field].append(MetricCondition(field=field, operator=op, values=values))
        remaining.append(" ".join([*unparsed, text[cursor:]]))
        if found and any(item.start() not in alternatives for item in _OR.finditer(text)):
            if len(found) != 1 or any(c.operator != "eq" for c in next(iter(found.values()))):
                raise ValueError("Disjunction across fields requires a declared query")
            field, clauses = next(iter(found.items()))
            if len(clauses) < 2:
                raise ValueError("Incomplete list of alternatives")
            found[field] = [MetricCondition(field=field, operator="in", values=[c.values[0] for c in clauses])]
        for field, clauses in found.items():
            cleared.discard(field)
            if _ADD.search(text) and field in resolved:
                resolved[field].extend(clauses)
            else:
                resolved[field] = clauses
    filters = {}
    comparisons = []
    for name, clauses in resolved.items():
        if len(clauses) == 1 and clauses[0].operator == "eq":
            filters[name] = clauses[0].values[0]
        else:
            comparisons.extend(clauses)
    return UserConditions(filters, comparisons, cleared, remaining)


def exact_filtered_metric(definition: OntologyDefinition, turns: list[str]) -> tuple[str, UserConditions] | None:
    """Skip model planning only when a single named measure and all clauses are accounted for."""
    matches = [(key, metric) for key, metric in definition.metrics.items() if metric.label and metric.label in turns[0]]
    if len(matches) != 1:
        return None
    [(key, metric)] = matches
    label = metric.label
    if not label or any(
        label in catalogue or any(item.label == label for item in catalogue.values())
        for catalogue in (definition.functions, definition.named_queries, definition.rules, definition.actions)
    ):
        return None
    obj = definition.object_types[metric.object_type]
    conditions = explicit_conditions(obj, set(metric.allowed_filters), turns)
    if not conditions.filters and not conditions.comparisons:
        return None
    if label not in conditions.remaining[0]:
        return None
    for rest in conditions.remaining:
        if _DIRECT_WORDS.sub("", rest.replace(label, "", 1)):
            return None
    return key, conditions
