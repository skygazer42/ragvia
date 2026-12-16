"""Resolve explicit business filters in the current question and its follow-up chain."""

import re
from collections import defaultdict
from collections.abc import Iterable
from dataclasses import dataclass
from decimal import Decimal
from functools import lru_cache

from app.rag.kg.enterprise_ontology.definition import (
    MetricDefinition,
    ObjectDefinition,
    OntologyDefinition,
    PropertyDefinition,
    Scalar,
)
from app.rag.kg.enterprise_ontology.metrics import MetricCondition, MetricQuery
from app.rag.kg.enterprise_ontology.question_values import QuestionValues

_RESET = re.compile(r"重新查询|重置条件|清除(?:所有)?(?:筛选|条件)|\bstart over\b", re.I)
_FOLLOW_UP = re.compile(
    r"^(?:那|再|改为|改成|换成|还是|沿用|继续|只看|只要|其中|这个|这些|这笔|那笔|同样|它|该|上面|刚才|加上|排除|不限|取消|不限制)"
    r"|^(?:并且|且|同时|还要|另外|剔除)|其他条件不变"
    r"|再(?:查|核对|算|看)|呢[？?。]?$|\b(?:what about|how about|same as|instead|those|that one|only include)\b",
    re.I,
)
_ADD = re.compile(
    r"^(?:那|再)?(?:加上?|另外|同时|并且|还要|且|排除|剔除)|再加|\b(?:also|exclude|excluding|without)\b", re.I
)
_OR = re.compile(r"或者|或是|或|\bor\b", re.I)
_OPS = {
    "不少于": "ge",
    "不小于": "ge",
    "不大于": "le",
    "不高于": "le",
    "不足": "lt",
    "不到": "lt",
    "不低于": "ge",
    "大于等于": "ge",
    "至少": "ge",
    "达到": "ge",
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
    "不含": "ne",
    "不是": "ne",
    "!=": "ne",
    "≠": "ne",
    "等于": "eq",
    "=": "eq",
    "为": "eq",
}
_LITERAL = r"[+-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?"
_OPERATOR = r"\s*(" + "|".join(map(re.escape, _OPS)) + r")\s*"
_INCOMPLETE = re.compile(_OPERATOR)
_INVERT = {"eq": "ne", "ne": "eq", "gt": "le", "lt": "ge", "ge": "lt", "le": "gt", "in": "not_in", "not_in": "in"}
_REVERSE = {"eq": "eq", "ne": "ne", "gt": "lt", "lt": "gt", "ge": "le", "le": "ge"}
_UNRESOLVED_REVERSE = re.compile(r"(?:>=|<=|!=|[<>≤≥=≠])\s*$")
_CLEAR_BEFORE = re.compile(r"(?:不限|清除|取消|不限制)\s*$")
_CLEAR_AFTER = re.compile(r"\s*不限")
_EXCLUSION_VERBS = r"(?:排除|剔除|不含|不包括|除去|去掉|\b(?:exclude|excluding|without|except)\b)"
_EXCLUDE = re.compile(_EXCLUSION_VERBS + r"\s*$", re.I)
_ENUM_EXCLUDE = re.compile(r"(?:" + _EXCLUSION_VERBS + r"|不是|不为|不等于|非|\bnot\b)\s*$", re.I)
_SAME_FIELD = re.compile(r"^\s*(?:[,，、]\s*(?:并且|且|但)?|并且|且|同时|并|和|以及|但|and)\s*", re.I)
_OMITTED_FIELD = re.compile(r"^\s*(?:那|再加上?|加上|改为|改成|只看|同时|并且|且)\s*")
_SCALE = {"": 1, "千": 1000, "万": 10000, "亿": 100000000}
_STRING_PREFIX = re.compile(
    r"(?:\s*(?:(?P<negative>不是|不为|不等于|不含|不包括|!=|≠|\b(?:is not|not in|not)\b)|"
    r"为|是|等于|包括|包含|=|:|：|\b(?:is|in|equals)\b)\s*|\s+)",
    re.I,
)
_VALUE = re.compile(r"([A-Za-z0-9_-]+)(?![A-Za-z0-9_-])")
_QUOTED = re.compile(r'(?:"([^"]+)"|“([^”]+)”|‘([^’]+)’|「([^」]+)」)')
_LIST_SEPARATOR = r"\s*(?:或者|或是|或|\bor\b|、)\s*"
_ALTERNATIVE = re.compile(_LIST_SEPARATOR, re.I)
_ENUM_ALTERNATIVE = re.compile(
    r"\s*(?:[,，、]\s*(?:(?:以及|和|与|\band\b)\s*)?|或者|或是|或|以及|和|与|及|\band\b|\bor\b)\s*",
    re.I,
)
_ENUM_AFTER = re.compile(r"^(?:$|[\s，。！？,?!；;、\n]|的|呢|并且|且|同时|以及|和|与|及|或是|或者|或)")
_IMPLICIT_BEFORE = re.compile(
    r"(?:^|[，。！？,?!；;、\n]|并且|且|同时|以及|和|与|及|或者|或是|或|\band\b|\bor\b)\s*"
    r"(?:(?:请帮我|帮我|请问|请|查询|统计|查看|只看|只要|查|排除|剔除|不含|不包括|除去|去掉|不是|不为|不等于|非|"
    r"改成|改为|换成|那|再|\b(?:only include|include|exclude|excluding|without|except|not|show|query|find|check|where|also)\b)\s*)*$",
    re.I,
)
_QUANTITY_END = r"(?=\s*(?:$|[，。！？,?!；;、\n<>=≤≥≠!~～]|且|并且|同时|但|和|与|以及|的|呢|以上|以下|之间|至|到|或|\band\b|\bor\b))"
_DIRECT_WORDS = re.compile(
    r"[\s，、。？,?]|请帮我|帮我|请问|请|查询|统计|查看|一下|是多少|多少|本月|这个月|其他条件不变|改为|改成|再加上|加上|"
    r"只看|其中|并且|同时|那|查|且|的|呢|核算|核对"
)
_AGGREGATES = {
    "sum": re.compile(r"加总|求和|总和|合计"),
    "avg": re.compile(r"平均|均值"),
    "max": re.compile(r"最高|最大"),
    "min": re.compile(r"最低|最小"),
    "count": re.compile(r"多少笔|几笔|多少单|有几单|多少张|几张"),
}
_GROUP = re.compile(r"按(?:照)?\s*([^，。？！,?!；;\n]{1,64}?)\s*分组")
_UNGROUP = re.compile(r"不再分组|不分组|取消分组|合并所有分组")


def requested_aggregate(text: str) -> str | None:
    kinds = [kind for kind, pattern in _AGGREGATES.items() if pattern.search(text)]
    return kinds[0] if len(kinds) == 1 else None


def requested_group(turns: list[str]) -> str | None:
    """None leaves grouping unspecified. An empty string explicitly clears it."""
    for text in reversed(turns):
        if _UNGROUP.search(text):
            return ""
        if match := _GROUP.search(text):
            return match[1].strip()
    return None


def group_fields(definition: OntologyDefinition, metric: MetricDefinition, group: str) -> list[str]:
    obj = definition.object_types[metric.object_type]
    primary = {binding.object_type: binding for binding in definition.bindings if binding.role == "primary"}
    links: dict[str, set[str]] = defaultdict(set)
    for key, mapping in definition.relation_bindings.items():
        relation = definition.relations[key]
        if mapping.bridge_asset_id or len(mapping.source_columns) != 1:
            continue
        for local, remote, columns, target in (
            (relation.source_type, relation.target_type, mapping.source_columns, mapping.target_columns),
            (relation.target_type, relation.source_type, mapping.target_columns, mapping.source_columns),
        ):
            if local == metric.object_type and target == primary[remote].identity_columns:
                owner = definition.object_types[remote]
                links[columns[0]].update([remote, *owner.aliases])
                if owner.label:
                    links[columns[0]].add(owner.label)
    resolved = []
    for name in re.split(r"\s*(?:和|与|、)\s*", group):
        matches = []
        for field in metric.dimensions:
            prop = obj.properties[field]
            labels = {field, prop.label, *prop.aliases}
            if links:
                labels.update(links[primary[metric.object_type].columns[field].column])
            if name in labels:
                matches.append(field)
        if len(matches) != 1:
            return []
        resolved.extend(matches)
    return list(dict.fromkeys(resolved))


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


@dataclass(frozen=True)
class _Comparisons:
    limit: re.Pattern[str]
    suffix: re.Pattern[str]
    between: re.Pattern[str]
    between_and: re.Pattern[str]
    range_start: re.Pattern[str]
    alternative: re.Pattern[str]
    reverse: re.Pattern[str]


@lru_cache(maxsize=128)
def _comparisons(units: tuple[str, ...]) -> _Comparisons:
    # A declared token (e.g. a unit beginning with 千) wins over the numeric scale.
    spellings = "|".join(map(re.escape, units)) if units else r"元|件|笔|台|张"
    number = (
        rf"({_LITERAL})\s*((?!(?:{spellings}))[万亿千]|)\s*({spellings})?"
        r"(?![0-9A-Za-z_]|[.,]\d|\s*[万亿千百%％])" + _QUANTITY_END
    )
    return _Comparisons(
        limit=re.compile(_OPERATOR + number),
        suffix=re.compile(r"\s*" + number + r"\s*(以上|以下)"),
        between=re.compile(r"\s*(?:在|为|介于)?\s*" + number + r"\s*(?:至|到|~|～)\s*" + number + r"(?:\s*之间)?"),
        between_and=re.compile(r"\s*介于\s*" + number + r"\s*(?:和|与)\s*" + number + r"(?:\s*之间)?"),
        range_start=re.compile(rf"\s*(?:介于|(?:在|为)?\s*{_LITERAL}\s*[万亿千]?\s*(?:{spellings})?\s*(?:至|到|~|～))"),
        alternative=re.compile(_LIST_SEPARATOR + number, re.I),
        reverse=re.compile(r"(?<![0-9A-Za-z_.,+-])" + number + _OPERATOR + r"$"),
    )


def _bounds(text: str, syntax: _Comparisons) -> tuple[list[tuple[str, Decimal]], int]:
    length = len(text)
    consumed = 0
    result = []
    while text:
        if match := syntax.between.match(text) or syntax.between_and.match(text):
            lower_scale = match[2] or ("" if match[3] else match[5])
            result.extend((("ge", _number(match[1], lower_scale)), ("le", _number(match[4], match[5]))))
        elif syntax.range_start.match(text):
            raise ValueError("Supply both endpoints of the range with compatible units")
        elif match := syntax.limit.match(text):
            result.append((_OPS[match[1]], _number(match[2], match[3])))
        elif match := syntax.suffix.match(text):
            result.append(("ge" if match[4] == "以上" else "le", _number(match[1], match[2])))
        elif (op := _INCOMPLETE.match(text)) and (op[1] != "为" or re.match(r"[+-]?\d", text[op.end() :])):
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


def _numeric_clauses(
    field: str, prop: PropertyDefinition, text: str, excluded: bool, syntax: _Comparisons
) -> tuple[list[MetricCondition], int]:
    bounds, end = _bounds(text, syntax)
    if not bounds:
        return [], 0
    if len(bounds) == 1 and bounds[0][0] == "eq":
        values = [prop.parse(bounds[0][1])]
        while more := syntax.alternative.match(text, end):
            values.append(prop.parse(_number(more[1], more[2])))
            end = more.end()
        if len(values) > 1:
            return [MetricCondition(field=field, operator="not_in" if excluded else "in", values=values)], end
    if excluded and len(bounds) != 1:
        raise ValueError("Excluding a range requires a disjunction")
    return [
        MetricCondition(field=field, operator=_INVERT[op] if excluded else op, values=[prop.parse(value)])
        for op, value in bounds
    ], end


def _string_clause(
    field: str,
    prop: PropertyDefinition,
    text: str,
    excluded: bool,
    names: set[str],
    *,
    enum_values: set[str],
    labelled: bool = True,
) -> tuple[MetricCondition, int] | None:
    prefix = _STRING_PREFIX.match(text) if labelled else None
    if not prefix and not prop.enum:
        return None
    if prefix and prefix["negative"]:
        excluded = not excluded
    pos = prefix.end() if prefix else 0
    values = []
    vocabulary = sorted(prop.enum, key=len, reverse=True)
    while True:
        if quoted := _QUOTED.match(text, pos):
            value = next(part for part in quoted.groups() if part is not None)
            end = quoted.end()
        elif prop.enum:
            value = next(
                (
                    item
                    for item in vocabulary
                    if text.startswith(item, pos) and _ENUM_AFTER.match(text[pos + len(item) :])
                ),
                None,
            )
            if value is None:
                if not values and (token := _VALUE.match(text, pos)):
                    prop.parse(token[1])
                if not values and prefix and prefix[0].strip() and text[pos:].strip():
                    raise ValueError("Value is outside the declared enumeration")
                if values:
                    terminal_comma = not text[pos:].strip() and text.rstrip().endswith((",", "，"))
                    known_clause = any(text.startswith(name, pos) for name in names)
                    other_value = any(
                        text.startswith(item, pos) and _ENUM_AFTER.match(text[pos + len(item) :])
                        for item in enum_values - set(prop.enum)
                    )
                    if excluded and other_value:
                        raise ValueError("Supply explicit fields for exclusions across properties")
                    if not (
                        terminal_comma
                        or known_clause
                        or other_value
                        or _DIRECT_WORDS.match(text, pos)
                        or _INCOMPLETE.match(text, pos)
                    ):
                        raise ValueError("Supply a declared value or field after the list separator")
                break
            end = pos + len(value)
        elif token := _VALUE.match(text, pos):
            value, end = token[1], token.end()
        else:
            break
        if values and value in names and value not in prop.enum and not quoted:
            break
        values.append(prop.parse(value))
        consumed = end
        separator = (_ENUM_ALTERNATIVE if prop.enum else _ALTERNATIVE).match(text, end)
        if not separator:
            break
        pos = separator.end()
    if not values:
        return None
    operator = ("not_in" if excluded else "in") if len(values) > 1 else ("ne" if excluded else "eq")
    return MetricCondition(field=field, operator=operator, values=values), consumed


@dataclass(frozen=True)
class UserConditions:
    filters: dict[str, Scalar]
    comparisons: list[MetricCondition]
    cleared: set[str]
    remaining: list[str]


def _measurement_units(obj: ObjectDefinition, measures: Iterable[MetricDefinition]) -> dict[str, set[str]]:
    """Only explicitly declared units and untransformed metric units denote source quantities."""
    units: dict[str, set[str]] = defaultdict(set)
    for field, prop in obj.properties.items():
        if prop.unit:
            for unit in (prop.unit, *prop.unit_aliases):
                units[unit].add(field)
    for metric in measures:
        if not metric.unit or metric.formula or metric.aggregate not in {"sum", "min", "max", "avg"}:
            continue
        prop = obj.properties[metric.property]
        if not prop.unit and not prop.multiple and prop.type in {"number", "integer"}:
            units[metric.unit].add(metric.property)
    return units


def _term_expression(terms: Iterable[str]) -> re.Pattern[str]:
    alternatives = "|".join(map(re.escape, sorted(set(terms), key=len, reverse=True)))
    return re.compile(r"(?<![A-Za-z0-9_-])(?:" + (alternatives or r"(?!)") + r")(?![A-Za-z0-9_-])")


def _metric_spans(text: str, measures: Iterable[MetricDefinition]) -> list[tuple[int, int]]:
    terms = [name for metric in measures for name in (metric.label, *metric.aliases) if name]
    return [match.span() for match in _term_expression(terms).finditer(text)]


def _check_filter_field(obj: ObjectDefinition, fields: set[str], field: str) -> None:
    if field not in fields or obj.properties[field].multiple:
        raise ValueError("The requested property is not a scalar filter field")


def _declared_enum_clauses(
    obj: ObjectDefinition,
    fields: set[str],
    names: set[str],
    text: str,
    measures: tuple[MetricDefinition, ...],
    *,
    stops: set[str],
) -> tuple[list[MetricCondition], str]:
    owners: dict[str, set[str]] = defaultdict(set)
    for field, prop in obj.properties.items():
        for value in prop.enum:
            owners[value].add(field)
    protected = _metric_spans(text, measures)
    field_spans = [match.span() for match in _term_expression(names).finditer(text)]
    result = []
    remaining = []
    cursor = 0
    for match in _term_expression(owners).finditer(text):
        if match.start() < cursor or any(start < match.end() and match.start() < end for start, end in protected):
            continue
        if any(start <= match.start() and match.end() <= end for start, end in field_spans):
            continue
        if not _IMPLICIT_BEFORE.search(text[cursor : match.start()]) or not _ENUM_AFTER.match(text[match.end() :]):
            continue
        candidates = owners[match[0]]
        if len(candidates) != 1:
            raise ValueError("Supply a unique field for this enumerated value")
        field = next(iter(candidates))
        _check_filter_field(obj, fields, field)
        before = text[cursor : match.start()]
        exclude = _ENUM_EXCLUDE.search(before)
        parsed = _string_clause(
            field,
            obj.properties[field],
            text[match.start() :],
            bool(exclude),
            stops,
            enum_values=set(owners),
            labelled=False,
        )
        condition, end = parsed
        if any(len(owners[value]) != 1 for value in condition.values):
            raise ValueError("Supply a unique field for this enumerated value")
        result.append(condition)
        remaining.append(before[: exclude.start()] if exclude else before)
        cursor = match.start() + end
    remaining.append(text[cursor:])
    return result, " ".join(remaining)


def _unit_clauses(
    obj: ObjectDefinition,
    fields: set[str],
    units: dict[str, set[str]],
    text: str,
    measures: tuple[MetricDefinition, ...],
) -> tuple[list[MetricCondition], str]:
    if not units:
        return [], text
    syntax = _comparisons(tuple(sorted(units, key=len, reverse=True)))
    protected = _metric_spans(text, measures)
    subjects = [name for name in (obj.label, *obj.aliases) if name]
    subjects.extend(name for metric in measures for name in (metric.label, *metric.aliases) if name)
    subject = _term_expression(subjects)
    result = []
    remaining = []
    cursor = 0
    matches = [
        (match, {match[index] for index in indices if match[index]})
        for pattern, indices in (
            (syntax.limit, (4,)),
            (syntax.suffix, (3,)),
            (syntax.between, (3, 6)),
            (syntax.between_and, (3, 6)),
        )
        for match in pattern.finditer(text)
    ]
    for match, tokens in sorted(matches, key=lambda item: (item[0].start(), -item[0].end())):
        if not tokens or match.start() < cursor:
            continue
        if any(start < match.end() and match.start() < end for start, end in protected):
            continue
        before = text[cursor : match.start()]
        if not _IMPLICIT_BEFORE.search(before):
            continue
        candidates = set.intersection(*(units[token] for token in tokens))
        if len(candidates) != 1:
            raise ValueError("Supply a unique field for this measurement unit")
        field = next(iter(candidates))
        _check_filter_field(obj, fields, field)
        exclude = _EXCLUDE.search(before)
        field_syntax = _comparisons(
            tuple(sorted((unit for unit in units if field in units[unit]), key=len, reverse=True))
        )
        clauses, end = _numeric_clauses(
            field, obj.properties[field], text[match.start() :], bool(exclude), field_syntax
        )
        if qualifier := re.match(r"\s*的\s*", text[match.start() + end :]):
            if not subject.match(text, match.start() + end + qualifier.end()):
                continue
        result.extend(clauses)
        remaining.append(before[: exclude.start()] if exclude else before)
        cursor = match.start() + end
    remaining.append(text[cursor:])
    return result, " ".join(remaining)


def explicit_conditions(
    obj: ObjectDefinition, fields: set[str], turns: list[str], *, measures: Iterable[MetricDefinition] = ()
) -> UserConditions:
    names: dict[str, set[str]] = defaultdict(set)
    measures = tuple(measures)
    for field, prop in obj.properties.items():
        for name in (field, prop.label, *prop.aliases):
            if name:
                names[name].add(field)
    expression = re.compile(
        r"(?<![A-Za-z0-9_])(?:"
        + "|".join(map(re.escape, sorted(names, key=len, reverse=True)))
        + r")(?:(?![A-Za-z0-9_])|(?<=[\u3400-\u9fff])(?=\d))"
    )
    units = _measurement_units(obj, measures)
    subjects = set(obj.aliases)
    if obj.label:
        subjects.add(obj.label)
    subject_names = "|".join(map(re.escape, sorted(subjects, key=len, reverse=True))) or r"(?!)"
    exclusion = re.compile(
        rf"(?P<prefix>(?:^|[，。！？,?!；;\n])\s*(?:(?:那|再)?(?:把|{_EXCLUSION_VERBS})\s*)?)"
        rf"(?P<field>{expression.pattern})?(?P<operation>{_OPERATOR})(?P<number>{_LITERAL})"
        rf"\s*(?P<unit>[^\s，。！？,?!；;\n\d]{{1,32}}?)\s*的\s*(?:{subject_names})"
        r"(?P<removal>\s*去掉)?(?=\s*(?:[，。！？,?!；;\n]|$))"
    )

    def name_field(match: re.Match[str]) -> str:
        prefix = match["prefix"]
        if not (_EXCLUDE.search(prefix) or match["removal"]):
            return match[0]
        unit = match["unit"]
        scale = ""
        if unit not in units and unit[0] in _SCALE and unit[1:] in units:
            scale, unit = unit[0], unit[1:]
        candidates = units.get(unit, set())
        if match["field"]:
            if len(names[match["field"]]) != 1:
                raise ValueError("Ambiguous metric property label")
            candidates = candidates & names[match["field"]]
        if len(candidates) != 1 or not candidates <= fields:
            raise ValueError("Supply a unique field for this measurement unit")
        if not _EXCLUDE.search(prefix):
            prefix += "排除"
        return f"{prefix}{next(iter(candidates))} {match['operation']}{match['number']}{scale}{unit} "

    def syntax_for(field: str) -> _Comparisons:
        return _comparisons(tuple(sorted((u for u in units if field in units[u]), key=len, reverse=True)))

    field_names = set(names)
    string_names = field_names | subjects
    enum_values = {value for prop in obj.properties.values() for value in prop.enum}
    string_names.update(name for metric in measures for name in (metric.label, *metric.aliases) if name)
    all_syntax = _comparisons(tuple(sorted(units, key=len, reverse=True)))
    resolved: dict[str, list[MetricCondition]] = {}
    cleared = set()
    remaining = []
    for turn in turns:
        text = exclusion.sub(name_field, QuestionValues(turn).quantities)
        protected = _metric_spans(text, measures)
        cursor = 0
        unparsed = []
        found: dict[str, list[MetricCondition]] = defaultdict(list)
        if prefix := _OMITTED_FIELD.match(text):
            prior = [name for name in resolved if obj.properties[name].type in {"number", "integer"}]
            syntax = syntax_for(prior[0]) if len(prior) == 1 else _comparisons(())
            rest = text[prefix.end() :]
            quantity = all_syntax.limit.match(rest)
            unit_subject = (
                quantity is not None
                and quantity[4] in units
                and (len(prior) != 1 or prior[0] not in units[quantity[4]])
            )
            bounds, end = ([], 0) if unit_subject else _bounds(rest, syntax)
            if bounds:
                cursor = prefix.end() + end
                if len(prior) != 1:
                    raise ValueError("Supply the field for the numeric filter")
                [field] = prior
                for op, number in bounds:
                    found[field].append(
                        MetricCondition(field=field, operator=op, values=[obj.properties[field].parse(number)])
                    )
        for match in expression.finditer(text):
            if match.start() < cursor or any(start < match.end() and match.start() < end for start, end in protected):
                continue
            remainder = text[match.end() :]
            candidates = names[match[0]]
            if len(candidates) != 1:
                adjacent_value = any(
                    remainder.startswith(value) and _ENUM_AFTER.match(remainder[len(value) :])
                    for field in candidates
                    for value in obj.properties[field].enum
                )
                if (
                    _STRING_PREFIX.match(remainder)
                    or _INCOMPLETE.match(remainder)
                    or all_syntax.range_start.match(remainder)
                    or all_syntax.suffix.match(remainder)
                    or all_syntax.reverse.search(text[cursor : match.start()])
                    or adjacent_value
                ):
                    raise ValueError("Ambiguous metric property label")
                continue
            field = next(iter(candidates))
            prop = obj.properties[field]
            before = text[cursor : match.start()]
            prefix_clear = _CLEAR_BEFORE.search(before)
            suffix_clear = _CLEAR_AFTER.match(remainder)
            if prefix_clear or suffix_clear:
                _check_filter_field(obj, fields, field)
                unparsed.append(before[: prefix_clear.start()] if prefix_clear else before)
                cursor = match.end() + (suffix_clear.end() if suffix_clear else 0)
                resolved.pop(field, None)
                found.pop(field, None)
                cleared.add(field)
                continue
            exclude = _EXCLUDE.search(before)
            if prop.type in {"number", "integer"}:
                clauses, end = _numeric_clauses(field, prop, remainder, bool(exclude), syntax_for(field))
                if reverse := syntax_for(field).reverse.search(before):
                    operation = _REVERSE[_OPS[reverse[4]]]
                    exclude = _EXCLUDE.search(before[: reverse.start()])
                    if exclude and clauses:
                        raise ValueError("Excluding a chained comparison requires a disjunction")
                    if exclude:
                        operation = _INVERT[operation]
                    clauses.insert(
                        0,
                        MetricCondition(
                            field=field, operator=operation, values=[prop.parse(_number(reverse[1], reverse[2]))]
                        ),
                    )
                    before = before[: reverse.start()]
                elif _UNRESOLVED_REVERSE.search(before):
                    raise ValueError("Supply a numeric value and a compatible unit before the property")
                if not clauses:
                    continue
                found[field].extend(clauses)
            elif prop.type == "string":
                parsed = _string_clause(field, prop, remainder, bool(exclude), string_names, enum_values=enum_values)
                if not parsed:
                    continue
                condition, end = parsed
                found[field].append(condition)
            else:
                continue
            _check_filter_field(obj, fields, field)
            unparsed.append(before[: exclude.start()] if exclude else before)
            cursor = match.end() + end
        residual = " ".join([*unparsed, text[cursor:]])
        enums, residual = _declared_enum_clauses(obj, fields, field_names, residual, measures, stops=string_names)
        quantities, residual = _unit_clauses(obj, fields, units, residual, measures)
        for condition in [*enums, *quantities]:
            found[condition.field].append(condition)
        remaining.append(residual)
        if found and _OR.search(remaining[-1]):
            if len(found) != 1 or any(c.operator != "eq" for c in next(iter(found.values()))):
                raise ValueError("Disjunction across fields requires a declared query")
            field, clauses = next(iter(found.items()))
            if len(clauses) != len(_OR.findall(remaining[-1])) + 1:
                raise ValueError("Incomplete list of alternatives")
            found[field] = [MetricCondition(field=field, operator="in", values=[c.values[0] for c in clauses])]
        for field, clauses in found.items():
            cleared.discard(field)
            if _ADD.search(text.strip()) and field in resolved:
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


def exact_metric_query(definition: OntologyDefinition, turns: list[str]) -> tuple[str, MetricQuery] | None:
    """Use a declared measure only when every part of the request has a known meaning."""
    words = set(re.findall(r"[A-Za-z0-9_-]+", turns[0]))
    matches = []
    for key, metric in definition.metrics.items():
        names = [name for name in (metric.label, *metric.aliases) if name and name in turns[0]]
        if key in words:
            names.append(key)
        if names:
            matches.append((key, metric, max(names, key=len)))
    if len(matches) != 1:
        return None
    [(key, metric, label)] = matches
    if any(
        label in catalogue or any(item.label == label for item in catalogue.values())
        for catalogue in (definition.functions, definition.named_queries, definition.rules, definition.actions)
    ):
        return None
    obj = definition.object_types[metric.object_type]
    measures = (m for m in definition.metrics.values() if m.object_type == metric.object_type)
    conditions = explicit_conditions(obj, set(metric.allowed_filters), turns, measures=measures)
    if label not in conditions.remaining[0]:
        return None
    group = requested_group(turns)
    dimensions = group_fields(definition, metric, group) if group else []
    if group and not dimensions:
        return None
    for rest in conditions.remaining:
        rest = _GROUP.sub("", rest) if dimensions else rest
        residual = _DIRECT_WORDS.sub("", rest.replace(label, "", 1))
        if (
            residual
            and residual not in (obj.label, *obj.aliases)
            and metric.label not in {residual + "总额", residual + "数量", residual + "总数"}
        ):
            return None
    return key, MetricQuery(filters=conditions.filters, conditions=conditions.comparisons, group_by=dimensions)


@dataclass(frozen=True)
class MetricSelection:
    intent: str
    choices: dict[str, str]
    conditions: UserConditions


def sum_selection(definition: OntologyDefinition, text: str) -> MetricSelection | None:
    """Constrain the model to choosing a label when all filters are already grounded."""
    if not re.search(r"加总|求和", text):
        return None
    options = {
        key: metric
        for key, metric in definition.metrics.items()
        if metric.aggregate == "sum" and not metric.formula and metric.label
    }
    types = {metric.object_type for metric in options.values()}
    if len(types) != 1 or len(options) > 32:
        return None
    obj = definition.object_types[next(iter(types))]
    fields = set().union(*(m.allowed_filters for m in options.values()))
    conditions = explicit_conditions(obj, fields, [text], measures=options.values())
    used = conditions.filters.keys() | {item.field for item in conditions.comparisons}
    if not used:
        return None
    residual = re.sub(r"[\s，。？！、,?!]|请帮我|帮我|请把|一下|的|元|且", "", conditions.remaining[0])
    match = re.fullmatch(r"把?([\u4e00-\u9fff]{1,32})(加总|求和)", residual)
    if not match:
        return None
    subject, verb = match.groups()
    choices = {
        key: metric.label
        for key, metric in options.items()
        if used <= set(metric.allowed_filters)
        and (
            subject in (obj.label, *obj.aliases)
            or metric.label in {subject + "总额", subject + "合计", subject + "总和"}
        )
    }
    if not choices or len(set(choices.values())) != len(choices):
        return None
    return MetricSelection(subject + verb, choices, conditions)
