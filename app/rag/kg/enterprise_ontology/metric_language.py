"""Resolve explicit business filters in the current question and its follow-up chain."""

import re
from collections import defaultdict
from dataclasses import dataclass
from decimal import Decimal

from app.rag.kg.enterprise_ontology.definition import (
    MetricDefinition,
    ObjectDefinition,
    OntologyDefinition,
    PropertyDefinition,
    Scalar,
)
from app.rag.kg.enterprise_ontology.metrics import MetricCondition
from app.rag.kg.enterprise_ontology.question_values import QuestionValues

_RESET = re.compile(r"重新查询|重置条件|清除(?:所有)?(?:筛选|条件)|\bstart over\b", re.I)
_FOLLOW_UP = re.compile(
    r"^(?:那|再|改为|改成|换成|还是|沿用|继续|只看|只要|其中|这个|这些|这笔|那笔|同样|它|该|上面|刚才|加上|排除|不限|取消|不限制)"
    r"|^(?:并且|且|同时|还要|另外|剔除)|其他条件不变"
    r"|再(?:查|核对|算|看)|呢[？?。]?$|\b(?:what about|how about|same as|instead|those|that one|only include)\b",
    re.I,
)
_ADD = re.compile(r"^(?:那|再)?(?:加上?|另外|同时|并且|还要|且|排除|剔除)|再加|\balso\b", re.I)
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
_NUMBER = r"([+-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?)\s*([万亿千]?)(?![0-9A-Za-z_]|[.,]\d|\s*[万亿千百%％])"
_OPERATOR = r"\s*(" + "|".join(map(re.escape, _OPS)) + r")\s*"
_LIMIT = re.compile(_OPERATOR + _NUMBER)
_INCOMPLETE = re.compile(_OPERATOR)
_INVERT = {"eq": "ne", "ne": "eq", "gt": "le", "lt": "ge", "ge": "lt", "le": "gt", "in": "not_in", "not_in": "in"}
_CLEAR_BEFORE = re.compile(r"(?:不限|清除|取消|不限制)\s*$")
_CLEAR_AFTER = re.compile(r"\s*不限")
_EXCLUSION_VERBS = r"(?:排除|剔除|不含|除去|去掉)"
_EXCLUDE = re.compile(_EXCLUSION_VERBS + r"\s*$")
_SUFFIX = re.compile(r"\s*" + _NUMBER + r"\s*元?\s*(以上|以下)")
_BETWEEN = re.compile(
    r"\s*(?:在|为|介于)?\s*" + _NUMBER + r"\s*(元?)\s*(?:至|到|~|～)\s*" + _NUMBER + r"(?:\s*元?\s*之间)?"
)
_BETWEEN_AND = re.compile(r"\s*介于\s*" + _NUMBER + r"\s*(元?)\s*(?:和|与)\s*" + _NUMBER + r"(?:\s*元?\s*之间)?")
_RANGE_START = re.compile(r"\s*(?:介于|(?:在|为)?\s*[+-]?\d[\d.,]*\s*[万亿千]?\s*元?\s*(?:至|到|~|～))")
_SAME_FIELD = re.compile(
    r"^\s*(?:元|件|笔|台|张)?\s*(?:[,，、]\s*(?:并且|且|但)?|并且|且|同时|并|和|以及|但|and)\s*", re.I
)
_OMITTED_FIELD = re.compile(r"^\s*(?:那|再加上?|加上|改为|改成|只看|同时|并且|且)\s*")
_SCALE = {"": 1, "千": 1000, "万": 10000, "亿": 100000000}
_STRING_PREFIX = re.compile(r"(?:\s*(?:(?P<negative>不是|不为|不等于|!=|≠)|为|是|等于|=|:|：)\s*|\s+)")
_VALUE = re.compile(r"([A-Za-z0-9_-]+)(?![A-Za-z0-9_-])")
_QUOTED = re.compile(r'(?:"([^"]+)"|“([^”]+)”|‘([^’]+)’|「([^」]+)」)')
_LIST_SEPARATOR = r"\s*(?:或者|或是|或|\bor\b|、)\s*"
_ALTERNATIVE = re.compile(_LIST_SEPARATOR, re.I)
_NUMERIC_ALTERNATIVE = re.compile(r"\s*元?" + _LIST_SEPARATOR + _NUMBER, re.I)
_DIRECT_WORDS = re.compile(
    r"[\s，、。？,?]|查询|请查|统计|查看|请问|是多少|多少|本月|这个月|其他条件不变|改为|改成|再加上|加上|"
    r"只看|其中|并且|同时|那|查|且|的|呢|元|核算|核对|请核对"
)
_AGGREGATES = {
    "sum": re.compile(r"加总|求和|总和|合计金额"),
    "avg": re.compile(r"平均(?:每笔|每单)?金额|平均值|均值|平均每笔|平均每单|平均价"),
    "max": re.compile(r"最高金额|最大金额|最大值|最高价"),
    "min": re.compile(r"最低金额|最小金额|最小值|最低价"),
    "count": re.compile(r"多少笔|几笔|多少单|有几单|多少张|几张"),
}
_GROUP = re.compile(r"按(?:照)?\s*([^，。？！,?!；;\n]{1,64}?)\s*分组")
_UNGROUP = re.compile(r"不再分组|不分组|取消分组|合并所有分组")
_UNLABELLED_DIMENSIONS = {"customer": "客户"}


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
    resolved = []
    for name in re.split(r"\s*(?:和|与|、)\s*", group):
        matches = []
        for field in metric.dimensions:
            label = obj.properties[field].label
            labels = {field, label if label is not None else _UNLABELLED_DIMENSIONS.get(field)}
            # A foreign key can be named by its published object label, e.g. 设备 for equipment_id.
            owner = definition.object_types.get(field.removesuffix("_id"))
            if owner is not None and field in owner.key:
                labels.update([owner.label, *owner.aliases])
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


def _bounds(text: str) -> tuple[list[tuple[str, Decimal]], int]:
    length = len(text)
    consumed = 0
    result = []
    while text:
        if match := _BETWEEN.match(text) or _BETWEEN_AND.match(text):
            lower_unit = match[2] or ("" if match[3] else match[5])
            result.extend((("ge", _number(match[1], lower_unit)), ("le", _number(match[4], match[5]))))
        elif _RANGE_START.match(text):
            raise ValueError("Supply both endpoints of the range with compatible units")
        elif match := _LIMIT.match(text):
            result.append((_OPS[match[1]], _number(match[2], match[3])))
        elif match := _SUFFIX.match(text):
            result.append(("ge" if match[3] == "以上" else "le", _number(match[1], match[2])))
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
    field: str, prop: PropertyDefinition, text: str, excluded: bool
) -> tuple[list[MetricCondition], int]:
    bounds, end = _bounds(text)
    if not bounds:
        return [], 0
    if len(bounds) == 1 and bounds[0][0] == "eq":
        values = [prop.parse(bounds[0][1])]
        while more := _NUMERIC_ALTERNATIVE.match(text, end):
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
    field: str, prop: PropertyDefinition, text: str, excluded: bool, names: set[str]
) -> tuple[MetricCondition, int] | None:
    prefix = _STRING_PREFIX.match(text)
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
        elif token := _VALUE.match(text, pos):
            value, end = token[1], token.end()
        else:
            value = next((item for item in vocabulary if text.startswith(item, pos)), None)
            if value is None:
                break
            end = pos + len(value)
        if values and value in names and not quoted:
            break
        values.append(prop.parse(value))
        consumed = end
        separator = _ALTERNATIVE.match(text, end)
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


def _currency_field(obj: ObjectDefinition, fields: set[str]) -> str:
    """Resolve an implicit amount against the whole object before checking filter scope."""
    monetary = [
        field
        for field, prop in obj.properties.items()
        if prop.type in {"number", "integer"}
        and not prop.multiple
        and (
            prop.label.endswith(("金额", "价格", "单价", "费用", "成本"))
            if prop.label is not None
            else field.rsplit("_", 1)[-1] in {"amount", "price", "cost", "fee"}
        )
    ]

    if len(monetary) != 1 or monetary[0] not in fields:
        raise ValueError("Supply the field for the monetary exclusion")
    return monetary[0]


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
    subjects = {"单子", *obj.aliases}
    if obj.label is not None:
        subjects.add(obj.label)
    subject_names = "|".join(map(re.escape, sorted(subjects, key=len, reverse=True)))
    currency_subject = rf"\s*(?:元|块)钱?\s*的\s*(?:{subject_names})"
    currency_removal = re.compile(currency_subject + r"\s*去掉(?=\s*(?:[，。！？,?!；;\n]|$))")
    currency_exclusion = re.compile(
        rf"(?P<prefix>(?:^|[，。！？,?!；;\n])\s*(?:(?:那|再)?(?:把|{_EXCLUSION_VERBS})\s*)?)"
        r"(?P<clause>"
        + _OPERATOR
        + _NUMBER
        + currency_subject
        + r"(?P<removal>\s*去掉)?)(?=\s*(?:[，。！？,?!；;\n]|$))"
    )

    def name_field(match: re.Match[str]) -> str:
        if not (_EXCLUDE.search(match["prefix"]) or match["removal"]):
            return match[0]
        return match["prefix"] + _currency_field(obj, fields) + " " + match["clause"]

    field_names = set(names)
    resolved: dict[str, list[MetricCondition]] = {}
    cleared = set()
    remaining = []
    for turn in turns:
        text = currency_exclusion.sub(name_field, QuestionValues(turn).quantities)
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
            exclude = _EXCLUDE.search(before)
            if prop.type in {"number", "integer"}:
                clauses, end = _numeric_clauses(field, prop, remainder, bool(exclude))
                if not clauses:
                    continue
                if removal := currency_removal.match(remainder, end):
                    if len(clauses) != 1:
                        raise ValueError("Excluding a range requires a disjunction")
                    if not exclude:
                        clauses[0].operator = _INVERT[clauses[0].operator]
                    end = removal.end()
                found[field].extend(clauses)
            elif prop.type == "string":
                parsed = _string_clause(field, prop, remainder, bool(exclude), field_names)
                if not parsed:
                    continue
                condition, end = parsed
                found[field].append(condition)
            else:
                continue
            unparsed.append(before[: exclude.start()] if exclude else before)
            cursor = match.end() + end
        remaining.append(" ".join([*unparsed, text[cursor:]]))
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


def exact_filtered_metric(definition: OntologyDefinition, turns: list[str]) -> tuple[str, UserConditions] | None:
    """Skip model planning only when a single named measure and all clauses are accounted for."""
    words = set(re.findall(r"[A-Za-z0-9_-]+", turns[0]))
    matches = [
        (key, metric, key if key in words else metric.label)
        for key, metric in definition.metrics.items()
        if key in words or metric.label and metric.label in turns[0]
    ]
    if len(matches) != 1:
        return None
    [(key, metric, label)] = matches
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
        residual = _DIRECT_WORDS.sub("", rest.replace(label, "", 1))
        if (
            residual
            and residual not in (obj.label, *obj.aliases)
            and (not metric.label or metric.label not in {residual + "总额", residual + "数量", residual + "总数"})
        ):
            return None
    return key, conditions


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
    conditions = explicit_conditions(obj, fields, [text])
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
