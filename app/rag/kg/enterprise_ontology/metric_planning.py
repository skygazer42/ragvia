"""Resolve fully declared measurement lists and delimit the model's metric-only task."""

import re
from dataclasses import dataclass
from datetime import datetime
from itertools import pairwise

from app.rag.kg.enterprise_ontology.calendar_semantics import (
    CALENDAR_PERIOD,
    PERIOD_COMPARISON,
    calendar_intervals,
    strip_calendar_window,
)
from app.rag.kg.enterprise_ontology.definition import OntologyDefinition
from app.rag.kg.enterprise_ontology.metric_language import exact_metric_query, explicit_conditions
from app.rag.kg.enterprise_ontology.metrics import MetricQuery

_JOIN = re.compile(r"\s*(?:、|及|与|和|以及|并列出|and)\s*", re.IGNORECASE)
_SPLIT = re.compile(r"按(?:照)?\s*([^，。？！,?!；;\n]{1,64}?)\s*(?:汇总|拆分|分别统计|分类统计)")
_EACH = re.compile(r"(?:各个?|每个|每种)\s*([^，。？！,?!；;\n]{1,64}?)\s*的")
_LIST_WORDS = re.compile(r"^(?:请)?(?:同时|分别)(?:列出|统计|查询|查看)?")
_OUTPUT_KEYS = {"metric_id", "metric_ids", "metric_candidates", "metric_query", "metric_period", "as_of"}
_OBJECT_KEYS = {"object_type", "business_key", "object_name", "object_filters", "include_object"}
_UNARY = {"总和": "sum", "合计": "sum", "平均值": "avg", "均值": "avg", "最大值": "max", "最小值": "min"}
_EXPRESSION = re.compile(r"(?:的)?(" + "|".join(_UNARY) + r")")
_STATISTICS = re.compile(
    r"多少|几[^\s，。！？]|合计|累计|汇总|平均|最大|最小|最长|最短|一共|总计|加起来|分组|分别|统计"
)
_OTHER_SCOPE = re.compile(
    r"明细|详情|属性|编号|名称|标识|记录号|单号|历史|截至|截止|原文|来源|依据|文档|"
    r"排除|不含|不包括|剔除|去掉|以外|之外|或者|还是|不等|取消|不限|清除|重置|不限制|[<>≠=]|[A-Za-z]+[-_]\w+"
)


@dataclass(frozen=True)
class DeclaredMeasures:
    keys: list[str]
    query: MetricQuery


def _breakdown(text: str) -> str:
    """Express an alternate breakdown spelling in the existing dimension grammar."""
    normalized = _SPLIT.sub(r"按\1分组", text, count=1)
    normalized = _EACH.sub(r"按\1分组", normalized, count=1)
    if normalized != text:
        normalized = normalized.removeprefix("请把").removeprefix("把").replace("分别", "")
    return normalized


def _column_aggregate(definition: OntologyDefinition, question: str) -> str | None:
    """An arithmetic expression can name a measure only if its published scope agrees."""
    matches = []
    for match in _EXPRESSION.finditer(question):
        left = question[: match.start()].rstrip()
        for key, metric in definition.metrics.items():
            if (
                metric.aggregate != _UNARY[match[1]]
                or metric.formula
                or metric.required_filters
                or metric.before_observation
            ):
                continue
            field = definition.object_types[metric.object_type].properties[metric.property]
            for name in {metric.property, field.label, *field.aliases}:
                if name and left.endswith(name):
                    matches.append((key, len(left) - len(name), match.end()))
    if len(matches) != 1:
        return None
    key, start, end = matches[0]
    return f"{question[:start]} {key} {question[end:]}"


def declared_measures(
    definition: OntologyDefinition, turns: list[str], observed_at: datetime
) -> DeclaredMeasures | None:
    """Accept only adjacent measures whose complete, independently parsed scopes coincide."""
    question = _breakdown(turns[0])
    if len(turns) == 1:
        question = _LIST_WORDS.sub("", question)
        zones = {metric.timezone for metric in definition.metrics.values() if metric.time_property}
        if len(zones) == 1:
            # The caller applies the period to the original request, in the metric's clock.
            reduced = strip_calendar_window(question, observed_at, next(iter(zones)))
            if reduced is not None:
                question = reduced
    normalized = [question, *turns[1:]]
    single = exact_metric_query(definition, normalized)
    if single is not None:
        key, query = single
        return DeclaredMeasures([key], query)
    if len(turns) == 1 and metric_only_catalogue(definition):
        expression = _column_aggregate(definition, question)
        if expression:
            result = exact_metric_query(definition, [expression])
            if result:
                return DeclaredMeasures([result[0]], result[1])
    if len(turns) > 1 or not _JOIN.search(question):
        return None
    mentions = []
    for key, metric in definition.metrics.items():
        for label in {key, metric.label, *metric.aliases}:
            if not label or label not in question:
                continue
            start = question.index(label)
            mentions.append((start, start + len(label), key))
    if not 2 <= len(mentions) <= 10:
        return None
    mentions.sort()
    if any(not _JOIN.fullmatch(question[a[1] : b[0]]) for a, b in pairwise(mentions)):
        return None
    prefix, suffix = question[: mentions[0][0]], question[mentions[-1][1] :]
    keys = []
    common = None
    for start, end, key in mentions:
        exact = exact_metric_query(definition, [prefix + question[start:end] + suffix])
        if exact is None or exact[0] != key or (common is not None and common != exact[1]):
            return None
        if keys and definition.metrics[key].object_type != definition.metrics[keys[0]].object_type:
            return None
        keys.append(key)
        common = exact[1]
    assert common is not None
    return DeclaredMeasures(keys, common)


def metric_only_catalogue(definition: OntologyDefinition) -> bool:
    return bool(definition.metrics) and not (
        definition.named_queries
        or definition.relations
        or definition.actions
        or definition.functions
        or definition.rules
        or definition.concepts
        or definition.document_templates
        or definition.document_metadata
    )


@dataclass(frozen=True)
class MetricChoices:
    """A closed selection task. Query values come only from declared user literals."""

    labels: dict[str, list]
    dimensions: dict[str, list]
    filters: dict[str, str]

    def schema(self) -> dict:
        ids = {"type": "string", "enum": list(self.labels)}
        scope = {
            "filters": {
                "type": "object",
                "properties": {name: {"enum": [value]} for name, value in self.filters.items()},
                "additionalProperties": False,
            }
        }
        if self.dimensions:
            scope["group_by"] = {"type": "array", "items": {"enum": list(self.dimensions)}}
        return {
            "type": "object",
            "additionalProperties": False,
            "properties": {
                "metric_id": ids,
                "metric_ids": {"type": "array", "items": ids},
                "metric_candidates": {"type": "array", "items": ids},
                "metric_query": {"type": "object", "properties": scope, "additionalProperties": False},
            },
        }

    def validate(self, query: MetricQuery | None) -> None:
        if query is None:
            return
        if query.model_fields_set - {"filters", "group_by"} or set(query.group_by) - self.dimensions.keys():
            raise ValueError("Unsupported metric selection")
        if any(self.filters.get(name) != value for name, value in query.filters.items()):
            raise ValueError("Unrequested category")


def metric_choices(definition: OntologyDefinition, turns: list[str], observed_at: datetime) -> MetricChoices | None:
    """Narrow only aggregate questions over a single known categorical vocabulary."""
    question = "\n".join(turns)
    if len(definition.object_types) != 1 or not _STATISTICS.search(question):
        return None
    if any(_OTHER_SCOPE.search(turn.removeprefix("还是") if i else turn) for i, turn in enumerate(turns)):
        return None
    obj = next(iter(definition.object_types.values()))
    if obj.display_property and obj.display_property not in obj.key:
        return None
    if any(prop.type == "string" and not prop.enum for key, prop in obj.properties.items() if key not in obj.key):
        return None
    if re.search(r"\d|[零一二三四五六七八九十百千万亿]+(?:月|日|年|个|天)", question):
        # Numeric bounds and calendar intervals stay with the deterministic executor.
        # An unresolved literal could instead be an object identifier or a date property.
        zones = {m.timezone for m in definition.metrics.values() if m.time_property}
        cleaned = []
        for turn in turns:
            reduced = turn
            if len(zones) == 1:
                zone = next(iter(zones))
                if PERIOD_COMPARISON.search(turn):
                    if len(calendar_intervals(turn, observed_at, zone)) != 2:
                        return None
                    reduced = CALENDAR_PERIOD.sub(" ", turn)
                else:
                    stripped = strip_calendar_window(turn, observed_at, zone)
                    if stripped is not None:
                        reduced = stripped
            cleaned.append(reduced)
        where = explicit_conditions(obj, set(obj.properties), cleaned, measures=definition.metrics.values())
        if any(re.search(r"\d", rest) for rest in where.remaining) or set(obj.key).intersection(where.filters):
            return None
    labels = {}
    dimensions = {}
    filters = {}
    for key, prop in obj.properties.items():
        values = [
            value
            for value in prop.enum
            if value in question
            and re.search(r"(?<![a-zA-Z0-9_-])" + re.escape(value) + r"(?![a-zA-Z0-9_-])", question)
        ]
        if len(values) > 1 or any(value in filters.values() for value in values):
            return None
        if values:
            filters[key] = values[0]
    for key, metric in definition.metrics.items():
        labels[key] = [metric.label or key, metric.aliases, metric.unit, metric.aggregate]
        for field in metric.dimensions:
            prop = obj.properties[field]
            dimensions[field] = [prop.label or field, prop.aliases]
    return MetricChoices(labels, dimensions, filters)


SELECTION_INSTRUCTIONS = (
    "只选指标和分组，返回 JSON，不计算。日期和数值条件由平台处理，不要重复输出。单项用 metric_id，多项用 metric_ids 并完整覆盖提问。"
    "只有用户要求分组时才填 metric_query.group_by。分类筛选由系统按原文核验，"
    "只用给出的 filters 值。无法选择返回空对象，歧义用 metric_candidates。"
    "指标为名称、别名、单位、聚合方式，维度为名称、别名。"
)


def restrict_to_metrics(schema: dict, *, allow_object: bool = False) -> dict:
    """Project the same validated plan contract. Keep only transitively used JSON types."""
    keys = _OUTPUT_KEYS | _OBJECT_KEYS if allow_object else _OUTPUT_KEYS
    fields = {key: value for key, value in schema["properties"].items() if key in keys}
    definitions = {}

    def compact(value):
        if isinstance(value, list):
            return [compact(x) for x in value]
        if not isinstance(value, dict):
            return value
        if "$ref" in value:
            key = value["$ref"].rsplit("/", 1)[-1]
            if key not in definitions:
                definitions[key] = compact(schema["$defs"][key])
        return {k: compact(v) for k, v in value.items() if k not in {"title", "examples", "default", "description"}}

    return {"type": "object", "properties": compact(fields), "additionalProperties": False, "$defs": definitions}


METRIC_INSTRUCTIONS = (
    "只提交一次可执行的指标选择，返回 JSON，省略未用字段。不要计算答案。"
    "按用户最后一问和必要的上文，在发布目录选指标标识。单项用 metric_id，多项用 metric_ids。"
    "不能消歧时列 metric_candidates，完全无匹配时返回空对象。"
    "只在 metric_query 中填实际需要的条件。filters 为字段标识到原始等值的映射，"
    "conditions 只表达用户明确要求的比较，field 必须属于所选指标的 allowed_filters，"
    "operator 选 eq/ne/gt/ge/lt/le/in/not_in，values 用原始值数组。不得自行补条件。"
    "固有口径由平台应用。group_by 只选用户要求的维度标识，不把分组当作筛选。"
    "追问继承未改变的条件，新的问题单独处理。按指标时区解释日期，起点包含、终点不含，"
    "用带时区的 ISO 日期时间。比较期放入 comparison，观察时点 as_of 只用于明确的历史状态。"
)

OBJECT_INSTRUCTIONS = (
    "只在指定单个对象时填 object_type 和原文标识 business_key，只有名称时填 object_name 及明确的 object_filters。"
    "只有要求该对象的属性时才设 include_object。分组维度或筛选值不代表单个对象。"
)
