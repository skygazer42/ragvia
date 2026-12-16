"""Resolve a question against one published ontology and its authorized evidence."""

import asyncio
import json
import re
from collections import defaultdict
from collections.abc import AsyncIterator, Awaitable, Callable, Iterable, Iterator
from contextlib import aclosing, asynccontextmanager
from dataclasses import dataclass
from datetime import UTC, date, datetime
from typing import Annotated, Literal, Self
from uuid import UUID
from zoneinfo import ZoneInfo

from fastapi import HTTPException
from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator
from sqlalchemy.orm import Session

from app.infrastructure.exceptions import MimirQError
from app.models.documents.records import DocumentChunk
from app.rag.ingestion.parsing.utils.markdown_table import build_markdown_table
from app.rag.kg.enterprise_ontology.activation import readable_dataset_versions
from app.rag.kg.enterprise_ontology.behaviors import FunctionResult, RuleRequest, RuleResult, read_rule, run_function
from app.rag.kg.enterprise_ontology.calendar_semantics import (
    CALENDAR_PERIOD,
    PERIOD_COMPARISON,
    calendar_intervals,
    calendar_window,
)
from app.rag.kg.enterprise_ontology.data_history import SnapshotInfo, resolve_data_snapshot, snapshot_observation_time
from app.rag.kg.enterprise_ontology.definition import (
    Fact,
    MetricDefinition,
    OntologyDefinition,
    PropertyDefinition,
    Scalar,
)
from app.rag.kg.enterprise_ontology.documents import DocumentEvidence, iter_readable_evidence, span_matches
from app.rag.kg.enterprise_ontology.edo_source import EdoSourceError
from app.rag.kg.enterprise_ontology.metadata import DocumentValidity, PolicyObservation, read_document_metadata
from app.rag.kg.enterprise_ontology.metric_language import (
    MetricSelection,
    explicit_conditions,
    group_fields,
    question_turns,
    requested_aggregate,
    requested_group,
    sum_selection,
)
from app.rag.kg.enterprise_ontology.metric_planning import (
    METRIC_INSTRUCTIONS,
    OBJECT_INSTRUCTIONS,
    SELECTION_INSTRUCTIONS,
    MetricChoices,
    declared_measures,
    metric_choices,
    metric_only_catalogue,
    restrict_to_metrics,
)
from app.rag.kg.enterprise_ontology.metrics import (
    MetricQuery,
    MetricResult,
    MetricWindow,
    RelatedMetricQuery,
    evaluate_snapshot_metric,
)
from app.rag.kg.enterprise_ontology.objects import (
    BusinessObject,
    HistoricalStateUnavailableError,
    RelatedObjects,
    find_objects_by_name,
    primary_binding,
    read_business_object,
    read_related_objects,
    read_relation_anchor,
)
from app.rag.kg.enterprise_ontology.planning_catalogue import select_planning_catalogue
from app.rag.kg.enterprise_ontology.preview import ChunkPreview, PreviewEntity, PreviewRelation
from app.rag.kg.enterprise_ontology.queries import NamedQueryResult, run_named_query
from app.rag.kg.enterprise_ontology.question_values import QuestionValues
from app.rag.kg.extraction.evidence import EvidenceSpan
from app.rag.llm.base import BaseLLMClient
from app.rag.llm.client import OpenAIChatClient
from app.rag.llm.models import LLMMessage, LLMRole
from app.services.tables.store import TableIdentityError

_CHINESE_DATE = r"([0-9]{4})\s{0,3}年\s{0,3}([0-9]{1,2})\s{0,3}月\s{0,3}([0-9]{1,2})\s{0,3}日"
_ISO_DATE = r"[0-9]{4}-[0-9]{2}-[0-9]{2}"
_DAY_RANGE = re.compile(
    rf"(?<![0-9A-Za-z_-])({_ISO_DATE})\s*(?:至|到|~|～|through|to)\s*"
    rf"({_ISO_DATE}|(?:[0-9]{{1,2}}\s*月\s*)?[0-9]{{1,2}}\s*日)(?![0-9A-Za-z_:/-]|\s+\d{{1,2}}:)",
    re.IGNORECASE,
)
_ALL_TIME_REQUEST = re.compile(
    r"不限时间|不限制时间|不限定时间|全部时间|所有时间|全时段|\ball[- ]time\b", re.IGNORECASE
)
_PERIOD_COMPARISON = PERIOD_COMPARISON
_RELATIVE_PERIOD_COMPARISON = re.compile(r"环比|同比|较上|\b(?:month|year)[ -]over[ -](?:month|year)\b", re.IGNORECASE)
_ISO_TIME = r"[T ][0-9]{2}:[0-9]{2}(?::[0-9]{2}(?:\.[0-9]{1,6})?)?(?:Z|[+-][0-9]{2}:[0-9]{2})?"
_AS_OF_PREFIX = r"(?:\bas\s+(?:of|at)\b|截至|截止(?:到|至)?)\s*[:：]?\s*"
_AS_OF_BOUNDARY = r"(?![0-9A-Za-z_+:/-])"
_AS_OF = re.compile(
    rf"{_AS_OF_PREFIX}(?P<date>{_ISO_DATE}(?:{_ISO_TIME})?|{_CHINESE_DATE}){_AS_OF_BOUNDARY}",
    re.IGNORECASE,
)
_CURRENT_AS_OF = {"now", "right now", "today", "现在", "目前", "当前", "今天", "今日", "此刻", "当下"}
_AS_OF_NOW = re.compile(
    rf"(?:{_AS_OF_PREFIX}(?:{'|'.join(sorted(_CURRENT_AS_OF))}){_AS_OF_BOUNDARY}|(?:现在|当前|目前)逾期)",
    re.IGNORECASE,
)
_COUNT_REQUEST = re.compile(
    r"\b(?:how\s+many|count|number\s+of)\b|多少|几(?:个|件|条|张|单|项|台|行|人|次|份|笔)|数量|总数|计数",
    re.IGNORECASE,
)
_POLICY_VERSION_REQUEST = re.compile(r"(?:依据|根据|适用)哪一?版")
_CONFIRMED_POLICY_REQUEST = re.compile(r"已生效|当前有效|仍有效")
_POLICY_OBSERVATION_DAY = re.compile(
    rf"(?P<date>{_ISO_DATE}|{_CHINESE_DATE})\s*(?:当天|当日|那天)(?!\s*(?:到期|发生|新增))"
)
_GROUP_REQUEST = re.compile(r"分组|拆[开分]|分别|分维度|分布|\b(?:group(?:ed)? by|breakdown|per)\b", re.IGNORECASE)
_CURRENT_MONTH_REQUEST = re.compile(r"本月|当月|这个月|\b(?:this|current)\s+month\b|\bcurrent_month\b", re.IGNORECASE)
_CALENDAR_PERIOD = CALENDAR_PERIOD
_METRIC_WINDOW_REQUEST = re.compile(
    _CALENDAR_PERIOD.pattern + r"|"
    rf"{_ISO_DATE}{_ISO_TIME}|"
    r"(?:在|日期为?|\b(?:in|on|from|during)\s+)\s*[0-9]{1,2}[/-][0-9]{1,2}(?![A-Za-z0-9_./-])|"
    r"[0-9]{4}\s*年|[0-9]{1,2}\s*月|"
    r"(?<![A-Za-z0-9_-])[0-9]{4}[-/.][0-9]{1,2}(?:[-/.][0-9]{1,2})?(?![A-Za-z0-9_-])|"
    r"[0-9]{1,2}/[0-9]{1,2}/[0-9]{4}|"
    r"本月|当月|这个月|上个?月|下个?月|本周|上周|下周|本年|今年|去年|明年|季度|同比|环比|"
    r"今天|今日|昨天|昨日|明天|最近|(?:近|前|过去|未来)\s*[0-9一二三四五六七八九十]+\s*[天日周月年]|"
    r"\b(?:january|february|march|april|may|june|july|august|september|october|november|december)"
    r"(?=\s+[0-9]|\s*[,.?!]|\s*$)|"
    r"\b(?:today|yesterday|tomorrow|recent|current_month|(?:month|year)[ -]over[ -](?:month|year)|"
    r"(?:this|last|next|past|previous|within)\s+(?:[0-9]+\s+)?(?:days?|weeks?|months?|quarters?|years?|periods?)|"
    r"(?:in|during|since|from)\s+[0-9]{4})\b",
    re.IGNORECASE,
)
_TIMESTAMP_RANGE = re.compile(
    rf"(?<![0-9A-Za-z_-])({_ISO_DATE}{_ISO_TIME})\s*(?:至|到|~|～|through|to)\s*"
    rf"({_ISO_DATE}{_ISO_TIME})(?![0-9A-Za-z_+:/-])",
    re.IGNORECASE,
)
_HISTORICAL_STATE_REQUEST = re.compile(
    r"历史|当时|过去|曾经|截至|截止|\bas\s+(?:of|at)\b|\bhistorical\b", re.IGNORECASE
)
_ACTION_PREVIEW_DECLINED = re.compile(
    r"(?:不要|不必|无需|禁止|先别)(?:为[^，。！？；\n]{1,80})?\s*(?:预演|准备)"
    r"|只(?:是)?(?:我)?(?:想)?(?:了解|说明|查询|核对|查看)"
    r"|\b(?:do not|don't)\s+(?:preview|prepare)\b",
    re.IGNORECASE,
)
_ACTION_REQUEST = re.compile(r"写入|新增|创建|修改|更新|删除|移除|关闭|提交|批准|审批|执行|派发|标记为")
_CONCEPT_POLICY_REQUEST = re.compile(
    r"依据|政策|制度|规定|标准|流程|条件|资格|例外|限期|截止|条款|如何|怎么|怎样|能否|能不能|可不可以|是否允许|是否需要"
)
_CONCEPT_STRUCTURED_REQUEST = re.compile(r"计算|统计|汇总|占比|比例|比率|总额|对比|比较|选择|挑选|选哪|选谁")
_BUSINESS_IDENTIFIER = re.compile(r"\b[A-Z]{2,}[-_][A-Za-z0-9-]+\b|#\s*[0-9]")
_HISTORICAL_STATE_UNAVAILABLE = "缺少对应观察时点的历史状态"
_PLANNER_TIMEOUT_SECONDS = 8
MULTIPLE_OBSERVATION_TIMES_DETAIL = "一次查询仅支持一个历史观察时点"
ONTOLOGY_PLANNER_TIMEOUT_DETAIL = "本体查询规划超时，请稍后重试。"
QueryParameters = dict[str, Scalar | None]
QueryParameterBatch = Annotated[list[QueryParameters], Field(min_length=1, max_length=6)]


class InvalidOntologyPlanError(MimirQError):
    def __init__(self) -> None:
        super().__init__("本体查询规划未返回有效结构", error_code="ONTOLOGY_PLANNER_INVALID", status_code=502)


class OntologyPlannerTimeoutError(MimirQError):
    def __init__(self) -> None:
        super().__init__(ONTOLOGY_PLANNER_TIMEOUT_DETAIL, error_code="ONTOLOGY_PLANNER_TIMEOUT", status_code=504)


class MultipleObservationTimes(HTTPException):
    def __init__(self) -> None:
        super().__init__(status_code=422, detail=MULTIPLE_OBSERVATION_TIMES_DETAIL)


class _UnsupportedMetricSpecificityError(ValueError):
    pass


class OntologyQuestion(BaseModel):
    model_config = ConfigDict(extra="forbid")

    question: str = Field(min_length=1, max_length=4000)
    history: list[LLMMessage] = Field(default_factory=list, max_length=20)
    dataset_ids: list[UUID] = Field(default_factory=list, max_length=20)
    document_ids: list[UUID] | None = Field(default=None, max_length=500)
    observed_at: AwareDatetime = Field(default_factory=lambda: datetime.now(UTC))
    snapshot_id: UUID | None = Field(default=None, exclude_if=lambda value: value is None)

    def user_turns(self) -> list[str]:
        return question_turns([msg.content for msg in self.history if msg.role == LLMRole.USER], self.question)


class QuestionPlan(BaseModel):
    model_config = ConfigDict(extra="forbid")

    object_type: str | None = None
    business_key: str | None = None
    object_name: str | None = None
    object_filters: dict[str, Scalar] = Field(default_factory=dict, max_length=16, exclude_if=lambda value: not value)
    metric_id: str | None = None
    metric_ids: list[str] = Field(default_factory=list, max_length=10)
    query_ids: list[str] = Field(default_factory=list, max_length=6)
    concept_ids: list[str] = Field(default_factory=list, max_length=8, exclude_if=lambda value: not value)
    query_parameters: dict[str, QueryParameters | QueryParameterBatch] = Field(default_factory=dict, max_length=6)
    metric_candidates: list[str] = Field(default_factory=list, max_length=10)
    metric_query: MetricQuery | None = None
    metric_period: Literal["current_month"] | None = None
    as_of: str | None = Field(
        default=None,
        max_length=80,
        exclude_if=lambda value: value is None,
        description="An explicit as-of date or timestamp copied from the question.",
    )
    function_id: str | None = None
    rule_id: str | None = None
    action_id: str | None = None
    action_parameters: dict[str, Scalar] = Field(default_factory=dict, max_length=32)
    include_object: bool = False
    relation_id: str | None = None
    relation_path: list[str] | None = Field(
        default=None,
        min_length=2,
        max_length=4,
        exclude_if=lambda value: value is None,
        description="Two to four declared relation IDs in forward traversal order.",
    )
    include_documents: bool = False

    def parameter_sets(self, query_id: str) -> list[QueryParameters]:
        parameters = self.query_parameters.get(query_id, {})
        return parameters if isinstance(parameters, list) else [parameters]

    @model_validator(mode="after")
    def bound_query_invocations(self) -> Self:
        if sum(len(self.parameter_sets(query_id)) for query_id in self.query_ids) > 6:
            raise ValueError("A plan supports at most six named query invocations")
        return self

    @model_validator(mode="before")
    @classmethod
    def bind_single_query_parameters(cls, value: object) -> object:
        if not isinstance(value, dict):
            return value
        query_ids, parameters = value.get("query_ids", []), value.get("query_parameters")
        if (
            isinstance(query_ids, list)
            and len(query_ids) == 1
            and isinstance(query_ids[0], str)
            and isinstance(parameters, dict)
            and parameters
            and all(not isinstance(item, (dict, list)) for item in parameters.values())
        ):
            return {**value, "query_parameters": {query_ids[0]: parameters}}
        return value

    @model_validator(mode="before")
    @classmethod
    def normalize_nested_metric_period(cls, value: object) -> object:
        if not isinstance(value, dict):
            return value
        query = value.get("metric_query")
        if not isinstance(query, dict) or query.get("metric_period") != "current_month":
            return value
        data = value.copy()
        query = query.copy()
        period = query.pop("metric_period")
        if data.get("metric_period") is None:
            data["metric_period"] = period
        data["metric_query"] = query
        return data

    @field_validator("include_object", "include_documents", mode="before")
    @classmethod
    def normalize_optional_flags(cls, value: object) -> object:
        return False if value is None else value

    @field_validator("action_parameters", "object_filters", "metric_candidates", mode="before")
    @classmethod
    def normalize_optional_parameters(cls, value: object, info) -> object:
        if value is None:
            return [] if info.field_name == "metric_candidates" else {}
        if info.field_name in {"action_parameters", "object_filters"} and isinstance(value, dict):
            return {name: item for name, item in value.items() if item is not None}
        return value

    @field_validator("metric_query", mode="before")
    @classmethod
    def normalize_metric_hint(cls, value: object) -> object:
        if not isinstance(value, dict):
            return value
        query = value.copy()
        for field in ("filters", "group_by", "historical_state"):
            if query.get(field) is None:
                query.pop(field, None)
        filters, dimensions = query.get("filters"), query.get("group_by")
        if isinstance(filters, dict) and isinstance(dimensions, list) and dimensions:
            query["filters"] = {key: item for key, item in filters.items() if item is not None}
        query.pop("observed_at", None)
        return query


class OntologyCitation(BaseModel):
    document_id: UUID
    filename: str
    pipeline_hash: str
    chunk_id: UUID
    page: int | None
    evidence: EvidenceSpan
    applicability: Literal["applicable", "pending"] = "applicable"
    metadata: dict[str, list[Fact]] = Field(default_factory=dict)


class OntologyAnswer(BaseModel):
    ontology_version_id: UUID
    snapshot: SnapshotInfo | None = Field(default=None, exclude_if=lambda value: value is None)
    plan: QuestionPlan
    metric: MetricResult | None = None
    metrics: list[MetricResult] = Field(default_factory=list)
    queries: list[NamedQueryResult] = Field(default_factory=list)
    object: BusinessObject | None = None
    related: RelatedObjects | None = None
    object_choices: list[BusinessObject] = Field(default_factory=list)
    metric_choices: list[str] = Field(default_factory=list)
    rule: RuleResult | None = None
    function: FunctionResult | None = None
    citations: list[OntologyCitation] = Field(default_factory=list)
    conflicts: list[str] = Field(default_factory=list)
    unavailable: list[str] = Field(default_factory=list)
    answer: str

    def note_history_gap(self) -> None:
        if _HISTORICAL_STATE_UNAVAILABLE not in self.unavailable:
            self.unavailable.append(_HISTORICAL_STATE_UNAVAILABLE)


def _key_pattern(value: str) -> re.Pattern[str]:
    return re.compile(r"(?<![A-Za-z0-9_-])" + re.escape(value) + r"(?![A-Za-z0-9_-])", re.IGNORECASE)


def _search_text(text: str) -> str:
    # Keep the extra i/s/k spellings matched by Python's Unicode IGNORECASE.
    return text.replace("İ", "i").replace("ı", "i").casefold()


def _mentions_key(name: str, question: str, folded: str) -> bool:
    return _search_text(name) in folded and _key_pattern(name).search(question) is not None


def asks_for_ontology_metric(definition: OntologyDefinition, question: str) -> bool:
    folded = _search_text(question)
    return _COUNT_REQUEST.search(question) is not None or any(
        _mentions_key(name, question, folded)
        for catalog in (definition.metrics, definition.functions)
        for key, item in catalog.items()
        for name in ((key, item.label, *item.aliases) if isinstance(item, MetricDefinition) else (key, item.label))
        if name
    )


def _explicit_subject(definition: OntologyDefinition, question: str) -> tuple[str, str] | None:
    matches = set()
    folded = _search_text(question)
    for type_id, obj in definition.object_types.items():
        if obj.key_prefix is not None and obj.key_prefix in question:
            pattern = re.escape(obj.key_prefix) + r"[A-Za-z0-9_-]+"
            matches.update((type_id, match[0]) for match in re.finditer(pattern, question))
        for label in (obj.label or type_id, *obj.aliases):
            if _search_text(label) not in folded:
                continue
            pattern = re.escape(label) + r"\s+([A-Za-z0-9_-]*[0-9][A-Za-z0-9_-]*)(?![A-Za-z0-9_-])"
            matches.update((type_id, match[1]) for match in re.finditer(pattern, question, re.IGNORECASE))
    return next(iter(matches)) if len(matches) == 1 else None


def _exact_metric_lookup(definition: OntologyDefinition, request: OntologyQuestion) -> QuestionPlan | None:
    if request.history or _METRIC_WINDOW_REQUEST.search(request.question) or _GROUP_REQUEST.search(request.question):
        return None
    subject = _explicit_subject(definition, request.question)
    if subject is None:
        return None
    object_type, business_key = subject
    obj = definition.object_types[object_type]
    folded = _search_text(request.question)
    if len(obj.key) != 1 or any(
        name and _mentions_key(name, request.question, folded)
        for catalogue in (
            definition.named_queries,
            definition.functions,
            definition.rules,
            definition.relations,
            definition.actions,
            definition.concepts,
        )
        for item_id, item in catalogue.items()
        for name in (item_id, item.label)
    ):
        return None
    labels = "|".join(re.escape(name) for name in (object_type, obj.label, *obj.aliases) if name)
    matches = []
    for metric_id, metric in definition.metrics.items():
        vocabulary = [name for name in (metric_id, metric.label, *metric.aliases) if name]
        if not any(_search_text(name) in folded for name in vocabulary):
            continue
        names = "|".join(map(re.escape, vocabulary))
        unit = re.escape(metric.unit) if metric.unit else ""
        pattern = (
            rf"\s*(?:请(?:问)?\s*)?(?:(?:查询|查看|查)\s*)?(?:(?:{labels})\s*)?"
            rf"{re.escape(business_key)}\s*的?\s*(?:{names})\s*"
            rf"(?:(?:是|为|有)?\s*多少\s*(?:{unit})?)?\s*[？?。.!！]?\s*"
        )
        if re.fullmatch(pattern, request.question, re.IGNORECASE):
            matches.append(metric_id)
    if len(matches) != 1:
        return None
    return QuestionPlan(object_type=object_type, business_key=business_key, metric_id=matches[0])


def _metric_window_contexts(request: OntologyQuestion) -> Iterator[str]:
    for turn in reversed(request.user_turns()):
        if _ALL_TIME_REQUEST.search(turn):
            yield ""
            return
        if _CONFIRMED_POLICY_REQUEST.search(turn):
            turn = _POLICY_OBSERVATION_DAY.sub("", turn)
        yield _AS_OF_NOW.sub("", _AS_OF.sub("", turn))


def _metric_window_context(request: OntologyQuestion) -> str:
    for context in _metric_window_contexts(request):
        if _METRIC_WINDOW_REQUEST.search(context) or _HISTORICAL_STATE_REQUEST.search(context):
            return context
    return ""


def _calendar_interval(period: str, instant: datetime, zone: ZoneInfo) -> tuple[datetime, datetime]:
    window = calendar_window(period, instant, zone.key)
    if window is None:
        raise ValueError("Calendar period must resolve to one interval")
    return window


def _metric_time_context(
    definition: OntologyDefinition, metric: MetricDefinition, request: OntologyQuestion, query: MetricQuery | None
) -> str:
    properties = definition.object_types[metric.object_type].properties
    values = []
    if query is not None:
        values = [*query.filters.items(), *((item.field, value) for item in query.conditions for value in item.values)]
    for turn in _metric_window_contexts(request):
        context = QuestionValues(turn).normalized.replace("/", "-")
        for field, value in values:
            if field not in metric.allowed_filters or properties[field].type not in {"date", "datetime"}:
                continue
            prop = properties[field]
            names = "|".join(re.escape(name) for name in (field, prop.label, *prop.aliases) if name)
            literal = re.escape(QuestionValues(str(value)).normalized.replace("/", "-"))
            # Only the declared field's predicate consumes this date; an identical metric day remains a window.
            predicate = (
                rf"(?<![A-Za-z0-9_])(?:{names})(?![A-Za-z0-9_])\s*"
                rf"(?:为|是|不?等于|早于|晚于|小于|大于|[<>=!≤≥]{{1,2}}|on|before|after|equals?)?\s*{literal}"
            )
            context = re.sub(predicate, "", context, count=1, flags=re.IGNORECASE)
        if _METRIC_WINDOW_REQUEST.search(context) or _HISTORICAL_STATE_REQUEST.search(context):
            return context
    return ""


def _grounded_timestamp_window(context: str, query: MetricQuery, zone: ZoneInfo) -> bool:
    ranges = _TIMESTAMP_RANGE.findall(context)
    if len(ranges) != 1 or query.start is None or query.end is None:
        return False
    start, end = (datetime.fromisoformat(value.upper()) for value in ranges[0])
    start = start.replace(tzinfo=zone) if start.tzinfo is None else start
    end = end.replace(tzinfo=zone) if end.tzinfo is None else end
    return query.start == start and query.end == end


def _ground_metric_time(definition: OntologyDefinition, request: OntologyQuestion, plan: QuestionPlan) -> None:
    context = _metric_window_context(request)
    metric_id = plan.metric_id
    if plan.function_id in definition.functions:
        metric_id = definition.functions[plan.function_id].metric
    metric = definition.metrics.get(metric_id) if not plan.metric_ids else None
    if metric is not None:
        context = _metric_time_context(definition, metric, request, plan.metric_query)
    comparison = _PERIOD_COMPARISON.search(context)
    if not comparison and plan.metric_query is not None:
        plan.metric_query.comparison = None
    plan.metric_period = None
    if metric is not None:
        query = plan.metric_query or MetricQuery()
        try:
            instant = _question_observation_time(definition, plan, request.observed_at)
        except ValueError:
            # Execution reports an unresolved historical observation before any evidence read.
            return
        try:
            windows = calendar_intervals(context, instant, metric.timezone)
            if len(windows) == 1 and (not comparison or not _RELATIVE_PERIOD_COMPARISON.search(context)):
                query.start, query.end = windows[0]
                query.comparison = None
                if _CURRENT_MONTH_REQUEST.search(context) and windows[0] == calendar_window(
                    "本月", instant, metric.timezone
                ):
                    plan.metric_period = "current_month"
                    query.start = query.end = None
            elif len(windows) == 2 and comparison:
                current, previous = sorted(windows, key=lambda window: window[0], reverse=True)
                query.start, query.end = current
                query.comparison = MetricWindow(start=previous[0], end=previous[1])
            elif not _grounded_timestamp_window(context, query, ZoneInfo(metric.timezone)):
                query.start = query.end = None
                query.comparison = None
        except (ValueError, OverflowError) as exc:
            raise InvalidOntologyPlanError() from exc
        if plan.metric_query is not None or windows:
            plan.metric_query = query
    elif (
        not comparison
        and _CURRENT_MONTH_REQUEST.search(context)
        and len(list(_CALENDAR_PERIOD.finditer(context))) == 1
        and (plan.metric_id or plan.metric_ids or plan.function_id)
    ):
        plan.metric_period = "current_month"
        if plan.metric_query is not None:
            plan.metric_query.start = plan.metric_query.end = None
    if not _METRIC_WINDOW_REQUEST.search(context) and plan.metric_query is not None:
        plan.metric_query.start = None
        plan.metric_query.end = None
        plan.metric_query.comparison = None
        if plan.as_of is None and not _HISTORICAL_STATE_REQUEST.search(context):
            plan.metric_query.historical_state = False


def _check_metric_specificity(
    definition: OntologyDefinition,
    metric_id: str,
    plan: QuestionPlan,
    request: OntologyQuestion,
    *,
    multiple_measures: bool = False,
) -> None:
    metric = definition.metrics[metric_id]
    query = plan.metric_query
    planned_window = plan.metric_period is not None or (
        query is not None and (query.start is not None or query.end is not None or query.comparison is not None)
    )
    context = _metric_time_context(definition, metric, request, query)
    requested_window = _METRIC_WINDOW_REQUEST.search(context) is not None
    label = metric.label or metric_id
    named = any(
        any(name in turn for name in (label, *metric.aliases)) or _key_pattern(metric_id).search(turn)
        for turn in request.user_turns()
    )
    # One aggregate in another clause must not override this measure's contract.
    aggregate_text = request.question
    if multiple_measures and metric.unit:
        clauses = [
            part
            for part in re.split(r"[，,、；;？?]|以及|并且", request.question)
            if re.search(r"(?<!每)" + re.escape(metric.unit), part)
        ]
        if len(clauses) == 1:
            aggregate_text = clauses[0]
    aggregate = None if multiple_measures and named else requested_aggregate(aggregate_text)
    if (
        aggregate
        and aggregate != metric.aggregate
        and not (aggregate == "count" and metric.aggregate == "count_distinct")
    ):
        raise _UnsupportedMetricSpecificityError(f"{label}的计算方式与问题不一致，请选择符合统计口径的已发布指标。")
    group = requested_group(request.user_turns())
    if group and (query is None or not query.group_by or query.group_by != group_fields(definition, metric, group)):
        raise _UnsupportedMetricSpecificityError(f"{label}无法按「{group}」分组，请确认该指标的分组维度。")
    if metric.time_property is None and (requested_window or planned_window):
        raise _UnsupportedMetricSpecificityError(
            f"{label}未配置时间字段，无法按所请求的时间范围统计。请查询不限定时间的该指标，或先配置时间字段。"
        )
    if requested_window and not planned_window:
        raise _UnsupportedMetricSpecificityError(f"{label}的时间范围尚未明确，无法核验。请明确起止日期后重试。")
    if (
        query is not None
        and query.comparison is not None
        and plan.metric_period is None
        and (query.start is None or query.end is None)
    ):
        raise _UnsupportedMetricSpecificityError(f"{label}的对比统计需要明确本期和对比期的起止日期后重试。")


def _grounded_as_of(question: str, candidate: str | None) -> str | None:
    dates = {match["date"] for match in _AS_OF.finditer(question)}
    if _CONFIRMED_POLICY_REQUEST.search(question):
        dates.update(match["date"] for match in _POLICY_OBSERVATION_DAY.finditer(question))
    if len(dates) > 1:
        raise MultipleObservationTimes()
    if dates:
        return dates.pop()
    if (
        candidate
        and candidate.casefold() not in _CURRENT_AS_OF
        and re.search(rf"{_AS_OF_PREFIX}{re.escape(candidate)}{_AS_OF_BOUNDARY}", question, re.IGNORECASE)
    ):
        return candidate
    return None


def _question_timezone(definition: OntologyDefinition, plan: QuestionPlan) -> ZoneInfo | None:
    metric = definition.metrics.get(plan.metric_id)
    if metric is not None:
        return ZoneInfo(metric.timezone)
    function = definition.functions.get(plan.function_id)
    if function is not None:
        return ZoneInfo(definition.metrics[function.metric].timezone)
    rule = definition.rules.get(plan.rule_id)
    if rule is None:
        return None
    zones = {
        definition.metrics[definition.functions[item.function].metric].timezone
        for item in rule.conditions
        if item.function
    }
    return ZoneInfo(zones.pop()) if len(zones) == 1 else None


def _question_observation_time(
    definition: OntologyDefinition, plan: QuestionPlan, reference_time: datetime
) -> datetime:
    if plan.as_of is None:
        return reference_time
    timezone = _question_timezone(definition, plan) or reference_time.tzinfo
    chinese_date = re.fullmatch(_CHINESE_DATE, plan.as_of)
    if chinese_date:
        return datetime(*map(int, chinese_date.groups()), tzinfo=timezone)
    value = datetime.fromisoformat(plan.as_of.upper())
    return value.replace(tzinfo=timezone) if value.tzinfo is None else value.astimezone(timezone)


def grounded_citation(
    preview: ChunkPreview,
    text: str,
    *,
    object_type: str,
    business_key: str,
    relation_id: str | None = None,
) -> EvidenceSpan | None:
    key = _key_pattern(business_key)
    for entity in preview.entities:
        span = entity.evidence
        if entity.object_type != object_type or not span_matches(text, span):
            continue
        if entity.key_fields:
            extracted = entity.business_key
            if len(entity.key_fields) != 1:
                continue
            if extracted is not None:
                if str(next(iter(extracted.values()))).casefold() != business_key.casefold():
                    continue
                matched = next(
                    (
                        item.evidence
                        for item in entity.attributes[entity.key_fields[0]]
                        if key.search(item.evidence.quote) and span_matches(text, item.evidence)
                    ),
                    None,
                )
                if matched is not None:
                    span = matched
                elif not key.search(span.quote):
                    continue
            elif not (re.fullmatch(r"[A-Za-z0-9_-]*[0-9][A-Za-z0-9_-]*", business_key) and key.search(entity.name)):
                continue
        elif not key.search(entity.name):
            continue
        if not key.search(span.quote):
            continue
        if relation_id is not None:
            match = next(
                (
                    relation.evidence
                    for relation in preview.relations
                    if relation.predicate == relation_id
                    and entity.id in {relation.subject_id, relation.object_id}
                    and span_matches(text, relation.evidence)
                ),
                None,
            )
            if match is not None:
                return match
        else:
            start, end = max(0, span.start_char - 160), min(len(text), span.end_char + 300)
            return EvidenceSpan(quote=text[start:end], start_char=start, end_char=end, source="quote")
    return None


def policy_observation(
    definition: OntologyDefinition,
    request: OntologyQuestion,
    plan: QuestionPlan,
    *,
    observed_at: datetime | None = None,
) -> PolicyObservation:
    if observed_at is None:
        observed_at = _question_observation_time(definition, plan, request.observed_at)
    timezone = _question_timezone(definition, plan)
    return PolicyObservation(
        observed_at=observed_at.astimezone(timezone) if timezone else observed_at,
        confirmed_only=_CONFIRMED_POLICY_REQUEST.search(request.question) is not None,
    )


@dataclass(frozen=True)
class _CitationSource:
    preview: ChunkPreview
    chunk: DocumentChunk
    filename: str
    pipeline_hash: str
    applicability: Literal["applicable", "pending"]
    metadata: dict[str, list[Fact]]

    def cite(self, span: EvidenceSpan) -> OntologyCitation:
        return OntologyCitation(
            document_id=self.preview.document_id,
            filename=self.filename,
            pipeline_hash=self.pipeline_hash,
            chunk_id=self.chunk.id,
            page=self.chunk.page_number,
            evidence=span,
            applicability=self.applicability,
            metadata=self.metadata,
        )


def _citation_sources(
    rows: Iterable[DocumentEvidence],
    definition: OntologyDefinition,
    observation: PolicyObservation,
) -> Iterator[_CitationSource]:
    for row in rows:
        document = row.document
        metadata = read_document_metadata(definition, [preview for preview, _chunk in row.previews])
        applicability = observation.status(DocumentValidity.from_metadata(metadata, document.doc_metadata))
        if applicability is None:
            continue
        confirmed = {
            key: [value.value for value in field.confirmed] for key, field in metadata.items() if field.confirmed
        }
        for preview, chunk in row.previews:
            yield _CitationSource(preview, chunk, document.filename, row.pipeline_hash, applicability, confirmed)


def _entity_identity(entity: PreviewEntity, key_fields: list[str]) -> tuple[Fact, ...] | None:
    key = entity.business_key
    if key is None or not key.keys() >= set(key_fields):
        return None
    return tuple(key[field] for field in key_fields)


def _path_citations(
    sources: Iterable[_CitationSource],
    definition: OntologyDefinition,
    *,
    path: list[str],
    object_type: str,
    business_key: str,
) -> tuple[list[OntologyCitation], str | None]:
    object_types = [object_type]
    for predicate in path:
        relation = definition.relations.get(predicate)
        if relation is None or relation.source_type != object_types[-1]:
            return [], "关系路径的方向或对象类型不符合已发布本体"
        object_types.append(relation.target_type)
    root = definition.object_types[object_type]
    if len(root.key) != 1:
        return [], "关系路径查询需要一个单字段起点主键"
    try:
        root_identity = (root.properties[root.key[0]].parse(business_key),)
    except ValueError:
        return [], "起点主键与已发布本体的属性类型不符"

    key_fields = [definition.object_types[name].key for name in object_types]
    steps_by_relation: dict[str, list[int]] = defaultdict(list)
    for step, predicate in enumerate(path):
        steps_by_relation[predicate].append(step)
    edges: list[dict[tuple[Fact, ...], list[tuple[tuple[Fact, ...], _CitationSource, PreviewRelation]]]] = [
        defaultdict(list) for _ in path
    ]
    for source in sources:
        if not source.preview.relations:
            continue
        entities = {item.id: item for item in source.preview.entities}
        for edge in source.preview.relations:
            subject, target = entities[edge.subject_id], entities[edge.object_id]
            for step in steps_by_relation.get(edge.predicate, ()):
                if (subject.object_type, target.object_type) != (object_types[step], object_types[step + 1]):
                    continue
                subject_key = _entity_identity(subject, key_fields[step])
                # The terminal mention has original evidence and does not participate in another join.
                target_key = () if step + 1 == len(path) else _entity_identity(target, key_fields[step + 1])
                if subject_key is not None and target_key is not None and (step > 0 or subject_key == root_identity):
                    edges[step][subject_key].append((target_key, source, edge))

    remaining_predicates = [frozenset(path[step:]) for step in range(len(path))]
    failed: set[tuple[int, tuple[Fact, ...], frozenset[tuple[UUID, str, str, str]]]] = set()

    def follow(
        step: int, identity: tuple[Fact, ...], used: set[tuple[UUID, str, str, str]]
    ) -> list[OntologyCitation] | None:
        if step == len(path):
            return []
        blocked_edges = frozenset(marker for marker in used if marker[1] in remaining_predicates[step])
        state = (step, identity, blocked_edges)
        if state in failed:
            return None
        for target_key, source, edge in edges[step].get(identity, ()):
            marker = (source.chunk.id, edge.predicate, edge.subject_id, edge.object_id)
            if marker not in used:
                tail = follow(step + 1, target_key, used | {marker})
                if tail is not None:
                    return [source.cite(edge.evidence), *tail]
        failed.add(state)
        return None

    return follow(0, root_identity, set()) or [], None


def _document_citations(sources: Iterable[_CitationSource]) -> list[OntologyCitation]:
    citations = []
    for source in sources:
        text = source.chunk.content
        citations.append(source.cite(EvidenceSpan(quote=text, start_char=0, end_char=len(text), source="quote")))
        if len(citations) == 8:
            break
    return citations


def read_ontology_citations(
    db: Session,
    *,
    tenant_id: UUID,
    account_id: str,
    version_id: UUID,
    request: OntologyQuestion,
    plan: QuestionPlan,
    definition: OntologyDefinition,
    observed_at: datetime,
    require_active: bool = True,
) -> tuple[list[OntologyCitation], list[str]]:
    concept_sources = {source for name in plan.concept_ids for source in definition.concepts[name].sources}
    query_sources = concept_sources | {
        source for query_id in plan.query_ids for source in definition.named_queries[query_id].sources
    }
    if not query_sources and (not plan.business_key or not plan.object_type):
        return [], ["请选择明确的业务对象"]
    datasets = []
    unavailable: list[str] = []
    if not request.dataset_ids:
        return [], unavailable
    try:
        versions = readable_dataset_versions(db, tenant_id, account_id, request.dataset_ids)
    except HTTPException as exc:
        if exc.status_code not in {403, 404}:
            raise
        return [], ["知识库不可读"] * len(set(request.dataset_ids))
    for dataset_id in dict.fromkeys(request.dataset_ids):
        if dataset_id not in versions:
            unavailable.append("知识库不可读")
            continue
        if require_active and versions[dataset_id] != version_id:
            unavailable.append("知识库的本体版本不可用")
            continue
        datasets.append(dataset_id)
    if not datasets or request.document_ids == []:
        return [], unavailable
    observation = policy_observation(definition, request, plan, observed_at=observed_at)

    def sources_for(source_ids: set[UUID] | None = None) -> Iterator[_CitationSource]:
        selected = source_ids
        if request.document_ids is not None:
            selected = (
                set(request.document_ids) if source_ids is None else source_ids.intersection(request.document_ids)
            )
        if selected is not None and not selected:
            return
        # Concept sources and intermediate hops need not mention the starting object.
        single_object = source_ids is None and plan.relation_path is None
        rows = iter_readable_evidence(
            db,
            tenant_id=tenant_id,
            account_id=account_id,
            dataset_ids=datasets,
            version_id=version_id,
            document_ids=selected,
            object_type=plan.object_type if single_object else None,
            business_key=plan.business_key if single_object else None,
        )
        yield from _citation_sources(rows, definition, observation)

    if not plan.business_key or not plan.object_type:
        return _document_citations(sources_for(query_sources)), unavailable

    concept_citations = []
    if concept_sources:
        concept_citations = _document_citations(sources_for(concept_sources))
    sources = sources_for()
    if plan.relation_path is not None:
        citations, issue = _path_citations(
            sources, definition, path=plan.relation_path, object_type=plan.object_type, business_key=plan.business_key
        )
        if issue is not None:
            unavailable.append(issue)
        return [*concept_citations, *citations], unavailable

    citations = []
    seen: set[UUID] = set()
    relation_id = plan.relation_id if not (plan.metric_id or plan.function_id) else None
    for source in sources:
        if source.chunk.id in seen:
            continue
        evidence = grounded_citation(
            source.preview,
            source.chunk.content,
            object_type=plan.object_type,
            business_key=plan.business_key,
            relation_id=relation_id if relation_id in definition.relations else None,
        )
        if evidence is not None:
            seen.add(source.chunk.id)
            citations.append(source.cite(evidence))
            if len(citations) >= 8:
                break
    return [*concept_citations, *citations], unavailable


PlanningClient = BaseLLMClient | Callable[[], Awaitable[BaseLLMClient]]


@asynccontextmanager
async def _planning_client(source: PlanningClient) -> AsyncIterator[BaseLLMClient]:
    # The caller owns an existing client; the planner owns a client it constructs.
    if callable(source):
        async with aclosing(await source()) as client:
            yield client
    else:
        yield source


async def _choose_sum_metric(selection: MetricSelection, source: PlanningClient) -> QuestionPlan:
    choices = selection.choices
    schema = {
        "type": "object",
        "properties": {"metric_id": {"type": "string", "enum": sorted(choices)}},
        "additionalProperties": False,
    }
    messages = [
        LLMMessage(
            role=LLMRole.SYSTEM,
            content='只选择一个匹配指标，返回 {"metric_id":"标识"}。没有匹配或无法消歧时返回 {}。候选指标'
            + json.dumps(choices, ensure_ascii=False, separators=(",", ":")),
        ),
        LLMMessage(role=LLMRole.USER, content=selection.intent),
    ]
    try:
        async with asyncio.timeout(_PLANNER_TIMEOUT_SECONDS), _planning_client(source) as client:
            response = await client.chat_with_schema(messages, response_schema=schema, temperature=0)
    except TimeoutError as exc:
        raise OntologyPlannerTimeoutError() from exc
    if response == {}:
        return QuestionPlan()
    if (
        set(response) != {"metric_id"}
        or not isinstance(response["metric_id"], str)
        or response["metric_id"] not in choices
    ):
        raise InvalidOntologyPlanError()
    user = selection.conditions
    return QuestionPlan(
        metric_id=response["metric_id"], metric_query=MetricQuery(filters=user.filters, conditions=user.comparisons)
    )


async def plan_question(
    definition: OntologyDefinition, request: OntologyQuestion, llm_client: PlanningClient
) -> QuestionPlan:
    explicit_as_of = _grounded_as_of(request.question, None)
    exact_metric = _exact_metric_lookup(definition, request)
    if exact_metric is not None:
        return exact_metric
    try:
        direct = declared_measures(definition, request.user_turns(), request.observed_at)
        if direct is not None:
            if len(direct.keys) == 1:
                plan = QuestionPlan(metric_id=direct.keys[0], metric_query=direct.query)
            else:
                plan = QuestionPlan(metric_ids=direct.keys, metric_query=direct.query)
            _ground_metric_time(definition, request, plan)
            return plan
    except ValueError as exc:
        raise InvalidOntologyPlanError() from exc
    concept_ids = [
        concept_id
        for concept_id, concept in definition.concepts.items()
        if any(phrase in request.question for phrase in (concept.label, *concept.aliases) if phrase)
    ]
    names_objects = any(
        phrase in request.question
        for object_id, definition_object in definition.object_types.items()
        for phrase in (object_id, definition_object.label, *definition_object.aliases)
        if phrase
    )
    names_query = any(
        phrase in request.question
        for query_id, query in definition.named_queries.items()
        for phrase in (query_id, query.label)
    )
    folded = _search_text(request.question)
    names_relation_or_rule = any(
        _mentions_key(phrase, request.question, folded)
        for catalog in (definition.relations, definition.rules)
        for item_id, item in catalog.items()
        for phrase in (item_id, item.label)
        if phrase
    )
    if (
        concept_ids
        and _CONCEPT_POLICY_REQUEST.search(request.question)
        and not _CONCEPT_STRUCTURED_REQUEST.search(request.question)
        and not _BUSINESS_IDENTIFIER.search(request.question)
        and not _COUNT_REQUEST.search(request.question)
        and not asks_for_ontology_metric(definition, request.question)
        and _explicit_subject(definition, request.question) is None
        and not names_objects
        and not names_query
        and not names_relation_or_rule
        and not _ACTION_REQUEST.search(request.question)
    ):
        return QuestionPlan(concept_ids=concept_ids, include_documents=True, as_of=explicit_as_of)
    if (
        not request.history
        and not explicit_as_of
        and not (concept_ids or names_query or names_relation_or_rule)
        and not _GROUP_REQUEST.search(request.question)
        and not _METRIC_WINDOW_REQUEST.search(request.question)
        and not _ACTION_REQUEST.search(request.question)
        and not _explicit_subject(definition, request.question)
    ):
        try:
            selection = sum_selection(definition, request.question)
            if selection is not None:
                return await _choose_sum_metric(selection, llm_client)
        except ValueError as exc:
            raise InvalidOntologyPlanError() from exc
    planning = select_planning_catalogue(definition, request.user_turns())
    catalog = {
        "object_types": {
            name: {
                "label": value.label or name,
                "aliases": value.aliases,
                "business_key_fields": value.key,
                "business_key_prefix": value.key_prefix,
                "display_property": value.display_property or ("name" if "name" in value.properties else None),
                "properties": {
                    field: prop.model_dump(
                        include={"type", "label", "enum", "unit", "unit_aliases", "aliases"}, exclude_defaults=True
                    )
                    for field, prop in value.properties.items()
                },
            }
            for name, value in planning.object_types.items()
        },
        "metrics": {
            name: {
                **metric.model_dump(exclude={"required_filters"}, exclude_defaults=True),
                "dimension_labels": {
                    field: planning.object_types[metric.object_type].properties[field].label or field
                    for field in metric.dimensions
                },
            }
            for name, metric in planning.metrics.items()
        },
        "named_queries": {
            name: query.model_dump(exclude={"sql", "sources"}, exclude_defaults=True)
            for name, query in planning.named_queries.items()
        },
        "concepts": {
            name: concept.model_dump(exclude={"sources"}, exclude_defaults=True)
            for name, concept in planning.concepts.items()
        },
        "rules": {key: item.model_dump(exclude_defaults=True) for key, item in planning.rules.items()},
        "relations": {
            key: item.model_dump(by_alias=True, exclude_defaults=True) for key, item in planning.relations.items()
        },
        "functions": {
            key: item.model_dump(mode="json", exclude={"generated_candidate_id"}, exclude_defaults=True)
            for key, item in planning.functions.items()
        },
        "actions": {
            key: {"object_type": item.object_type, "label": item.label, "parameters": item.model_dump()["parameters"]}
            for key, item in planning.actions.items()
        },
    }
    metrics_only = (
        metric_only_catalogue(planning)
        and not request.dataset_ids
        and not request.document_ids
        and not _explicit_subject(definition, request.question)
        and not _BUSINESS_IDENTIFIER.search(request.question)
        and not _ACTION_REQUEST.search(request.question)
        and not _CONCEPT_POLICY_REQUEST.search(request.question)
    )
    allow_object = any(obj.display_property or "name" in obj.properties for obj in planning.object_types.values())
    choices = None
    if metrics_only and not explicit_as_of:
        try:
            choices = metric_choices(planning, request.user_turns(), request.observed_at)
        except ValueError as exc:
            raise InvalidOntologyPlanError() from exc
    if choices:
        task = SELECTION_INSTRUCTIONS
        catalog = {"metrics": choices.labels, "dimensions": choices.dimensions, "filters": choices.filters}
    elif metrics_only:
        task = METRIC_INSTRUCTIONS + (OBJECT_INSTRUCTIONS if allow_object else "")
        catalog = {"object_types": catalog["object_types"], "metrics": catalog["metrics"]}
    else:
        task = (
            "Map the question to this enterprise ontology. Return JSON only. "
            "Use recent user messages to resolve follow-up identifiers, never invent an identifier. "
            "For each explicitly requested metric, fill metric_ids; do not ask the user to choose when "
            "they need several metrics together. metric_candidates is only for genuine ambiguity. "
            "Prefer declared named_queries for their documented business calculations. Select relevant query_ids "
            "and query_parameters keyed by query ID. Use only user-provided parameter values. "
            "Preserve every user-specified filter using its declared property and vocabulary. "
            "Never replace a requested subset with an unfiltered total. "
            "Copy timestamp parameters with their original precision and timezone; do not add seconds or an offset. "
            "For hypothetical inputs, select a declared parameterized calculation rather than aggregating "
            "unrelated records. Do not select database totals merely because they have similar field names. "
            "A parameter ending in percent takes the explicit percentage number, not a fraction. "
            "Omit missing optional parameters. Copy complete identifiers, including their prefix. "
            "A business identifier and a display name are different. Never invent an identifier by adding "
            "a key prefix to a display name. If only a name is provided, copy that name to the object-bound "
            "parameter and object_name so the authorized lookup can resolve its actual identifier. "
            "Never substitute an object key for an unrelated query parameter. "
            "For the same query with different requested groups, provide a list of parameter objects under "
            "that query ID. Do not choose just one group or concatenate group values into a scalar. "
            "Select only relevant queries, leave unrelated rules/metrics unset. "
            "Select relevant concept_ids to retrieve their published source policies, including pure policy "
            "questions without a business object. A concept selects evidence, not a calculation or an action. "
            "Do not invent a business key or query merely to retrieve a concept's policy. "
            "Select only configured metric IDs. Use only the metric's allowed_filters, with values from the user. "
            "Write equality filters in metric_query.filters. For explicitly stated numeric comparisons use "
            "metric_query.conditions with field, operator (lt/le/gt/ge/ne) and values (one literal). "
            "All conditions must hold. Never guess an omitted filter or change the comparison direction. "
            "For grouping or breakdown requests, use metric_query.group_by with the declared dimension IDs. "
            "A grouped dimension is not a request to look up one object. "
            "Omit filters without a user-specified value, including dimensions that are only used for grouping. "
            "Set object_type to the type whose business key the user names (not the type being counted). "
            "Copy the exact identifier to business_key. If the user names an object by its display name "
            "without a business identifier, fill object_name and keep business_key null. "
            "Preserve explicit location or other object qualifiers in object_filters using declared property IDs "
            "and literal values from the user. A name plus its qualifiers must be resolved together. "
            "Return metric_candidates when multiple configured metrics are plausible and the user did not specify one. "
            "Set include_documents for requests asking for a document, source policy, quote or original text. "
            "Set include_object only when the user explicitly asks for the named object's own attributes. "
            "Leave it false when the user asks which other object is linked by a relation, even when quoting evidence. "
            "Set relation_id to a declared relation for listing related objects from the named identifier. "
            "Keep the named identifier's object type even when traversing the relation in reverse. "
            "For a requested path of two to four hops, set relation_path to the declared relation IDs in order. "
            "Both hops must go from the declared source type to the target type. Omit relation_id for a path. "
            "Select rule_id for a request to evaluate one declared rule about a specific object. "
            "Select function_id only when the user asks to call a declared function by name. "
            "For a metric query, select metric_id even if a function wraps that metric. "
            "For an explicit write request, propose a declared action_id, exact object identifier and "
            "action_parameters the user supplied. Copy textual values verbatim and omit missing parameters. "
            "Leave action_id unset for explanations, read-only checks, or requests to keep the object unchanged. "
            "A user-requested preview counts as an action proposal. "
            "Use metric_period=current_month only for explicit 本月/this month requests and omit start/end. "
            "Without a user-requested time range, leave metric_period, start, end and comparison unset. "
            "A metric's before_observation policy does not imply a month or another time range. "
            "Use ISO datetimes in the metric timezone for explicit date ranges. Omit metric_query.observed_at. "
            "For a requested period comparison, set metric_query.start and end for the newer interval and "
            "metric_query.comparison with start and end for the earlier interval, without grouping. "
            "For an explicit historical as-of time (截至 or as of), copy the user's date or timestamp "
            "verbatim to as_of. An as-of time is separate from the metric window. "
            "Use metric_query.historical_state only when the user asks what the status was at a past timestamp. "
        )
    messages = [
        LLMMessage(
            role=LLMRole.SYSTEM,
            content=task
            + f"Observation time: {request.observed_at.isoformat()}\n"
            + json.dumps(catalog, ensure_ascii=False, separators=(",", ":")),
        ),
        *request.history,
        LLMMessage(role=LLMRole.USER, content=request.question),
    ]
    try:
        async with asyncio.timeout(_PLANNER_TIMEOUT_SECONDS), _planning_client(llm_client) as client:
            plan = await _request_question_plan(
                client,
                messages,
                definition=definition,
                planning=planning,
                request=request,
                metrics_only=metrics_only,
                allow_object=allow_object,
                choices=choices,
            )
    except TimeoutError as exc:
        raise OntologyPlannerTimeoutError() from exc
    plan.as_of = explicit_as_of or _grounded_as_of(request.question, plan.as_of)
    if plan.as_of is None and plan.metric_query is not None and _AS_OF_NOW.search(request.question):
        plan.metric_query.historical_state = False
    explicit_subject = _explicit_subject(definition, request.question)
    if (
        explicit_subject is None
        and request.history
        and (plan.metric_id or plan.metric_ids or plan.function_id)
        and not (plan.object_name or plan.action_id or plan.rule_id or plan.query_ids)
    ):
        # A follow-up containing only a time change keeps the last explicit subject.
        text = QuestionValues(request.question).normalized.replace("/", "-")
        rest = _CURRENT_MONTH_REQUEST.sub("", _CALENDAR_PERIOD.sub("", text))
        if rest != text and re.fullmatch(r"(?:\s|那|改为|换成|改成|呢|[？?。，,])*", rest):
            for previous in reversed(request.user_turns()[:-1]):
                if re.search(r"全部|所有|不限定|不限|取消|清除", previous):
                    break
                explicit_subject = _explicit_subject(definition, previous)
                if explicit_subject or _BUSINESS_IDENTIFIER.search(previous):
                    break
    if explicit_subject:
        subject_id, new_key = explicit_subject
        keys = definition.object_types[subject_id].key
        if len(keys) == 1 and plan.metric_query and request.history:
            old_key = plan.metric_query.filters.get(keys[0])
            if (
                isinstance(old_key, str)
                and new_key != old_key
                and not _key_pattern(old_key).search(request.question)
                and any(
                    _explicit_subject(definition, previous) == (subject_id, old_key)
                    for previous in request.user_turns()[:-1]
                )
                and (plan.metric_id or plan.metric_ids or plan.function_id)
            ):
                del plan.metric_query.filters[keys[0]]
        plan.object_type, plan.business_key = explicit_subject
        plan.object_name = None
    for field, catalog in (
        ("relation_id", definition.relations),
        ("rule_id", definition.rules),
    ):
        explicit = [key for key in catalog if _mentions_key(key, request.question, folded)]
        if len(explicit) == 1:
            setattr(plan, field, explicit[0])
    if _ACTION_PREVIEW_DECLINED.search(request.question):
        plan.action_id = None
        plan.action_parameters = {}
    action = definition.actions.get(plan.action_id)
    if action is not None:
        supplied = QuestionValues(request.question)
        plan.action_parameters = {
            name: value
            for name, value in plan.action_parameters.items()
            if name in action.parameters and supplied.supports(name, value, action.parameters[name])
        }
    function = definition.functions.get(plan.function_id)
    if function and not (plan.rule_id or plan.action_id):
        candidates = {metric_id for metric_id in plan.metric_candidates if metric_id in definition.metrics}
        names = (plan.function_id, function.label)
        if (
            candidates == {function.metric}
            and plan.metric_id in (None, function.metric)
            and not any(name and _key_pattern(name).search(request.question) for name in names)
        ):
            plan.metric_id = function.metric
            plan.function_id = None
    user_context = "\n".join(request.user_turns())
    if plan.business_key and not _key_pattern(plan.business_key).search(user_context):
        plan.business_key = None
    if plan.object_type in definition.object_types and not (plan.business_key or plan.object_name):
        object_definition = definition.object_types[plan.object_type]
        name_property = object_definition.display_property or "name"
        name = plan.object_filters.get(name_property)
        if name_property in object_definition.properties and isinstance(name, str):
            plan.object_name = name
            del plan.object_filters[name_property]
    if plan.object_name and plan.object_name not in user_context:
        plan.object_name = None
    if plan.object_type not in definition.object_types or not (plan.business_key or plan.object_name):
        plan.object_type = None
        plan.business_key = None
        plan.object_name = None
        plan.object_filters = {}
    for name, value in plan.object_filters.items():
        prop = definition.object_types[plan.object_type].properties.get(name)
        if prop is None or prop.multiple or not _key_pattern(str(value)).search(user_context):
            raise InvalidOntologyPlanError()
        try:
            prop.parse(value)
        except ValueError as exc:
            raise InvalidOntologyPlanError() from exc
    if plan.metric_query is not None and plan.metric_query.group_by and not _GROUP_REQUEST.search(user_context):
        # A dimension fixed to a single value is a filter, unless the user requested a breakdown.
        query = plan.metric_query
        query.group_by = [field for field in query.group_by if field not in query.filters]
    if plan.rule_id and (
        plan.rule_id not in definition.rules or definition.rules[plan.rule_id].object_type != plan.object_type
    ):
        plan.rule_id = None
    if _POLICY_VERSION_REQUEST.search(request.question) or _CONFIRMED_POLICY_REQUEST.search(request.question):
        plan.include_documents = True
    if plan.relation_path is not None:
        plan.relation_id = None
        plan.include_documents = True
    elif plan.relation_id in definition.relations and plan.relation_id not in definition.relation_bindings:
        plan.include_documents = True
    _ground_metric_time(definition, request, plan)
    _validate_plan_catalogue(definition, plan)
    return plan


def _followup_metric(definition: OntologyDefinition, question: str) -> str | None:
    """A bare measure switch replaces the previous selection, keeping its business scope."""
    text = question.strip().rstrip("？?。！!").strip()
    name = re.sub(r"^(?:那么?\s*)?(?:改为|改成|换成|只看|只要)?", "", text).removesuffix("呢").strip()
    folded = name.casefold()
    matches = [
        key
        for key, metric in definition.metrics.items()
        if name in (metric.label, *metric.aliases) or folded == key.casefold()
    ]
    return matches[0] if len(matches) == 1 else None


def _validate_query_parameters(definition: OntologyDefinition, request: OntologyQuestion, plan: QuestionPlan) -> None:
    if set(plan.concept_ids) - definition.concepts.keys():
        raise InvalidOntologyPlanError()
    referenced = set(plan.query_ids) | plan.query_parameters.keys()
    if referenced - definition.named_queries.keys():
        raise InvalidOntologyPlanError()
    turns = request.user_turns()
    user_context = "\n".join(turns)
    supplied = QuestionValues(user_context)
    metric_ids = set(plan.metric_ids)
    if plan.metric_id:
        metric_ids.add(plan.metric_id)
    if plan.function_id:
        metric_ids.add(definition.functions[plan.function_id].metric)
    explicit = {}
    if metric_ids:
        scope_types = {"number", "integer"}
        if len(turns) > 1 and not plan.function_id:
            selected = _followup_metric(definition, turns[-1])
            if selected is not None and selected in metric_ids:
                # Retain inherited string filters even when the new metric must reject them.
                scope_types.add("string")
                if len(metric_ids) > 1:
                    plan.metric_id = selected
                    plan.metric_ids = []
                    metric_ids = {selected}
        metrics = [definition.metrics[name] for name in sorted(metric_ids)]
        # A single plan shares one predicate set. Never silently drop a filter for a second metric.
        by_type: dict[str, set[str]] = {}
        for metric in metrics:
            by_type.setdefault(metric.object_type, set()).update(metric.allowed_filters)
        conditions = []
        cleared = set()
        for type_id, fields in by_type.items():
            obj = definition.object_types[type_id]
            # Parse before checking allowed_filters so unsupported conditions cannot silently become a total.
            fields.update(key for key, prop in obj.properties.items() if prop.type in scope_types and not prop.multiple)
            available = (m for m in definition.metrics.values() if m.object_type == type_id)
            chosen = explicit_conditions(obj, fields, turns, measures=available)
            explicit.update(chosen.filters)
            cleared.update(chosen.cleared)
            for predicate in chosen.comparisons:
                if predicate not in conditions:
                    conditions.append(predicate)
        common = set.intersection(*(set(metric.allowed_filters) for metric in metrics))
        if (explicit.keys() | {item.field for item in conditions}) - common:
            raise InvalidOntologyPlanError()
        model = plan.metric_query or MetricQuery()
        grounded_fields = {item.field for item in conditions} | explicit.keys() | cleared
        if any(item.field not in grounded_fields for item in model.conditions):
            raise InvalidOntologyPlanError()
        if grounded_fields:
            filters = {name: value for name, value in model.filters.items() if name not in grounded_fields}
            plan.metric_query = MetricQuery.model_validate(
                {
                    **model.model_dump(),
                    "filters": {**filters, **explicit},
                    "conditions": conditions,
                }
            )
        group = requested_group(turns)
        if group is not None:
            dimensions = [group_fields(definition, metric, group) for metric in metrics] if group else [[]]
            if all(fields == dimensions[0] for fields in dimensions) and (dimensions[0] or not group):
                plan.metric_query = (plan.metric_query or MetricQuery()).model_copy(update={"group_by": dimensions[0]})
    if plan.metric_query and plan.metric_query.filters:
        for metric_id in metric_ids:
            metric = definition.metrics[metric_id]
            properties = definition.object_types[metric.object_type].properties
            for name, value in plan.metric_query.filters.items():
                if metric.required_filters.get(name) == value:
                    continue
                if name not in metric.allowed_filters or (
                    name not in explicit and not supplied.supports(name, value, properties[name])
                ):
                    raise InvalidOntologyPlanError()
    for query_id in plan.query_parameters:
        configured = definition.named_queries[query_id]
        for parameters in plan.parameter_sets(query_id):
            for name, value in parameters.items():
                parameter = configured.parameters.get(name)
                if parameter is None:
                    raise InvalidOntologyPlanError()
                if value is None:
                    continue
                field = PropertyDefinition(type=parameter.type, enum=parameter.enum)
                if not supplied.supports(name, value, field):
                    raise InvalidOntologyPlanError()
    for query_id in plan.query_ids:
        configured = definition.named_queries[query_id]
        for name, parameter in configured.parameters.items():
            requested_values = [value for value in parameter.enum if _key_pattern(value).search(user_context)]
            if requested_values and any(
                parameters.get(name) not in requested_values for parameters in plan.parameter_sets(query_id)
            ):
                raise InvalidOntologyPlanError()


def _question_plan_schema(definition: OntologyDefinition) -> dict:
    schema = QuestionPlan.model_json_schema()
    for fields, catalogue in (
        (("object_type",), definition.object_types),
        (("metric_id", "metric_ids", "metric_candidates"), definition.metrics),
        (("query_ids",), definition.named_queries),
        (("concept_ids",), definition.concepts),
        (("function_id",), definition.functions),
        (("rule_id",), definition.rules),
        (("action_id",), definition.actions),
        (("relation_id", "relation_path"), definition.relations),
    ):
        for field in fields:
            prop = schema["properties"][field]
            target = prop["anyOf"][0] if "anyOf" in prop else prop
            target = target["items"] if target.get("type") == "array" else target
            target["enum"] = sorted(catalogue)
    schema["properties"]["query_parameters"]["propertyNames"] = {"enum": sorted(definition.named_queries)}
    return schema


def _validate_plan_catalogue(definition: OntologyDefinition, plan: QuestionPlan) -> None:
    for fields, catalogue in (
        (("object_type",), definition.object_types),
        (("metric_id", "metric_ids", "metric_candidates"), definition.metrics),
        (("function_id",), definition.functions),
        (("rule_id",), definition.rules),
        (("action_id",), definition.actions),
        (("relation_id", "relation_path"), definition.relations),
    ):
        for field in fields:
            value = getattr(plan, field)
            identifiers = value if isinstance(value, list) else ([] if value is None else [value])
            if set(identifiers) - catalogue.keys():
                raise InvalidOntologyPlanError()
    if plan.relation_path is not None:
        current = plan.object_type
        for relation_id in plan.relation_path:
            relation = definition.relations[relation_id]
            if current != relation.source_type:
                raise InvalidOntologyPlanError()
            current = relation.target_type
    elif plan.relation_id is not None and plan.object_type is not None:
        relation = definition.relations[plan.relation_id]
        if plan.object_type not in {relation.source_type, relation.target_type}:
            raise InvalidOntologyPlanError()


async def _request_question_plan(
    llm_client: BaseLLMClient,
    messages: list[LLMMessage],
    *,
    definition: OntologyDefinition,
    planning: OntologyDefinition,
    request: OntologyQuestion,
    metrics_only: bool = False,
    allow_object: bool = False,
    choices: MetricChoices | None = None,
) -> QuestionPlan:
    if choices:
        schema = choices.schema()
    else:
        schema = _question_plan_schema(planning)
        if metrics_only:
            schema = restrict_to_metrics(schema, allow_object=allow_object)
    folded = _search_text(request.question)
    explicit = {}
    for field, catalog in (("function_id", planning.functions), ("metric_id", planning.metrics)):
        names = [key for key in catalog if _mentions_key(key, request.question, folded)]
        if len(names) == 1:
            explicit[field] = names[0]

    async def validated(temperature: float) -> QuestionPlan:
        options = {"selection_only": True} if choices and isinstance(llm_client, OpenAIChatClient) else {}
        raw = await llm_client.chat_with_schema(messages, response_schema=schema, temperature=temperature, **options)
        plan = QuestionPlan.model_validate(raw)
        if metrics_only and plan.model_fields_set - schema["properties"].keys():
            raise InvalidOntologyPlanError()
        _validate_plan_catalogue(planning, plan)
        plan = plan.model_copy(update=explicit)
        if choices:
            choices.validate(plan.metric_query)
            if len(request.user_turns()) > 1 and (plan.metric_id or plan.metric_ids):
                # Carry unique quoted categories through a dimension-only follow-up.
                # The ordinary permission and literal checks below still apply.
                query = plan.metric_query or MetricQuery()
                inherited = {
                    field: value
                    for field, value in choices.filters.items()
                    if value not in request.question and field not in query.filters
                }
                if inherited:
                    plan.metric_query = query.model_copy(update={"filters": {**query.filters, **inherited}})
        _validate_query_parameters(definition, request, plan)
        if choices and (plan.metric_id or plan.metric_ids) and choices.filters:
            applied = plan.metric_query.filters if plan.metric_query is not None else {}
            keys = set(plan.metric_ids)
            if plan.metric_id:
                keys.add(plan.metric_id)
            for name, value in choices.filters.items():
                if applied.get(name) != value and not all(
                    definition.metrics[key].required_filters.get(name) == value for key in keys
                ):
                    raise InvalidOntologyPlanError()
        return plan

    try:
        return await validated(0.1)
    except (ValueError, InvalidOntologyPlanError) as error:
        if isinstance(error, ValidationError):
            invalid = ", ".join(".".join(map(str, item["loc"])) for item in error.errors(include_input=False))
        elif isinstance(error, InvalidOntologyPlanError) and metrics_only:
            invalid = "Use declared metrics and fields only. Omit inferred filter values and unrelated plan fields."
        elif isinstance(error, InvalidOntologyPlanError):
            invalid = (
                "Use only declared object, metric, query, concept, function, rule, action and relation IDs; "
                "relation_path must follow connected source-to-target hops from object_type. "
                "Preserve explicit enum filters and copy user values without adding a timezone"
            )
        else:
            invalid = "JSON object"
    messages.insert(
        1,
        LLMMessage(
            role=LLMRole.SYSTEM,
            content=f"Correct these invalid fields: {invalid}. Omit optional fields you cannot fill. Return JSON only.",
        ),
    )
    try:
        return await validated(0)
    except (ValueError, InvalidOntologyPlanError) as exc:
        raise InvalidOntologyPlanError() from exc


def _planned_metric_query(
    definition: OntologyDefinition, metric_id: str, plan: QuestionPlan, observed_at: datetime
) -> MetricQuery:
    metric = definition.metrics[metric_id]
    query = plan.metric_query or MetricQuery()
    filters = {
        key: value
        for key, value in query.filters.items()
        if key not in metric.required_filters or metric.required_filters[key] != value
    }
    start, end = query.start, query.end
    if plan.metric_period == "current_month":
        start, end = _calendar_interval("本月", observed_at, ZoneInfo(metric.timezone))
    return MetricQuery(
        filters=filters,
        conditions=query.conditions,
        group_by=query.group_by,
        start=start,
        end=end,
        observed_at=observed_at.astimezone(UTC) if plan.as_of is not None else observed_at,
        historical_state=plan.as_of is not None or query.historical_state,
        comparison=query.comparison,
    )


def _scope_metric_to_object(
    db: Session,
    definition: OntologyDefinition,
    metric_id: str,
    plan: QuestionPlan,
    query: MetricQuery,
    *,
    tenant_id: UUID,
    account_id: str,
) -> MetricQuery:
    if plan.object_type is None or plan.business_key is None:
        return query
    metric = definition.metrics[metric_id]
    key = _planned_key(definition, plan)
    [key_field] = key
    target = primary_binding(definition, plan.object_type)
    source = primary_binding(definition, metric.object_type)
    if metric.object_type == plan.object_type:
        field = key_field
    else:
        target_key = target.columns[key_field].column
        join_columns = set()
        for name, mapping in definition.relation_bindings.items():
            if plan.relation_id is not None and name != plan.relation_id:
                continue
            rel = definition.relations[name]
            if mapping.bridge_asset_id is not None:
                continue
            if (rel.source_type, rel.target_type) == (metric.object_type, plan.object_type):
                own, foreign = mapping.source_columns, mapping.target_columns
            elif (rel.source_type, rel.target_type) == (plan.object_type, metric.object_type):
                own, foreign = mapping.target_columns, mapping.source_columns
            else:
                continue
            if foreign == [target_key]:
                join_columns.add(own[0])
        dimensions = {prop for prop in metric.allowed_filters if source.columns[prop].column in join_columns}
        if len(dimensions) != 1:
            raise ValueError("Metric needs an unambiguous authorized relation to the requested object")
        [field] = dimensions
    if field not in metric.allowed_filters:
        raise ValueError("Metric does not declare the requested object dimension")
    prop = definition.object_types[plan.object_type].properties[key_field]
    logical_key = prop.parse(key[key_field])
    if field in query.filters and prop.parse(query.filters[field]) != logical_key:
        raise _UnsupportedMetricSpecificityError("对象编号与指标筛选条件不一致，请确认查询范围")
    if metric.object_type != plan.object_type and (target.columns[key_field].values or source.columns[field].values):
        [raw] = read_relation_anchor(
            db,
            tenant_id=tenant_id,
            account_id=account_id,
            definition=definition,
            source=target,
            key=key,
            columns=target.identity_columns,
            historical_at=query.observed_at if query.historical_state else None,
        )
        if raw is None or (isinstance(raw, str) and not raw.strip()):
            raise ValueError("Relation requires a non-empty source identity")
        return RelatedMetricQuery(
            **query.model_dump(exclude={"filters"}),
            filters={**query.filters, field: logical_key.isoformat() if isinstance(logical_key, date) else logical_key},
            relation_type=metric.object_type,
            relation_field=field,
            source_key=raw.isoformat() if isinstance(raw, date) else raw,
        )
    # A direct, unmapped key may identify the authorized subject of an archived metric
    # even if the subject directory has no history. Never read its attributes here.
    resolved = read_business_object(
        db,
        definition=definition,
        tenant_id=tenant_id,
        account_id=account_id,
        object_type=plan.object_type,
        key=key,
        properties=set(),
        historical_at=query.observed_at if query.historical_state and target.snapshot_observed_at else None,
    )
    value = resolved.key[key_field]
    if isinstance(value, date):
        value = value.isoformat()
    return query.model_copy(update={"filters": {**query.filters, field: value}})


def _planned_key(definition: OntologyDefinition, plan: QuestionPlan) -> dict[str, Scalar]:
    if plan.object_type is None or plan.business_key is None:
        raise ValueError("An unambiguous object identity is required")
    definition_key = definition.object_types[plan.object_type].key
    if len(definition_key) != 1:
        raise ValueError("Supply all business key fields through object lookup")
    return {definition_key[0]: plan.business_key}


def _read_planned_behaviors(
    db: Session,
    result: OntologyAnswer,
    *,
    definition: OntologyDefinition,
    version_id: UUID,
    tenant_id: UUID,
    account_id: str,
    observed_at: datetime,
    request: OntologyQuestion,
) -> list[str]:
    plan = result.plan
    parts = []
    if plan.rule_id:
        try:
            rule = definition.rules[plan.rule_id]
            if rule.object_type != plan.object_type:
                raise ValueError("The rule applies to a different object type")
            result.rule = read_rule(
                db,
                definition=definition,
                tenant_id=tenant_id,
                account_id=account_id,
                version_id=version_id,
                rule_id=plan.rule_id,
                request=RuleRequest(key=_planned_key(definition, plan), observed_at=observed_at),
                historical_state=plan.as_of is not None,
            )
            if any(item.reason == "historical_state_unavailable" for item in result.rule.functions):
                result.note_history_gap()
            outcome = {"true": "成立", "false": "不成立", "unknown": "待确认"}[result.rule.outcome]
            parts.append(f"{rule.label or plan.rule_id}：{outcome}。")
        except HistoricalStateUnavailableError:
            result.note_history_gap()
        except (HTTPException, PermissionError, ValueError, FileNotFoundError, KeyError):
            result.unavailable.append("规则或对象事实不可用")
    if plan.function_id:
        try:
            function = definition.functions[plan.function_id]
            _check_metric_specificity(definition, function.metric, plan, request)
            query = _scope_metric_to_object(
                db,
                definition,
                function.metric,
                plan,
                _planned_metric_query(definition, function.metric, plan, observed_at),
                tenant_id=tenant_id,
                account_id=account_id,
            )
            result.function = run_function(
                db,
                definition=definition,
                tenant_id=tenant_id,
                account_id=account_id,
                version_id=version_id,
                function_id=plan.function_id,
                request=query,
            )
            if result.function.result.complete and result.function.result.value is not None:
                parts.append(f"{function.label or plan.function_id}为 {result.function.result.value}。")
            elif result.function.result.reason == "historical_state_unavailable":
                result.note_history_gap()
            else:
                result.unavailable.append("函数所需数据覆盖不足")
        except _UnsupportedMetricSpecificityError as exc:
            result.unavailable.append(str(exc))
        except (HTTPException, PermissionError, ValueError, FileNotFoundError, KeyError):
            result.unavailable.append("函数或数据来源不可用")
    return parts


def resolve_question_time(
    db: Session, tenant_id: UUID, version_id: UUID, request: OntologyQuestion
) -> OntologyQuestion:
    if request.snapshot_id is None:
        return request
    instant = snapshot_observation_time(db, tenant_id, version_id, request.snapshot_id)
    if "observed_at" in request.model_fields_set and request.observed_at != instant:
        raise HTTPException(409, "查询时间与所选快照不一致。")
    return request.model_copy(update={"observed_at": instant})


async def answer_ontology_question(
    db: Session,
    *,
    definition: OntologyDefinition,
    version_id: UUID,
    tenant_id: UUID,
    account_id: str,
    request: OntologyQuestion,
    llm_client: PlanningClient,
    require_active: bool = True,
    documents_only: bool = False,
) -> OntologyAnswer:
    request = resolve_question_time(db, tenant_id, version_id, request)
    plan = await plan_question(definition, request, llm_client)
    return execute_question_plan(
        db,
        definition=definition,
        version_id=version_id,
        tenant_id=tenant_id,
        account_id=account_id,
        request=request,
        plan=plan,
        require_active=require_active,
        documents_only=documents_only,
    )


def _grouped_metric_table(result: MetricResult, definition: OntologyDefinition, metric: MetricDefinition) -> str:
    fields = result.query.group_by
    properties = definition.object_types[metric.object_type].properties
    label = metric.label or result.metric
    heading = f"{label}（{metric.unit}）" if metric.unit else label

    def cell(value: object) -> str:
        return re.sub(r"([\\`*_\[\]~<>])", r"\\\1", str(value)) if value is not None else "未登记"

    return build_markdown_table(
        header=[*(cell(properties[field].label or field) for field in fields), cell(heading)],
        rows=[
            [
                *(cell(group.dimensions[field]) for field in fields),
                cell(group.value) if group.value is not None else "—",
            ]
            for group in result.groups or []
        ],
    )


def execute_question_plan(
    db: Session,
    *,
    definition: OntologyDefinition,
    version_id: UUID,
    tenant_id: UUID,
    account_id: str,
    request: OntologyQuestion,
    plan: QuestionPlan,
    require_active: bool = True,
    documents_only: bool = False,
) -> OntologyAnswer:
    if documents_only:
        plan = QuestionPlan(
            object_type=plan.object_type,
            business_key=plan.business_key,
            concept_ids=plan.concept_ids,
            as_of=plan.as_of,
            relation_id=plan.relation_id,
            relation_path=plan.relation_path,
            include_documents=True,
            action_id=plan.action_id,
            action_parameters=plan.action_parameters,
        )
    snapshot = None
    if request.snapshot_id is not None:
        definition, snapshot = resolve_data_snapshot(
            db,
            tenant_id=tenant_id,
            account_id=account_id,
            version_id=version_id,
            definition=definition,
            snapshot_id=request.snapshot_id,
        )
        if plan.action_id is not None:
            raise HTTPException(409, "历史快照只支持查询，执行动作前请切回实时数据。")
        if plan.as_of is not None:
            try:
                requested = _question_observation_time(definition, plan, request.observed_at)
            except ValueError as exc:
                raise HTTPException(409, "请核对问题时间与所选快照。") from exc
            if requested != snapshot.observed_at:
                raise HTTPException(409, "问题中的观察时间与所选快照不一致。")
        plan = plan.model_copy(update={"as_of": snapshot.observed_at.isoformat()})
    result = OntologyAnswer(ontology_version_id=version_id, plan=plan, answer="", snapshot=snapshot)
    try:
        observed_at = _question_observation_time(definition, plan, request.observed_at)
    except ValueError:
        result.unavailable = [_HISTORICAL_STATE_UNAVAILABLE]
        result.answer = _HISTORICAL_STATE_UNAVAILABLE
        return result
    historical_at = observed_at if plan.as_of is not None else None
    result.metric_choices = list(
        dict.fromkeys(metric_id for metric_id in plan.metric_candidates if metric_id in definition.metrics)
    )
    if (
        len(result.metric_choices) > 1
        and not plan.metric_ids
        and not plan.query_ids
        and not (plan.metric_id and _key_pattern(plan.metric_id).search(request.question))
    ):
        result.answer = "请选择指标：" + "、".join(
            definition.metrics[item].label or item for item in result.metric_choices
        )
        return result
    if plan.object_type and plan.object_name and not plan.business_key:
        try:
            choices, complete = find_objects_by_name(
                db,
                tenant_id=tenant_id,
                account_id=account_id,
                definition=definition,
                object_type=plan.object_type,
                name=plan.object_name,
                filters=plan.object_filters,
                historical_at=historical_at,
            )
        except HistoricalStateUnavailableError:
            result.note_history_gap()
            return _finish_answer(
                db,
                result,
                [],
                definition=definition,
                tenant_id=tenant_id,
                account_id=account_id,
                request=request,
                observed_at=observed_at,
                require_active=require_active,
            )
        except (HTTPException, PermissionError, ValueError, FileNotFoundError):
            choices, complete = [], False
        if len(choices) == 1 and complete and len(choices[0].key) == 1:
            plan = plan.model_copy(update={"business_key": str(next(iter(choices[0].key.values())))})
            result.plan = plan
        else:
            object_definition = definition.object_types[plan.object_type]
            name_field = object_definition.display_property or "name"
            choice_fields = {*object_definition.key, name_field}
            result.object_choices = [
                item.model_copy(
                    update={
                        "attributes": {key: value for key, value in item.attributes.items() if key in choice_fields}
                    }
                )
                for item in choices
            ]
            labels = [" / ".join(map(str, item.key.values())) for item in choices]
            result.answer = "请选择业务对象：" + "、".join(labels) if labels else "请提供可核验的业务主键。"
            return result
    parts = []
    for query_id in plan.query_ids:
        if query_id not in definition.named_queries:
            raise ValueError(f"Unknown ontology business query: {query_id}")
        batch = []
        for parameters in plan.parameter_sets(query_id):
            try:
                query_parameters = dict(parameters)
                for name, parameter in definition.named_queries[query_id].parameters.items():
                    if (
                        parameter.object_type == plan.object_type
                        and plan.business_key
                        and query_parameters.get(name) in (None, plan.object_name)
                    ):
                        query_parameters[name] = plan.business_key
                batch.append(
                    run_named_query(
                        db,
                        definition=definition,
                        tenant_id=tenant_id,
                        account_id=account_id,
                        query_id=query_id,
                        parameters=query_parameters,
                        document_ids=request.document_ids,
                        historical_at=historical_at,
                    )
                )
            except HistoricalStateUnavailableError:
                result.note_history_gap()
            except (HTTPException, TableIdentityError, PermissionError, FileNotFoundError) as exc:
                if isinstance(exc, TableIdentityError) or isinstance(exc, HTTPException) and exc.status_code == 409:
                    batch.clear()
                    result.unavailable.append(
                        f"{definition.named_queries[query_id].label}：数据源已变更，请复核绑定和业务键"
                    )
                    break
                if isinstance(exc, HTTPException) and exc.status_code not in {403, 404}:
                    raise
                result.unavailable.append(f"{definition.named_queries[query_id].label}：无法访问查询数据来源")
            except ValueError as exc:
                result.unavailable.append(f"{definition.named_queries[query_id].label}：{exc}")
        result.queries.extend(batch)
    metric_ids = [item for item in dict.fromkeys(plan.metric_ids) if item != plan.metric_id]
    if plan.metric_id is not None:
        metric_ids.append(plan.metric_id)
    for metric_id in metric_ids:
        try:
            metric_plan = plan
            metric_time = observed_at
            if plan.metric_ids:
                # Calendar days have a different UTC instant for each published business timezone.
                metric_plan = plan.model_copy(
                    deep=True, update={"metric_id": metric_id, "metric_ids": [], "function_id": None}
                )
                _ground_metric_time(definition, request, metric_plan)
                metric_time = _question_observation_time(definition, metric_plan, request.observed_at)
            _check_metric_specificity(
                definition, metric_id, metric_plan, request, multiple_measures=len(metric_ids) > 1
            )
            metric_query = _planned_metric_query(definition, metric_id, metric_plan, metric_time)
            metric_query = _scope_metric_to_object(
                db,
                definition,
                metric_id,
                metric_plan,
                metric_query,
                tenant_id=tenant_id,
                account_id=account_id,
            )
            reading = evaluate_snapshot_metric(
                db,
                definition=definition,
                metric_id=metric_id,
                query=metric_query,
                tenant_id=tenant_id,
                account_id=account_id,
            )
            if metric_id == plan.metric_id:
                result.metric = reading
            else:
                result.metrics.append(reading)
            configured = definition.metrics[metric_id]
            label = configured.label or metric_id
            prefix = "" if reading.complete else "在当前数据覆盖范围内，"
            if reading.groups:
                parts.append(f"{prefix}{label}的分组结果如下。")
                parts.append(_grouped_metric_table(reading, definition, configured))
                if reading.reason == "group_limit_reached":
                    parts.append("分组结果已达到单次返回上限。")
            elif reading.groups == [] and reading.complete:
                parts.append(f"{label}在当前授权和筛选条件下没有分组。")
            elif reading.reason == "historical_state_unavailable":
                result.note_history_gap()
            elif reading.value is None:
                result.unavailable.append(
                    "除数为零，无法计算比例" if reading.reason == "zero_formula_denominator" else "指标值缺少可用数据"
                )
            else:
                parts.append(f"{prefix}{label}为 {reading.value}{configured.unit or ''}。")
            comparison = reading.comparison
            if comparison is not None:
                if comparison.change is None:
                    result.unavailable.append("对比期间缺少完整可用数据")
                else:
                    parts.append(f"对比期为 {comparison.value}{configured.unit or ''}，变化 {comparison.change:+}。")
                    if comparison.change_percent is not None:
                        parts.append(f"变化率 {comparison.change_percent:+.2f}%。")
        except _UnsupportedMetricSpecificityError as exc:
            result.unavailable.append(str(exc))
        except EdoSourceError as exc:
            result.unavailable.append(
                "EDO 工作修订已变化，数据绑定待复核" if exc.code == "edo_revision_drift" else "EDO 数据来源不可用"
            )
        except (HTTPException, PermissionError, ValueError, FileNotFoundError, KeyError):
            result.unavailable.append("指标或数据来源不可用")
    if plan.include_object:
        try:
            key = _planned_key(definition, plan)
            result.object = read_business_object(
                db,
                definition=definition,
                tenant_id=tenant_id,
                account_id=account_id,
                object_type=plan.object_type,
                key=key,
                historical_at=historical_at,
            )
            parts.append("，".join(f"{prop}：{value}" for prop, value in result.object.attributes.items()))
        except HistoricalStateUnavailableError:
            result.note_history_gap()
        except (HTTPException, PermissionError, ValueError, FileNotFoundError, KeyError):
            result.unavailable.append("对象或数据来源不可用")
    if (
        not documents_only
        and plan.relation_id
        and (plan.relation_id in definition.relation_bindings or not plan.include_documents)
    ):
        try:
            key = _planned_key(definition, plan)
            result.related = read_related_objects(
                db,
                definition=definition,
                tenant_id=tenant_id,
                account_id=account_id,
                relation_id=plan.relation_id,
                from_object=plan.object_type,
                key=key,
                historical_at=historical_at,
            )
            label = definition.relations[plan.relation_id].label or plan.relation_id
            objects = "、".join("/".join(map(str, item.key.values())) for item in result.related.objects) or "无"
            parts.append(f"{label}：{objects}" + ("" if result.related.complete else "（部分结果）"))
        except HistoricalStateUnavailableError:
            result.note_history_gap()
        except (HTTPException, PermissionError, ValueError, FileNotFoundError, KeyError):
            result.unavailable.append("关系或数据来源不可用")
    parts.extend(
        _read_planned_behaviors(
            db,
            result,
            definition=definition,
            version_id=version_id,
            tenant_id=tenant_id,
            account_id=account_id,
            observed_at=observed_at,
            request=request,
        )
    )
    if plan.action_id is not None:
        action = definition.actions.get(plan.action_id)
        if action is not None and action.object_type == plan.object_type and plan.business_key:
            parts.append(f"可预演动作「{action.label or plan.action_id}」，对象 {plan.business_key}。")
        else:
            result.unavailable.append("请选择有效的业务动作和对象")
    return _finish_answer(
        db,
        result,
        parts,
        definition=definition,
        tenant_id=tenant_id,
        account_id=account_id,
        request=request,
        observed_at=observed_at,
        require_active=require_active,
    )


def _finish_answer(
    db: Session,
    result: OntologyAnswer,
    parts: list[str],
    *,
    definition: OntologyDefinition,
    tenant_id: UUID,
    account_id: str,
    request: OntologyQuestion,
    observed_at: datetime,
    require_active: bool,
) -> OntologyAnswer:
    plan = result.plan
    if plan.include_documents or plan.concept_ids:
        result.citations, unavailable = read_ontology_citations(
            db,
            tenant_id=tenant_id,
            account_id=account_id,
            version_id=result.ontology_version_id,
            request=request,
            plan=plan,
            definition=definition,
            observed_at=observed_at,
            require_active=require_active,
        )
        result.unavailable.extend(unavailable)
        if result.citations:
            if plan.relation_path is not None:
                names = [definition.relations[item].label or item for item in plan.relation_path]
                hops = ("两", "三", "四")[len(plan.relation_path) - 2]
                parts.append(f"找到一条有原文支持的{hops}跳路径。" + " → ".join(names))
            for citation in result.citations:
                page = f"第 {citation.page} 页" if citation.page is not None else "原文"
                suffix = "（适用时间待确认）" if citation.applicability == "pending" else ""
                parts.append(f"《{citation.filename}》{page}{suffix}：{citation.evidence.quote}")
            for key, field in definition.document_metadata.items():
                if not field.compare_across_documents:
                    continue
                values = {
                    tuple(sorted(str(value) for value in citation.metadata[key]))
                    for citation in result.citations
                    if citation.applicability == "applicable" and key in citation.metadata
                }
                if len(values) > 1:
                    result.conflicts.append(key)
                    parts.append(f"同时生效的文件中「{field.label or key}」存在冲突。")
        else:
            result.unavailable.append(
                f"未找到{'两' if len(plan.relation_path) == 2 else '各'}跳均有原文依据的关系路径"
                if plan.relation_path is not None
                else "未找到可核验的文档证据"
            )
    result.answer = "\n\n".join(parts + result.unavailable) or "请明确要查询的业务对象或指标。"
    return result
