"""Calendar grounding is independent of metric vocabulary and the model's dates."""

from datetime import UTC, datetime, timedelta
from uuid import uuid4
from zoneinfo import ZoneInfo

import pytest

from app.rag.kg.enterprise_ontology import consumption
from app.rag.kg.enterprise_ontology.definition import OntologyDefinition
from app.rag.kg.enterprise_ontology.metrics import MetricQuery, MetricResult

_OBSERVED = datetime(2033, 7, 2, 1, tzinfo=UTC)


@pytest.mark.parametrize(
    ("text", "start", "end"),
    [
        ("统计6月的指标", "2033-06-01", "2033-07-01"),
        ("统计六月的指标", "2033-06-01", "2033-07-01"),
        ("统计二〇三三年六月的指标", "2033-06-01", "2033-07-01"),
        ("统计今年六月的指标", "2033-06-01", "2033-07-01"),
        ("统计去年六月的指标", "2032-06-01", "2032-07-01"),
        ("统计本月三日至五日的指标", "2033-07-03", "2033-07-06"),
        ("统计2033/6的指标", "2033-06-01", "2033-07-01"),
        ("统计2033.6.3的指标", "2033-06-03", "2033-06-04"),
        ("统计六月三日至五日的指标", "2033-06-03", "2033-06-06"),
        ("统计6月3日到6月5日的指标", "2033-06-03", "2033-06-06"),
        ("统计二〇三三年六月三日至五日的指标", "2033-06-03", "2033-06-06"),
        ("统计2033年6月至8月的指标", "2033-06-01", "2033-09-01"),
        ("统计上个月到本月的指标", "2033-06-01", "2033-08-01"),
        ("统计去年十二月至今年二月的指标", "2032-12-01", "2033-03-01"),
        ("统计2033-06-03 — 2033-06-05的指标", "2033-06-03", "2033-06-06"),
        ("统计2033年的指标", "2033-01-01", "2034-01-01"),
        ("统计去年的指标", "2032-01-01", "2033-01-01"),
        ("统计上一年的指标", "2032-01-01", "2033-01-01"),
        ("统计当年的指标", "2033-01-01", "2034-01-01"),
        ("measure for last month", "2033-06-01", "2033-07-01"),
        ("measure for previous month", "2033-06-01", "2033-07-01"),
        ("measure for prior month", "2033-06-01", "2033-07-01"),
        ("measure for current month", "2033-07-01", "2033-08-01"),
        ("measure for this year", "2033-01-01", "2034-01-01"),
        ("measure for last year", "2032-01-01", "2033-01-01"),
        ("measure during 2033", "2033-01-01", "2034-01-01"),
        ("统计2032年2月29日至29日的指标", "2032-02-29", "2032-03-01"),
    ],
)
def test_calendar_window_resolves_generic_calendar_notation(text, start, end):
    from app.rag.kg.enterprise_ontology.calendar_semantics import calendar_window

    assert calendar_window(text, _OBSERVED, "UTC") == (
        datetime.fromisoformat(start).replace(tzinfo=UTC),
        datetime.fromisoformat(end).replace(tzinfo=UTC),
    )


@pytest.mark.parametrize(("text", "hours"), [("2032年3月14日", 23), ("2032年11月7日", 25)])
def test_local_calendar_days_follow_dst(text, hours):
    from app.rag.kg.enterprise_ontology.calendar_semantics import calendar_window

    start, end = calendar_window(text, _OBSERVED, "America/New_York")
    assert start.hour == end.hour == 0
    assert end.astimezone(UTC) - start.astimezone(UTC) == timedelta(hours=hours)


def test_yearless_dates_use_the_year_in_the_metric_timezone():
    from app.rag.kg.enterprise_ontology.calendar_semantics import calendar_window

    instant = datetime(2033, 1, 1, 0, 30, tzinfo=UTC)
    start, end = calendar_window("12月31日的指标", instant, "America/Los_Angeles")
    assert start.isoformat() == "2032-12-31T00:00:00-08:00"
    assert end.isoformat() == "2033-01-01T00:00:00-08:00"


@pytest.mark.parametrize(
    "text",
    [
        "指标是什么意思？",
        "record_2033-06-03",
        "财年2033年指标",
        "2033年6月以来的指标",
        "2033-06-03T08:30:00Z to 2033-06-05T12:30:00Z",
        "截至2033年6月3日当时的状态是什么？",
        "measure as of 2033-06-03",
        "比较6月和5月的指标",
        "measure in 06/03",
    ],
)
def test_ambiguous_observation_or_non_calendar_text_has_no_single_window(text):
    from app.rag.kg.enterprise_ontology.calendar_semantics import calendar_window

    assert calendar_window(text, _OBSERVED, "UTC") is None


@pytest.mark.parametrize(
    "text", ["六月三十一日", "2033年2月29日", "2033年12月30日至1月2日", "6月9日至3日", "二〇十月", "20333年六月"]
)
def test_invalid_calendar_dates_and_implicit_year_rollover_are_rejected(text):
    from app.rag.kg.enterprise_ontology.calendar_semantics import calendar_window

    with pytest.raises(ValueError):
        calendar_window(text, _OBSERVED, "UTC")


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("查询六月的measure_a", "查询的measure_a"),
        ("统计2033年6月3日至5日的measure_a", "统计的measure_a"),
        ("查询六月category为selected的measure_a", "查询category为selected的measure_a"),
        ("比较六月和五月的measure_a", None),
        ("截至2033年6月3日查询六月的measure_a", None),
        ("查询六月以来的measure_a", None),
        ("marker_at为2033年6月3日的measure_a", None),
    ],
)
def test_stripping_for_direct_metric_matching_preserves_other_qualifiers(text, expected):
    from app.rag.kg.enterprise_ontology.calendar_semantics import strip_calendar_window

    assert strip_calendar_window(text, _OBSERVED, "UTC") == expected


@pytest.fixture
def calendar_definition():
    return OntologyDefinition.model_validate(
        {
            "schema_version": 1,
            "ontology": "calendar_semantics",
            "object_types": {
                "record": {
                    "key": ["id"],
                    "properties": {
                        "id": "string",
                        "occurred_at": "datetime",
                        "marker_at": "date",
                        "value": "number",
                        "category": "string",
                        "duration": {"type": "number", "unit": "日"},
                    },
                }
            },
            "bindings": [
                {
                    "object_type": "record",
                    "role": "primary",
                    "asset_id": "calendar.records",
                    "identity_columns": ["id"],
                    "columns": {
                        "id": "id",
                        "occurred_at": "occurred_at",
                        "marker_at": "marker_at",
                        "value": "value",
                        "category": "category",
                        "duration": "duration",
                    },
                }
            ],
            "metrics": {
                "measure_a": {
                    "object_type": "record",
                    "property": "value",
                    "aggregate": "sum",
                    "time_property": "occurred_at",
                    "allowed_filters": ["category", "marker_at", "duration"],
                    "dimensions": ["category"],
                    "timezone": "America/New_York",
                },
                "measure_b": {
                    "object_type": "record",
                    "property": "id",
                    "aggregate": "count_distinct",
                    "time_property": "occurred_at",
                    "timezone": "UTC",
                },
            },
        }
    )


def test_single_metric_grounds_yearless_month_and_preserves_declared_filters(calendar_definition):
    request = consumption.OntologyQuestion(question="按category分组统计六月的measure_a", observed_at=_OBSERVED)
    plan = consumption.QuestionPlan(
        metric_id="measure_a",
        metric_query=MetricQuery(
            filters={"category": "selected"},
            group_by=["category"],
            start=datetime(2031, 1, 1, tzinfo=UTC),
            end=datetime(2031, 2, 1, tzinfo=UTC),
        ),
    )
    consumption._ground_metric_time(calendar_definition, request, plan)
    consumption._check_metric_specificity(calendar_definition, "measure_a", plan, request)
    query = consumption._planned_metric_query(calendar_definition, "measure_a", plan, _OBSERVED)
    assert query.start.isoformat() == "2033-06-01T00:00:00-04:00"
    assert query.end.isoformat() == "2033-07-01T00:00:00-04:00"
    assert query.filters == {"category": "selected"} and query.group_by == ["category"]


@pytest.mark.parametrize(
    "question",
    [
        "比较2033年6月和5月的measure_a",
        "比较2033年6月3日至5日和5月3日至5日的measure_a",
        "2033年6月比5月的measure_a",
        "measure_a for 2033年6月 compared to 5月",
    ],
)
def test_two_explicit_intervals_ground_comparison_without_model_dates(calendar_definition, question):
    request = consumption.OntologyQuestion(question=question, observed_at=_OBSERVED)
    plan = consumption.QuestionPlan(metric_id="measure_a")
    consumption._ground_metric_time(calendar_definition, request, plan)
    consumption._check_metric_specificity(calendar_definition, "measure_a", plan, request)
    query = consumption._planned_metric_query(calendar_definition, "measure_a", plan, _OBSERVED)
    assert query.start.month == 6 and query.comparison.start.month == 5
    assert query.start.day == query.comparison.start.day == (3 if "3日" in question else 1)
    assert query.end.day == query.comparison.end.day == (6 if "3日" in question else 1)
    assert str(query.start.tzinfo) == str(query.comparison.start.tzinfo) == "America/New_York"


@pytest.mark.parametrize("verb", ["查询", "比较"])
def test_multiple_metrics_compute_yearless_dates_in_each_timezone(monkeypatch, calendar_definition, verb):
    captured = {}

    def evaluate(_db, *, metric_id, query, **_kwargs):
        captured[metric_id] = query
        return MetricResult(
            metric=metric_id, value=0, query=query, complete=True, asset_id="records", source_updated_at=None
        )

    monkeypatch.setattr(consumption, "evaluate_snapshot_metric", evaluate)
    result = consumption.execute_question_plan(
        None,
        definition=calendar_definition,
        tenant_id=uuid4(),
        account_id="reader",
        version_id=uuid4(),
        request=consumption.OntologyQuestion(
            question=f"{verb}十二月三十一日的measure_a和measure_b", observed_at=datetime(2033, 1, 1, 0, 30, tzinfo=UTC)
        ),
        plan=consumption.QuestionPlan(metric_ids=["measure_a", "measure_b"]),
    )
    assert result.unavailable == []
    assert captured["measure_a"].start.isoformat() == "2032-12-31T00:00:00-05:00"
    assert captured["measure_b"].start.isoformat() == "2033-12-31T00:00:00+00:00"
    assert all(query.comparison is None for query in captured.values())


def test_a_new_question_does_not_inherit_an_old_calendar_window(calendar_definition):
    request = consumption.OntologyQuestion(
        question="查询measure_a的含义",
        history=[{"role": "user", "content": "查询六月的measure_b"}],
        observed_at=_OBSERVED,
    )
    plan = consumption.QuestionPlan(
        metric_id="measure_a", metric_query=MetricQuery(start=_OBSERVED, end=_OBSERVED + timedelta(days=1))
    )
    consumption._ground_metric_time(calendar_definition, request, plan)
    assert plan.metric_query.start is plan.metric_query.end is None


def test_historical_observation_is_separate_from_a_calendar_window(calendar_definition):
    request = consumption.OntologyQuestion(question="截至2032年6月3日当时的measure_a", observed_at=_OBSERVED)
    plan = consumption.QuestionPlan(metric_id="measure_a", as_of="2032年6月3日")
    consumption._ground_metric_time(calendar_definition, request, plan)
    observed_at = consumption._question_observation_time(calendar_definition, plan, request.observed_at)
    query = consumption._planned_metric_query(calendar_definition, "measure_a", plan, observed_at)
    assert query.historical_state and query.start is query.end is None
    assert observed_at == datetime(2032, 6, 3, tzinfo=ZoneInfo("America/New_York"))


def test_literal_date_filter_is_not_a_window_even_without_a_declared_time_dimension(calendar_definition):
    calendar_definition.metrics["measure_a"].time_property = None
    request = consumption.OntologyQuestion(question="marker_at为2033年6月3日的measure_a", observed_at=_OBSERVED)
    plan = consumption.QuestionPlan(
        metric_id="measure_a", metric_query=MetricQuery(filters={"marker_at": "2033-06-03"})
    )
    consumption._ground_metric_time(calendar_definition, request, plan)
    consumption._check_metric_specificity(calendar_definition, "measure_a", plan, request)
    assert plan.metric_query.start is plan.metric_query.end is None
    assert plan.metric_query.filters == {"marker_at": "2033-06-03"}


def test_ambiguous_calendar_scope_cannot_read_an_unbounded_metric(monkeypatch, calendar_definition):
    def unexpected_read(*_args, **_kwargs):
        pytest.fail("An unresolved calendar scope must be explained before reading metric data")

    monkeypatch.setattr(consumption, "evaluate_snapshot_metric", unexpected_read)
    result = consumption.execute_question_plan(
        None,
        definition=calendar_definition,
        tenant_id=uuid4(),
        account_id="reader",
        version_id=uuid4(),
        request=consumption.OntologyQuestion(question="查询六月以来的measure_a和measure_b", observed_at=_OBSERVED),
        plan=consumption.QuestionPlan(metric_ids=["measure_a", "measure_b"]),
    )
    assert len(result.unavailable) == 2 and result.metrics == []
    assert all("时间范围尚未明确" in text for text in result.unavailable)


def test_numeric_day_quantities_do_not_request_a_calendar_window(calendar_definition):
    request = consumption.OntologyQuestion(question="统计duration少于三日的measure_a", observed_at=_OBSERVED)
    plan = consumption.QuestionPlan(
        metric_id="measure_a",
        metric_query=MetricQuery(conditions=[{"field": "duration", "operator": "lt", "values": [3]}]),
    )
    consumption._ground_metric_time(calendar_definition, request, plan)
    consumption._check_metric_specificity(calendar_definition, "measure_a", plan, request)
    assert plan.metric_query.start is plan.metric_query.end is None
    assert plan.metric_query.conditions[0].values == [3]


def test_provided_timestamp_window_is_preserved_when_both_endpoints_are_explicit(calendar_definition):
    first = datetime(2033, 6, 3, 8, 30, tzinfo=UTC)
    last = datetime(2033, 6, 5, 12, 30, tzinfo=UTC)
    request = consumption.OntologyQuestion(
        question="查询2033-06-03T08:30:00Z至2033-06-05T12:30:00Z的measure_a", observed_at=_OBSERVED
    )
    plan = consumption.QuestionPlan(metric_id="measure_a", metric_query=MetricQuery(start=first, end=last))
    consumption._ground_metric_time(calendar_definition, request, plan)
    assert plan.metric_query.start == first and plan.metric_query.end == last


def test_date_conditions_preserve_their_own_scope_without_creating_a_second_time_filter(calendar_definition):
    calendar_definition.metrics["measure_a"].time_property = None
    request = consumption.OntologyQuestion(question="marker_at早于2033年6月3日的measure_a", observed_at=_OBSERVED)
    plan = consumption.QuestionPlan(
        metric_id="measure_a",
        metric_query=MetricQuery(conditions=[{"field": "marker_at", "operator": "lt", "values": ["2033-06-03"]}]),
    )
    consumption._ground_metric_time(calendar_definition, request, plan)
    consumption._check_metric_specificity(calendar_definition, "measure_a", plan, request)
    assert plan.metric_query.start is plan.metric_query.end is None
    assert plan.metric_query.conditions[0].values == ["2033-06-03"]


def test_ambiguous_scope_discards_a_model_window_before_data_can_be_read(calendar_definition):
    request = consumption.OntologyQuestion(question="查询六月以来的measure_a", observed_at=_OBSERVED)
    plan = consumption.QuestionPlan(
        metric_id="measure_a", metric_query=MetricQuery(start=_OBSERVED, end=_OBSERVED + timedelta(days=1))
    )
    consumption._ground_metric_time(calendar_definition, request, plan)
    with pytest.raises(ValueError, match="时间范围尚未明确"):
        consumption._check_metric_specificity(calendar_definition, "measure_a", plan, request)


def test_a_literal_date_filter_does_not_erase_a_matching_explicit_metric_day(calendar_definition):
    request = consumption.OntologyQuestion(
        question="marker_at为2033年6月3日，查询2033年6月3日的measure_a", observed_at=_OBSERVED
    )
    plan = consumption.QuestionPlan(
        metric_id="measure_a", metric_query=MetricQuery(filters={"marker_at": "2033-06-03"})
    )
    consumption._ground_metric_time(calendar_definition, request, plan)
    assert plan.metric_query.start.isoformat() == "2033-06-03T00:00:00-04:00"
    assert plan.metric_query.end.isoformat() == "2033-06-04T00:00:00-04:00"
    assert plan.metric_query.filters == {"marker_at": "2033-06-03"}


def test_a_followup_date_filter_retains_the_prior_calendar_window(calendar_definition):
    request = consumption.OntologyQuestion(
        question="其中marker_at为2033年6月3日的呢？",
        history=[{"role": "user", "content": "查询六月的measure_a"}],
        observed_at=_OBSERVED,
    )
    plan = consumption.QuestionPlan(
        metric_id="measure_a", metric_query=MetricQuery(filters={"marker_at": "2033-06-03"})
    )
    consumption._ground_metric_time(calendar_definition, request, plan)
    assert plan.metric_query.start.isoformat() == "2033-06-01T00:00:00-04:00"
    assert plan.metric_query.end.isoformat() == "2033-07-01T00:00:00-04:00"
    assert plan.metric_query.filters == {"marker_at": "2033-06-03"}


def test_a_followup_date_filter_retains_both_prior_comparison_intervals(calendar_definition):
    request = consumption.OntologyQuestion(
        question="其中marker_at为2033年6月3日的呢？",
        history=[{"role": "user", "content": "比较六月和五月的measure_a"}],
        observed_at=_OBSERVED,
    )
    plan = consumption.QuestionPlan(
        metric_id="measure_a", metric_query=MetricQuery(filters={"marker_at": "2033-06-03"})
    )
    consumption._ground_metric_time(calendar_definition, request, plan)
    assert plan.metric_query.start.month == 6 and plan.metric_query.comparison.start.month == 5


def test_a_relative_calendar_window_uses_the_explicit_historical_observation(calendar_definition):
    request = consumption.OntologyQuestion(question="截至2032年6月3日查询上个月的measure_a", observed_at=_OBSERVED)
    plan = consumption.QuestionPlan(metric_id="measure_a", as_of="2032年6月3日")
    consumption._ground_metric_time(calendar_definition, request, plan)
    assert plan.metric_query.start.isoformat() == "2032-05-01T00:00:00-04:00"
    assert plan.metric_query.end.isoformat() == "2032-06-01T00:00:00-04:00"


def test_an_ambiguous_numeric_calendar_date_cannot_become_an_unbounded_query(calendar_definition):
    request = consumption.OntologyQuestion(question="measure_a in 06/03", observed_at=_OBSERVED)
    plan = consumption.QuestionPlan(metric_id="measure_a")
    consumption._ground_metric_time(calendar_definition, request, plan)
    with pytest.raises(ValueError, match="时间范围尚未明确"):
        consumption._check_metric_specificity(calendar_definition, "measure_a", plan, request)


def test_a_day_range_within_this_month_does_not_expand_to_the_entire_month(calendar_definition):
    request = consumption.OntologyQuestion(question="本月三日至五日的measure_a", observed_at=_OBSERVED)
    plan = consumption.QuestionPlan(metric_id="measure_a", metric_period="current_month")
    consumption._ground_metric_time(calendar_definition, request, plan)
    assert plan.metric_period is None
    assert plan.metric_query.start.isoformat() == "2033-07-03T00:00:00-04:00"
    assert plan.metric_query.end.isoformat() == "2033-07-06T00:00:00-04:00"
