"""Ground user predicates from declared vocabulary, independently of business identifiers."""

import pytest

from app.rag.kg.enterprise_ontology.definition import MetricDefinition, ObjectDefinition, OntologyDefinition
from app.rag.kg.enterprise_ontology.metric_language import exact_metric_query, explicit_conditions


@pytest.fixture(params=[("u19", "v37"), ("pattern_z", "signal_q")])
def vocabulary(request):
    pattern, signal = request.param
    obj = ObjectDefinition.model_validate(
        {
            "label": "样本",
            "aliases": ["记录"],
            "key": ["pk"],
            "properties": {
                "pk": "string",
                pattern: {"type": "string", "label": "表面", "aliases": ["纹理"], "enum": ["晴纹", "雾纹", "霜纹"]},
                "p28": {"type": "string", "label": "档位", "enum": ["低档", "高档"]},
                signal: {
                    "type": "number",
                    "label": "读值",
                    "aliases": ["振幅"],
                    "unit": "微伏",
                    "unit_aliases": ["uV"],
                },
                "n46": {"type": "integer", "label": "轮次", "unit": "圈"},
                "h55": {"type": "string", "label": "权限", "enum": ["封存", "开放"]},
                "m64": {"type": "string", "label": "层", "multiple": True, "enum": ["单层", "复层"]},
            },
        }
    )
    metric = MetricDefinition(
        object_type="specimen",
        property=signal,
        aggregate="sum",
        label="累计读值",
        aliases=["信号合计"],
        allowed_filters=[pattern, signal, "p28", "n46", "pk"],
        required_filters={"h55": "开放"},
    )
    return obj, metric, pattern, signal


def ground(vocabulary, *turns):
    obj, metric, _, _ = vocabulary
    return explicit_conditions(obj, set(metric.allowed_filters), list(turns), measures=[metric])


def predicates(result):
    return [(condition.field, condition.operator, condition.values) for condition in result.comparisons]


@pytest.mark.parametrize("text", ["纹理为晴纹", "纹理 晴纹", "只看晴纹的累计读值", "查询晴纹且高档的累计读值"])
def test_field_aliases_and_unlabelled_declared_values(vocabulary, text):
    result = ground(vocabulary, text)
    assert result.filters == {vocabulary[2]: "晴纹", **({"p28": "高档"} if "高档" in text else {})}


@pytest.mark.parametrize("connector", ["、", "或", "或者", "和", "与", "以及", " and ", " or ", ", ", "，以及"])
@pytest.mark.parametrize("label", ["", "纹理为"])
def test_natural_enum_lists_are_alternatives_for_one_owner(vocabulary, connector, label):
    result = ground(vocabulary, f"查询{label}晴纹{connector}雾纹的累计读值")
    assert predicates(result) == [(vocabulary[2], "in", ["晴纹", "雾纹"])]


@pytest.mark.parametrize("text", ["排除晴纹和雾纹", "不含晴纹、雾纹", "纹理不为晴纹与雾纹", "排除纹理为晴纹或雾纹"])
def test_declared_exclusions_preserve_all_values(vocabulary, text):
    result = ground(vocabulary, text)
    assert predicates(result) == [(vocabulary[2], "not_in", ["晴纹", "雾纹"])]


@pytest.mark.parametrize("prefix", ["不是", "不为", "非", "not ", "without ", "excluding "])
def test_bare_negative_values_cannot_turn_into_inclusions(vocabulary, prefix):
    assert predicates(ground(vocabulary, prefix + "晴纹")) == [(vocabulary[2], "ne", ["晴纹"])]


def test_english_exclusion_list_keeps_declared_owner(vocabulary):
    assert predicates(ground(vocabulary, "纹理 not in 晴纹 and 雾纹")) == [(vocabulary[2], "not_in", ["晴纹", "雾纹"])]


def test_values_from_different_owners_form_conjunctions(vocabulary):
    result = ground(vocabulary, "查询晴纹和高档的累计读值")
    assert result.filters == {vocabulary[2]: "晴纹", "p28": "高档"}
    with pytest.raises(ValueError):
        ground(vocabulary, "查询晴纹或高档的累计读值")


def test_bare_enum_followups_replace_only_their_owner(vocabulary):
    result = ground(vocabulary, "晴纹且高档，振幅至少2微伏", "改成雾纹，其他条件不变")
    assert result.filters == {vocabulary[2]: "雾纹", "p28": "高档"}
    assert predicates(result) == [(vocabulary[3], "ge", [2])]


def test_repeated_exclusions_and_bounds_are_not_overwritten(vocabulary):
    result = ground(vocabulary, "排除纹理为晴纹，且纹理不是霜纹，振幅>=2微伏且读值<9微伏")
    assert predicates(result) == [
        (vocabulary[2], "ne", ["晴纹"]),
        (vocabulary[2], "ne", ["霜纹"]),
        (vocabulary[3], "ge", [2]),
        (vocabulary[3], "lt", [9]),
    ]


@pytest.mark.parametrize(
    "text", ["排除晴纹和Unknown", "纹理不为晴纹与未知纹", "排除晴纹和", "排除晴纹和霜纹岩层", "排除晴纹和高档伪造"]
)
def test_unknown_or_incomplete_exclusion_values_do_not_widen_the_query(vocabulary, text):
    with pytest.raises(ValueError):
        ground(vocabulary, text)


@pytest.mark.parametrize("text", ["排除晴纹和高档", "纹理不含晴纹和高档"])
def test_exclusion_scope_across_unlabelled_owners_requires_explicit_fields(vocabulary, text):
    with pytest.raises(ValueError):
        ground(vocabulary, text)


@pytest.mark.parametrize("text", ["2 微伏 < 振幅 <= 9 微伏", "2 < 振幅且读值<=9微伏", "9微伏>=读值>2微伏"])
def test_chained_and_reversed_bounds_ground_against_property_metadata(vocabulary, text):
    result = ground(vocabulary, text)
    assert set((field, op, tuple(values)) for field, op, values in predicates(result)) == {
        (vocabulary[3], "gt", (2,)),
        (vocabulary[3], "le", (9,)),
    }


@pytest.mark.parametrize("text", ["振幅至少2uV且小于9微伏", "至少2微伏且小于9微伏"])
def test_units_can_ground_an_unlabelled_numeric_subject(vocabulary, text):
    result = ground(vocabulary, text)
    assert predicates(result) == [(vocabulary[3], "ge", [2]), (vocabulary[3], "lt", [9])]


@pytest.mark.parametrize("text", ["2到9微伏", "介于2微伏和9微伏之间", "至少2微伏且至多9微伏"])
def test_unit_bound_ranges_keep_both_endpoints(vocabulary, text):
    assert predicates(ground(vocabulary, text)) == [(vocabulary[3], "ge", [2]), (vocabulary[3], "le", [9])]


def test_numeric_followup_can_be_grounded_by_an_explicit_unit(vocabulary):
    result = ground(vocabulary, "晴纹的累计读值", "只看至少2微伏")
    assert result.filters == {vocabulary[2]: "晴纹"}
    assert predicates(result) == [(vocabulary[3], "ge", [2])]


def test_scaled_exclusion_preserves_the_source_quantity(vocabulary):
    assert predicates(ground(vocabulary, "把不到0.001万微伏的记录去掉")) == [(vocabulary[3], "ge", [10])]


@pytest.mark.parametrize("lower", ["3毫伏", "3千瓦时", "3k", "3万亿微伏", "未知"])
def test_unresolved_reversed_bound_cannot_be_dropped_from_a_chain(vocabulary, lower):
    with pytest.raises(ValueError):
        ground(vocabulary, lower + " < 振幅 <=9微伏")


def test_excluding_a_numeric_chain_cannot_turn_into_its_inclusion(vocabulary):
    with pytest.raises(ValueError):
        ground(vocabulary, "排除2微伏<振幅<=9微伏")


def test_numeric_followup_uses_only_the_unique_grounded_property(vocabulary):
    result = ground(vocabulary, "纹理晴纹，读值>=2微伏", "再加上低于9uV呢？")
    assert result.filters == {vocabulary[2]: "晴纹"}
    assert predicates(result) == [(vocabulary[3], "ge", [2]), (vocabulary[3], "lt", [9])]
    with pytest.raises(ValueError):
        ground(vocabulary, "读值>=2微伏，轮次>=3圈", "改为低于9呢？")


@pytest.mark.parametrize("quantity", ["3毫伏", "3千瓦时", "3万亿微伏", "3k", "3微伏x", "3%", "3百微伏"])
def test_unregistered_units_and_scales_do_not_authorize_partial_numbers(vocabulary, quantity):
    with pytest.raises(ValueError):
        ground(vocabulary, "读值大于" + quantity)


def test_declared_units_win_over_scale_prefixes(vocabulary):
    obj, _, _, signal = vocabulary
    obj.properties[signal].unit = "千帕"
    result = ground(vocabulary, "振幅>=2千帕且<0.003万千帕")
    assert predicates(result) == [(signal, "ge", [2]), (signal, "lt", [30])]


@pytest.mark.parametrize("allowed", [True, False])
def test_implicit_values_keep_ambiguous_owners_even_outside_metric_scope(vocabulary, allowed):
    obj, metric, pattern, _ = vocabulary
    obj.properties["h55"].enum.append("晴纹")
    if allowed:
        metric.allowed_filters.append("h55")
    with pytest.raises(ValueError):
        ground(vocabulary, "晴纹的累计读值")
    assert ground(vocabulary, "表面为晴纹").filters == {pattern: "晴纹"}


def test_unit_owner_ambiguity_is_not_removed_by_filter_permissions(vocabulary):
    obj, _, _, _ = vocabulary
    obj.properties["n46"].unit = "微伏"
    with pytest.raises(ValueError):
        ground(vocabulary, "至少2微伏")
    assert predicates(ground(vocabulary, "振幅至少2微伏")) == [(vocabulary[3], "ge", [2])]


@pytest.mark.parametrize("text", ["共同为晴纹", "共同晴纹", "共同2微伏以上"])
def test_ambiguous_aliases_remain_ambiguous_for_adjacent_values(vocabulary, text):
    obj, _, pattern, signal = vocabulary
    obj.properties[pattern].aliases.append("共同")
    obj.properties[signal].aliases.append("共同")
    with pytest.raises(ValueError):
        ground(vocabulary, text)


@pytest.mark.parametrize(
    "text", ["预算不到2微伏", "其他读数 不到2微伏", "不到2微伏的无关对象", "晴纹岩层", "岩层 晴纹"]
)
def test_unrelated_subjects_do_not_authorize_a_declared_predicate(vocabulary, text):
    result = ground(vocabulary, text)
    assert not result.filters and not result.comparisons


@pytest.mark.parametrize("text", ["封存的累计读值", "权限为封存", "单层的累计读值", "层为单层"])
def test_non_filterable_or_multiple_properties_do_not_become_a_total(vocabulary, text):
    with pytest.raises(ValueError):
        ground(vocabulary, text)


def test_enum_words_inside_metric_names_and_other_words_are_not_filters(vocabulary):
    obj, metric, _, _ = vocabulary
    obj.properties["p28"].enum.append("Mauve")
    metric.label = "雾纹累计读值"
    metric.aliases = ["晴纹信号合计"]
    for text in ("查询雾纹累计读值", "查询晴纹信号合计", "晴纹岩层", "Mauvelous", "xMauve", "Mauve_x"):
        result = ground(vocabulary, text)
        assert not result.filters and not result.comparisons
        assert text.strip() == result.remaining[0].strip()
    assert ground(vocabulary, "Mauve 的雾纹累计读值").filters == {"p28": "Mauve"}


def test_unknown_values_still_fail_and_exact_query_keeps_user_constraints(vocabulary):
    obj, metric, pattern, _ = vocabulary
    with pytest.raises(ValueError):
        ground(vocabulary, "表面为Unknown")
    definition = OntologyDefinition(
        schema_version=1,
        ontology="laboratory",
        object_types={"specimen": obj},
        bindings=[
            {
                "role": "primary",
                "object_type": "specimen",
                "asset_id": "specimen.signal",
                "identity_columns": ["pk"],
                "columns": {field: field for field, prop in obj.properties.items() if not prop.multiple},
            }
        ],
        metrics={"integral": metric},
    )
    selected = exact_metric_query(definition, ["查询晴纹的累计读值"])
    assert selected is not None
    assert selected[0] == "integral" and selected[1].filters == {pattern: "晴纹"}
    assert metric.required_filters == {"h55": "开放"}
    assert exact_metric_query(definition, ["查询晴纹的累计读值，未知限定"]) is None
