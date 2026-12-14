"""The same logical values must be visible through all registered table readers."""

import pytest
from fastapi import HTTPException

from app.rag.kg.enterprise_ontology.definition import OntologyDefinition
from app.rag.kg.enterprise_ontology.metrics import MetricQuery
from app.rag.kg.enterprise_ontology.objects import find_objects_by_name, read_business_object, read_related_objects
from app.rag.kg.enterprise_ontology.queries import run_named_query
from app.services.tables.store import TableIdentityError
from tests.test_enterprise_ontology_multi_assets import registered_sources as registered_sources


def _mapped(source, mapping, kind="integer"):
    payload = source.definition.model_dump(mode="json", by_alias=True)
    order = payload["object_types"]["order"]
    order["properties"]["id"] = {"type": kind}
    order["display_property"] = "customer"
    payload["bindings"][0]["columns"]["id"]["values"] = mapping
    payload["metrics"]["revenue"]["allowed_filters"] = ["id", "customer"]
    payload["named_queries"] = {
        "lookup": {
            "label": "按业务键查询订单",
            "description": "查询该编号的订单金额",
            "objects": ["order"],
            "parameters": {"code": {"type": kind}},
            "sql": 'SELECT amount FROM "order" WHERE id = :code',
        }
    }
    source.definition = OntologyDefinition.model_validate(payload)
    return {"tenant_id": source.tenant_id, "account_id": "reader", "definition": source.definition}


@pytest.mark.parametrize(
    ("kind", "mapping", "key"),
    [
        ("integer", {"A": "01", "B": "2"}, 1),
        ("number", {"A": "1.25", "B": "2.00"}, 1.25),
        ("boolean", {"A": "false", "B": "true"}, False),
        ("string", {"A": "01", "B": "2"}, "01"),
    ],
)
@pytest.mark.parametrize("reader", ["lookup", "name", "relation", "metric", "query"])
def test_lookup_uses_the_typed_key_shown_in_the_binding_preview(registered_sources, kind, mapping, key, reader):
    source = registered_sources
    scope = _mapped(source, mapping, kind)
    preview = source.freeze()
    assert [item["id"] for item in preview.sample if item["amount"] == 10] == [key]
    if reader == "lookup":
        item = read_business_object(source.db, **scope, object_type="order", key={"id": key})
        assert item.key == {"id": key} and item.attributes["amount"] == 10
    elif reader == "name":
        items, complete = find_objects_by_name(source.db, **scope, object_type="order", name="G", filters={"id": key})
        assert complete and [item.attributes["amount"] for item in items] == [10]
    elif reader == "relation":
        related = read_related_objects(
            source.db, **scope, relation_id="same_customer", from_object="order", key={"id": key}
        )
        assert related.complete and {item.attributes["amount"] for item in related.objects} == {10, 20}
    elif reader == "metric":
        result = source.metric(MetricQuery(filters={"id": key}))
        assert result.complete and result.value == 10
    else:
        rows = run_named_query(source.db, **scope, query_id="lookup", parameters={"code": key})
        assert rows.complete and rows.rows == [[10]]


@pytest.mark.parametrize("reader", ["preview", "lookup", "metric", "query"])
def test_aliases_for_the_same_logical_key_are_duplicate_business_rows(registered_sources, reader):
    source = registered_sources
    scope = _mapped(source, {"A": "01", "B": "1"})
    if reader == "preview":
        [preview] = source.previews()
        assert "missing_or_duplicate_identity" in {issue.code for issue in preview.issues}
    elif reader == "query":
        with pytest.raises(TableIdentityError):
            run_named_query(source.db, **scope, query_id="lookup", parameters={"code": 1})
    else:
        with pytest.raises(HTTPException) as failure:
            if reader == "lookup":
                read_business_object(source.db, **scope, object_type="order", key={"id": 1})
            else:
                source.metric()
        assert failure.value.status_code == 409


@pytest.mark.parametrize("reader", ["preview", "metric", "query"])
def test_incremental_raw_key_colliding_with_a_mapped_key_is_not_counted(registered_sources, reader):
    source = registered_sources
    source.opt_in()
    scope = _mapped(source, {"A": "01", "B": "2", "C": "3"})
    source.freeze()
    source.replay(identity="1")
    if reader == "preview":
        [preview] = source.previews()
        assert "missing_or_duplicate_identity" in {issue.code for issue in preview.issues}
    elif reader == "query":
        with pytest.raises(TableIdentityError):
            run_named_query(source.db, **scope, query_id="lookup", parameters={"code": 1})
    else:
        with pytest.raises(HTTPException) as failure:
            source.metric()
        assert failure.value.status_code == 409


@pytest.mark.parametrize("reader", ["metric", "query"])
def test_incremental_key_without_an_alias_remains_queryable_in_a_mapped_column(registered_sources, reader):
    source = registered_sources
    source.opt_in()
    scope = _mapped(source, {"A": "01", "B": "2", "C": "3"})
    source.freeze()
    source.replay(identity="4")
    if reader == "query":
        result = run_named_query(source.db, **scope, query_id="lookup", parameters={"code": 4})
        assert result.complete and result.rows == [[7]]
    else:
        result = source.metric(MetricQuery(filters={"id": 4}))
        assert result.complete and result.value == 7


@pytest.mark.parametrize("identity", ["not-an-integer", "4x", " ", "0.5"])
def test_invalid_raw_identity_never_becomes_zero_after_coercion(registered_sources, identity):
    source = registered_sources
    source.opt_in()
    _mapped(source, {"A": "01", "B": "2", "C": "3"})
    source.freeze()
    source.replay(identity=identity)
    with pytest.raises(HTTPException) as failure:
        source.metric(MetricQuery(filters={"id": 0}))
    assert failure.value.status_code == 409


@pytest.mark.parametrize("identity", ["004", "4.0"])
@pytest.mark.parametrize("reader", ["object", "relation", "name"])
def test_unmapped_integer_spelling_uses_the_same_identity_for_reverse_lookups(registered_sources, identity, reader):
    source = registered_sources
    source.opt_in()
    scope = _mapped(source, {"A": "01", "B": "2", "C": "3"})
    source.replay(identity=identity)
    [preview] = source.previews()
    assert not preview.issues
    assert source.metric(MetricQuery(filters={"id": 4})).value == 7
    if reader == "object":
        item = read_business_object(source.db, **scope, object_type="order", key={"id": 4})
        assert item.key == {"id": 4}
    elif reader == "relation":
        result = read_related_objects(
            source.db, **scope, relation_id="same_customer", from_object="order", key={"id": 4}
        )
        assert {item.key["id"] for item in result.objects} == {1, 2, 3, 4}
    else:
        items, complete = find_objects_by_name(source.db, **scope, object_type="order", name="G", filters={"id": 4})
        assert complete and [item.key for item in items] == [{"id": 4}]
