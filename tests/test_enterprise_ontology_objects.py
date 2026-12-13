"""Business identity consistency across object and relation reads."""

import sqlite3
from contextlib import closing
from datetime import UTC, datetime
from types import SimpleNamespace
from uuid import UUID

import pytest
from fastapi import HTTPException

from app.rag.kg.enterprise_ontology import objects
from app.rag.kg.enterprise_ontology.definition import OntologyDefinition

TENANT = UUID(int=1)


@pytest.fixture
def source_db(monkeypatch):
    with closing(sqlite3.connect(":memory:")) as connection:
        connection.execute("CREATE TABLE origin (id TEXT, target_id TEXT, label TEXT)")
        connection.execute("CREATE TABLE target (id TEXT, second_id TEXT, label TEXT, group_code TEXT)")
        connection.execute("CREATE TABLE bridge (origin_id TEXT, target_group)")
        connection.execute("INSERT INTO origin VALUES ('O', 'T', 'origin label')")
        available = {
            "origin": {"id", "target_id", "label"},
            "target": {"id", "second_id", "label", "group_code"},
            "bridge": {"origin_id", "target_group"},
        }

        def resolve_source(_db, *, tenant_id, account_id, asset_id, expected_revision):
            assert tenant_id == TENANT and account_id == "reader"
            return (
                SimpleNamespace(dataset_id=TENANT, updated_at=datetime.now(UTC)),
                SimpleNamespace(sql_table=asset_id, table_id=asset_id),
                available[asset_id],
            )

        def run_query(**kwargs):
            return {
                "rows": connection.execute(kwargs["sql"], kwargs["parameters"]).fetchall(),
                "truncated": False,
            }

        monkeypatch.setattr(objects, "authorized_snapshot", resolve_source)
        monkeypatch.setattr(objects, "run_table_query", run_query)
        yield connection


@pytest.fixture
def definition():
    return OntologyDefinition.model_validate({
        "schema_version": 1,
        "ontology": "identity_checks",
        "object_types": {
            "origin": {"key": ["id"], "properties": {"id": "string", "target_id": "string", "label": "string"}},
            "target": {"key": ["id"], "properties": {"id": "string", "label": "string"}},
        },
        "relations": {"linked": {"from": "origin", "to": "target", "cardinality": "many_to_one"}},
        "bindings": [
            {"object_type": "origin", "role": "primary", "asset_id": "origin", "identity_columns": ["id"],
             "columns": {"id": "id", "target_id": "target_id", "label": "label"}},
            {"object_type": "target", "role": "primary", "asset_id": "target", "identity_columns": ["id"],
             "columns": {"id": "id", "label": "label"}},
        ],
        "relation_bindings": {"linked": {"source_columns": ["target_id"], "target_columns": ["id"]}},
    })


@pytest.fixture
def grouped_definition(definition):
    payload = definition.model_dump(mode="json", by_alias=True)
    payload["object_types"]["target"]["properties"]["group_code"] = "string"
    payload["bindings"][1]["columns"]["group_code"] = "group_code"
    payload["relation_bindings"]["linked"]["target_columns"] = ["group_code"]
    return OntologyDefinition.model_validate(payload)


@pytest.fixture
def bridge_definition(grouped_definition):
    payload = grouped_definition.model_dump(mode="json", by_alias=True)
    payload["relations"]["linked"]["cardinality"] = "many_to_many"
    payload["relation_bindings"]["linked"].update(
        source_columns=["id"], bridge_asset_id="bridge",
        bridge_source_columns=["origin_id"], bridge_target_columns=["target_group"],
    )
    return OntologyDefinition.model_validate(payload)


def read_relation(definition, *, from_object="origin", key="O"):
    return objects.read_related_objects(
        None, tenant_id=TENANT, account_id="reader", definition=definition,
        relation_id="linked", from_object=from_object, key={"id": key},
    )


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("conflicting", [False, True])
def test_relation_rejects_duplicate_primary_keys_before_deduplication(source_db, definition, reverse, conflicting):
    source_db.execute("INSERT INTO target (id, label) VALUES ('T', 'first label')")
    if reverse:
        label = "conflicting label" if conflicting else "origin label"
        source_db.execute("INSERT INTO origin VALUES ('O', 'T', ?)", (label,))
    else:
        label = "conflicting label" if conflicting else "first label"
        source_db.execute("INSERT INTO target (id, label) VALUES ('T', ?)", (label,))
    with pytest.raises(HTTPException) as caught:
        read_relation(definition, from_object="target" if reverse else "origin", key="T" if reverse else "O")
    assert caught.value.status_code == 409
    assert caught.value.detail == "Business key resolves to multiple source rows"


@pytest.mark.parametrize("label", ["first label", "conflicting label"])
def test_direct_lookup_keeps_rejecting_duplicate_primary_keys(source_db, definition, label):
    source_db.executemany("INSERT INTO target (id, label) VALUES ('T', ?)", [("first label",), (label,)])
    with pytest.raises(HTTPException) as caught:
        objects.read_business_object(None, tenant_id=TENANT, account_id="reader", definition=definition,
                                     object_type="target", key={"id": "T"})
    assert caught.value.status_code == 409


def test_unique_primary_key_keeps_its_attributes_and_complete_result(source_db, definition):
    source_db.execute("INSERT INTO target (id, label) VALUES ('T', 'first label')")
    result = read_relation(definition)
    assert result.complete
    assert [row.attributes for row in result.objects] == [{"id": "T", "label": "first label"}]


@pytest.mark.parametrize("duplicate", [False, True])
def test_composite_business_key_uses_every_component(source_db, definition, duplicate):
    payload = definition.model_dump(mode="json", by_alias=True)
    payload["object_types"]["target"]["key"] = ["id", "second_id"]
    payload["object_types"]["target"]["properties"]["second_id"] = "string"
    payload["bindings"][1]["identity_columns"] = ["id", "second_id"]
    payload["bindings"][1]["columns"]["second_id"] = "second_id"
    payload["relations"]["linked"]["cardinality"] = "one_to_many"
    composite = OntologyDefinition.model_validate(payload)
    source_db.executemany("INSERT INTO target (id, second_id, label) VALUES ('T', ?, ?)",
                          [("X", "first label"), ("X" if duplicate else "Y", "second label")])
    if duplicate:
        with pytest.raises(HTTPException) as caught:
            read_relation(composite)
        assert caught.value.status_code == 409
    else:
        result = read_relation(composite)
        assert result.complete
        assert [row.key for row in result.objects] == [{"id": "T", "second_id": "X"}, {"id": "T", "second_id": "Y"}]


def test_conflicting_same_identity_across_bridge_reads_is_rejected(source_db, bridge_definition):
    source_db.executemany("INSERT INTO bridge VALUES ('O', ?)", [("X",), ("Y",)])
    source_db.executemany("INSERT INTO target (id, label, group_code) VALUES ('T', ?, ?)",
                          [("first label", "X"), ("conflicting label", "Y")])
    with pytest.raises(HTTPException) as caught:
        read_relation(bridge_definition)
    assert caught.value.status_code == 409
    assert caught.value.detail == "Business key resolves to multiple source rows"


def test_same_valid_object_reached_by_multiple_links_still_deduplicates(source_db, bridge_definition):
    source_db.executemany("INSERT INTO bridge VALUES ('O', ?)", [(1,), ("1",), ("1",)])
    source_db.execute("INSERT INTO target (id, label, group_code) VALUES ('T', 'first label', '1')")
    result = read_relation(bridge_definition)
    assert result.complete
    assert [row.attributes for row in result.objects] == [{"id": "T", "label": "first label", "group_code": "1"}]


def test_truncated_relation_keeps_its_limit_and_incomplete_status(source_db, grouped_definition):
    payload = grouped_definition.model_dump(mode="json", by_alias=True)
    payload["relations"]["linked"]["cardinality"] = "one_to_many"
    source_db.executemany("INSERT INTO target (id, label, group_code) VALUES (?, 'label', 'T')",
                          [(str(index),) for index in range(51)])
    result = read_relation(OntologyDefinition.model_validate(payload))
    assert not result.complete
    assert [row.key["id"] for row in result.objects] == [str(index) for index in range(50)]


def test_distinct_objects_still_violate_single_relation_cardinality(source_db, grouped_definition):
    source_db.executemany("INSERT INTO target (id, label, group_code) VALUES (?, 'label', 'T')", [("X",), ("Y",)])
    with pytest.raises(HTTPException) as caught:
        read_relation(grouped_definition)
    assert caught.value.status_code == 409
    assert caught.value.detail == "Related source data violates the declared cardinality"


def test_invalid_business_key_remains_an_explicit_error(source_db, grouped_definition):
    source_db.execute("INSERT INTO target (id, label, group_code) VALUES (NULL, 'label', 'T')")
    with pytest.raises(ValueError, match="Source row has an invalid business key"):
        read_relation(grouped_definition)
