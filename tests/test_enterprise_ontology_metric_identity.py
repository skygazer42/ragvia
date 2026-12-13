"""Metric identity checks also protect the existing database adapters."""

import sqlite3
from contextlib import closing
from decimal import Decimal
from types import SimpleNamespace
from uuid import uuid4

import pytest
from fastapi import HTTPException

from app.rag.kg.enterprise_ontology import metrics
from app.rag.kg.enterprise_ontology.definition import OntologyDefinition
from app.rag.kg.enterprise_ontology.metrics import MetricQuery, evaluate_snapshot_metric
from tests import test_enterprise_ontology_edo as edo_tests

edo = edo_tests.edo
definition = edo_tests.definition
query = edo_tests.query


class DecimalSum:
    def __init__(self):
        self.value = Decimal(0)

    def step(self, value):
        if value is not None:
            self.value += Decimal(str(value))

    def finalize(self):
        return str(self.value)


@pytest.mark.parametrize("source_type", ["INTEGER", "DECIMAL"])
@pytest.mark.parametrize("invalid", [False, True])
def test_edo_sum_checks_identities_in_the_same_projection(edo, definition, monkeypatch, source_type, invalid):
    rows = [
        ("O-1", "30", "2026-11-01T00:00:00Z", "PENDING"),
        ("O-2", "7", "2026-11-01T00:00:00Z", "PENDING"),
    ]
    if invalid:
        rows.append(rows[1])
    rows.append(("hidden", "100", "2026-11-01T00:00:00Z", "PENDING"))
    monkeypatch.setattr(edo_tests, "ORDERS", rows)
    monkeypatch.setattr(edo_tests, "COLUMNS", edo_tests.COLUMNS | {"col_2": source_type})
    edo.columns["col_2"] = source_type
    original_connect = sqlite3.connect

    def connect(*args, **kwargs):
        connection = original_connect(*args, **kwargs)
        connection.create_aggregate("decimal_sum", 1, DecimalSum)
        return connection

    monkeypatch.setattr(edo_tests.sqlite3, "connect", connect)
    payload = definition.model_dump(mode="json", by_alias=True)
    payload["object_types"]["work_order"]["properties"]["amount"] = "number"
    payload["bindings"][0]["columns"]["amount"] = "col_2"
    payload["metrics"]["overdue"] = {"object_type": "work_order", "property": "amount", "aggregate": "sum"}
    typed = OntologyDefinition.model_validate(payload)
    if invalid:
        with pytest.raises(HTTPException) as error:
            edo_tests.metric(typed, MetricQuery())
        assert error.value.status_code == 409
    else:
        result = edo_tests.metric(typed, MetricQuery())
        assert result.complete and result.value == 37
        if source_type == "DECIMAL":
            assert isinstance(result.value, Decimal)
            edo.truncate_result = True
            incomplete = edo_tests.metric(typed, MetricQuery())
            assert not incomplete.complete and incomplete.value is None


@pytest.mark.parametrize("invalid", [None, "", "   ", "WO-01"])
def test_edo_metric_rejects_missing_or_duplicate_identity(edo, definition, query, monkeypatch, invalid):
    rows = edo_tests.ORDERS
    injected = (invalid, *rows[0][1:])
    monkeypatch.setattr(edo_tests, "ORDERS", [*rows[:-1], injected, rows[-1]])
    with pytest.raises(HTTPException) as error:
        edo_tests.metric(definition, query)
    assert error.value.status_code == 409


@pytest.fixture
def mysql_source(monkeypatch):
    with closing(sqlite3.connect(":memory:")) as connection:
        connection.execute("CREATE TABLE orders (id TEXT, amount INTEGER, customer TEXT, visible_to TEXT)")
        connection.executemany(
            "INSERT INTO orders VALUES (?, ?, 'G', ?)",
            [("A", 30, "reader"), ("B", 7, "reader"), ("B", 100, "someone-else")],
        )

        def select(sql, parameters, *, limit, indexed=None):
            assert indexed is None
            rows = connection.execute(sql.replace("%s", "?"), parameters).fetchmany(limit)
            # MySQL returns the UNION's value column as text, including ordinary aggregates.
            return [(*row[:-1], str(row[-1]) if row[-1] is not None else None) for row in rows]

        asset = SimpleNamespace(
            id="catalog:orders", table_name="orders", columns={"id", "amount", "customer", "visible_to"}, select=select
        )
        monkeypatch.setattr(metrics, "authorized_mysql_asset", lambda *_args, **_kwargs: asset)
        definition = OntologyDefinition.model_validate(
            {
                "schema_version": 1,
                "ontology": "sales",
                "object_types": {
                    "order": {
                        "key": ["id"],
                        "properties": {
                            "id": "string",
                            "amount": "number",
                            "customer": "string",
                        },
                    }
                },
                "bindings": [
                    {
                        "object_type": "order",
                        "role": "primary",
                        "asset_id": "catalog:orders",
                        "identity_columns": ["id"],
                        "row_access_column": "visible_to",
                        "columns": {"id": "id", "amount": "amount", "customer": "customer"},
                    }
                ],
                "metrics": {
                    "revenue": {
                        "object_type": "order",
                        "property": "amount",
                        "aggregate": "sum",
                        "dimensions": ["customer"],
                        "allowed_filters": ["customer"],
                    }
                },
            }
        )
        yield connection, definition


@pytest.mark.parametrize("grouped", [False, True])
@pytest.mark.parametrize("invalid", [False, True])
def test_mysql_metric_does_not_return_a_complete_inflated_sum(mysql_source, grouped, invalid):
    connection, definition = mysql_source
    if invalid:
        connection.execute("INSERT INTO orders VALUES ('B', 7, 'G', 'reader')")
    query = MetricQuery(group_by=["customer"] if grouped else [])

    def evaluate():
        return evaluate_snapshot_metric(
            None, definition=definition, metric_id="revenue", query=query, tenant_id=uuid4(), account_id="reader"
        )

    if invalid:
        with pytest.raises(HTTPException) as error:
            evaluate()
        assert error.value.status_code == 409
    else:
        result = evaluate()
        assert result.complete
        assert (result.groups[0].value if grouped else result.value) == 37


def test_mysql_mapped_integer_key_collisions_still_reject_the_metric(mysql_source):
    connection, original = mysql_source
    connection.execute("UPDATE orders SET id=CASE id WHEN 'A' THEN '1' ELSE '2' END")
    payload = original.model_dump(mode="json", by_alias=True)
    payload["object_types"]["order"]["properties"]["id"] = "integer"
    payload["bindings"][0]["columns"]["id"]["values"] = {"1": "10", "2": "10"}
    mapped = OntologyDefinition.model_validate(payload)
    with pytest.raises(HTTPException) as error:
        evaluate_snapshot_metric(
            None,
            definition=mapped,
            metric_id="revenue",
            query=MetricQuery(),
            tenant_id=uuid4(),
            account_id="reader",
        )
    assert error.value.status_code == 409
