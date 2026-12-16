"""Single-source identity verification must describe the same snapshot as the aggregate."""

import sqlite3
from contextlib import closing

import pytest
from fastapi import HTTPException

from app.models.identity.workspaces import TenantMember
from app.rag.kg.enterprise_ontology.metrics import MetricQuery, evaluate_snapshot_metric
from app.services.tables import store
from tests.test_enterprise_ontology_multi_assets import registered_sources as registered_sources
from tests.test_enterprise_ontology_table_indexes import _path


@pytest.fixture
def probes(monkeypatch):
    statements = []
    original = store._connect_ro

    def observe(path):
        db = original(path)
        db.set_trace_callback(lambda sql: statements.append(sql) if "HAVING COUNT" in sql else None)
        return db

    monkeypatch.setattr(store, "_connect_ro", observe)
    return statements


def test_prepared_source_avoids_repeating_identity_scan_but_never_caches_the_answer(registered_sources, probes):
    source = registered_sources
    source.freeze()
    probes.clear()
    assert source.metric().value == 30
    assert source.metric(MetricQuery(filters={"customer": "G"})).value == 30
    assert not probes
    with closing(sqlite3.connect(_path(source))) as db, db:
        db.execute("UPDATE sheet_0 SET amount=11 WHERE id='A'")
    assert source.metric().value == 31
    assert probes
    source.freeze()
    probes.clear()
    assert source.metric().value == 31
    assert not probes


@pytest.mark.parametrize(
    "sql",
    [
        "INSERT INTO sheet_0 SELECT * FROM sheet_0 WHERE id='A'",
        "UPDATE sheet_0 SET id='A' WHERE id='B'",
        "UPDATE sheet_0 SET id=NULL WHERE id='B'",
        "UPDATE sheet_0 SET id='   ' WHERE id='A'",
        "UPDATE sheet_0 SET visible_to='reader' WHERE visible_to='elsewhere'",
    ],
)
def test_changed_rows_force_revalidation_in_the_read_transaction(registered_sources, sql):
    source = registered_sources
    with closing(sqlite3.connect(_path(source))) as db, db:
        db.execute("INSERT INTO sheet_0 VALUES ('A',99,'G',35,NULL,'elsewhere')")
    source.freeze()
    assert source.metric().value == 30
    with closing(sqlite3.connect(_path(source))) as db, db:
        db.execute(sql)
    with pytest.raises(HTTPException) as failure:
        source.metric()
    assert failure.value.status_code == 409


def test_changed_identity_mapping_never_inherits_an_unrelated_check(registered_sources):
    source = registered_sources
    source.freeze()
    source.definition.bindings[0].columns["id"].values = {"A": "X", "B": "X"}
    with pytest.raises(HTTPException) as failure:
        source.metric()
    assert failure.value.status_code == 409


def test_other_reader_has_to_validate_their_own_rows(registered_sources):
    source = registered_sources
    source.db.add(TenantMember(tenant_id=source.tenant_id, user_id="owner", role="owner"))
    source.db.commit()
    with closing(sqlite3.connect(_path(source))) as db, db:
        db.executemany("INSERT INTO sheet_0 VALUES ('X',99,'G',35,NULL,'owner')", [(), ()])
    source.freeze()
    assert source.metric().value == 30
    with pytest.raises(HTTPException) as failure:
        evaluate_snapshot_metric(
            source.db,
            definition=source.definition,
            metric_id="revenue",
            query=MetricQuery(),
            tenant_id=source.tenant_id,
            account_id="owner",
        )
    assert failure.value.status_code == 409


def test_rolled_back_write_keeps_proof_and_delete_invalidates_it(registered_sources, probes):
    source = registered_sources
    source.freeze()
    probes.clear()
    with closing(sqlite3.connect(_path(source))) as db:
        db.execute("UPDATE sheet_0 SET id='A'")
        db.rollback()
        assert source.metric().value == 30
        assert not probes
        db.execute("DELETE FROM sheet_0 WHERE id='A'")
        db.commit()
    assert source.metric().value == 20
    assert probes


def test_table_replacement_must_not_reuse_previous_validation(registered_sources):
    source = registered_sources
    source.freeze()
    with closing(sqlite3.connect(_path(source))) as db, db:
        db.execute("ALTER TABLE sheet_0 RENAME TO former")
        db.execute("CREATE TABLE sheet_0 AS SELECT * FROM former UNION ALL SELECT * FROM former")
    with pytest.raises(HTTPException) as failure:
        source.metric()
    assert failure.value.status_code == 409


def test_replacing_then_revalidating_a_sheet_rebinds_invalidation(registered_sources):
    source = registered_sources
    source.freeze()
    with closing(sqlite3.connect(_path(source))) as db, db:
        db.execute("ALTER TABLE sheet_0 RENAME TO former")
        db.execute("CREATE TABLE sheet_0 AS SELECT * FROM former")
    source.freeze()
    assert source.metric().value == 30
    with closing(sqlite3.connect(_path(source))) as db, db:
        db.execute("INSERT INTO sheet_0 SELECT * FROM former")
    with pytest.raises(HTTPException) as failure:
        source.metric()
    assert failure.value.status_code == 409


def test_verification_and_sum_pin_one_wal_snapshot_during_replay(registered_sources, monkeypatch):
    source = registered_sources
    source.freeze()
    execute = store._execute_table_query
    replayed = False

    def write_then_sum(conn, **query):
        nonlocal replayed
        if not replayed and "SUM(" in query["normalized_sql"]:
            with closing(sqlite3.connect(_path(source))) as writer, writer:
                writer.execute("INSERT INTO sheet_0 SELECT * FROM sheet_0 WHERE id='B'")
            replayed = True
        return execute(conn, **query)

    monkeypatch.setattr(store, "_execute_table_query", write_then_sum)
    assert source.metric().value == 30 and replayed
    with pytest.raises(HTTPException) as failure:
        source.metric()
    assert failure.value.status_code == 409
