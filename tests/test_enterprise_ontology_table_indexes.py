"""Live index preparation preserves registered Table Store read and write semantics."""

import hashlib
import sqlite3
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from uuid import uuid4

import pytest
from fastapi import HTTPException

from app.models.knowledge_graph.enterprise_ontology import (
    EnterpriseOntology,
    EnterpriseOntologyFunctionCandidate,
    EnterpriseOntologyVersion,
)
from app.rag.kg.enterprise_ontology.definition import OntologyDefinition
from app.rag.kg.enterprise_ontology.metrics import MetricQuery, compile_snapshot_metric
from app.rag.kg.enterprise_ontology.objects import read_business_object
from app.rag.kg.enterprise_ontology.versions import create_ontology, publish_version
from app.services.tables import store
from app.services.tables.store_paths import table_store_path
from tests.test_enterprise_ontology_multi_assets import registered_sources as registered_sources


def _path(source, index=0, *, snapshot_id=None):
    return table_store_path(
        tenant_id=source.tenant_id,
        dataset_id=source.dataset.id,
        document_id=source.documents[index].id,
        snapshot_id=snapshot_id,
    )


def _indexes(path):
    with closing(sqlite3.connect(path)) as connection:
        return connection.execute("SELECT name, sql FROM sqlite_master WHERE type='index' ORDER BY name").fetchall()


@pytest.mark.parametrize("populated", [False, True], ids=["csv-import", "populated-sheet"])
@pytest.mark.parametrize("attached", [False, True])
def test_preflight_freeze_publish_prepares_live_sources(registered_sources, populated, attached):
    source = registered_sources
    if attached:
        source.opt_in()
    if populated:
        # Match seed's existing, populated sheets, without going through the CSV writer.
        for index in range(2 if attached else 1):
            with closing(sqlite3.connect(_path(source, index))) as connection, connection:
                connection.execute("CREATE TABLE populated AS SELECT * FROM sheet_0")
                connection.execute("DROP TABLE sheet_0")
                connection.execute("ALTER TABLE populated RENAME TO sheet_0")
    assert not _indexes(_path(source))
    source.freeze()
    source.freeze()  # An unchanged preflight is idempotent.
    assert len(_indexes(_path(source))) >= 2

    engine = source.db.get_bind()
    EnterpriseOntology.__table__.create(engine)
    EnterpriseOntologyFunctionCandidate.__table__.create(engine)
    EnterpriseOntologyVersion.__table__.create(engine)
    workspace = create_ontology(source.db, source.tenant_id, source.definition, account_id="reader")
    version = publish_version(
        source.db, workspace, expected_revision=1, account_id="reader", frozen_definition=source.definition
    )
    source.definition = OntologyDefinition.model_validate(version.definition)
    assert source.metric(MetricQuery(filters={"customer": "G"})).value == (37 if attached else 30)

    for index in range(2 if attached else 1):
        indexes = _indexes(_path(source, index))
        assert 2 <= len(indexes) <= 8
        assert all("UNIQUE" not in sql for _, sql in indexes)
        sql, parameters = compile_snapshot_metric(
            source.definition, "revenue", "sheet_0", MetricQuery(filters={"customer": "G"}), account_id="reader"
        )
        with closing(sqlite3.connect(_path(source, index))) as connection:
            plan = connection.execute("EXPLAIN QUERY PLAN " + sql, parameters).fetchall()
            assert any("SEARCH" in row[3] and "COVERING INDEX" in row[3] for row in plan)


@pytest.mark.parametrize("identity", ["A", None, "", "   "])
def test_nonunique_indexes_allow_writes_and_next_query_rechecks_all_visible_keys(registered_sources, identity):
    source = registered_sources
    source.freeze()
    assert _indexes(_path(source))
    with closing(sqlite3.connect(_path(source))) as connection, connection:
        connection.execute("INSERT INTO sheet_0 VALUES (?, 90, 'outside-filter', 35, NULL, 'reader')", (identity,))
    # Integrity must be checked beyond the metric's selected group and filter.
    with pytest.raises(HTTPException) as failure:
        source.metric(MetricQuery(filters={"customer": "G"}))
    assert failure.value.status_code == 409


def test_indexed_reads_keep_row_scope_and_do_not_change_source_files(registered_sources):
    source = registered_sources
    source.opt_in()
    source.freeze()
    with closing(sqlite3.connect(_path(source, 1))) as connection, connection:
        connection.execute("INSERT INTO sheet_0 VALUES ('A', 999, 'G', 35, NULL, 'someone-else')")
    before = [_indexes(_path(source, index)) for index in range(2)]
    assert source.metric().value == 37
    result = read_business_object(
        source.db,
        tenant_id=source.tenant_id,
        account_id="reader",
        definition=source.definition,
        object_type="order",
        key={"id": "A"},
    )
    assert result.attributes["amount"] == 10
    assert [_indexes(_path(source, index)) for index in range(2)] == before


def test_failed_preflight_leaves_existing_sheet_unmodified(registered_sources):
    source = registered_sources
    with closing(sqlite3.connect(_path(source))) as connection, connection:
        connection.execute("INSERT INTO sheet_0 SELECT * FROM sheet_0 LIMIT 1")
    [preview] = source.previews()
    assert any(issue.code == "missing_or_duplicate_identity" for issue in preview.issues)
    assert not _indexes(_path(source))


def test_preparation_requires_authorization_for_every_attached_source(registered_sources):
    source = registered_sources
    source.opt_in()
    source.documents[1].access_mode = "only_me"
    source.db.commit()
    with pytest.raises(HTTPException) as failure:
        source.previews()
    assert failure.value.status_code == 403
    assert not _indexes(_path(source)) and not _indexes(_path(source, 1))


def test_index_preparation_accepts_partial_enrichment_bindings(registered_sources):
    source = registered_sources
    payload = source.definition.model_dump(mode="json", by_alias=True)
    payload["bindings"].append(
        {
            "object_type": "order",
            "role": "enrichment",
            "asset_id": source.assets[1],
            "identity_columns": ["id"],
            "columns": {"id": "id"},
        }
    )
    source.definition = OntologyDefinition.model_validate(payload)
    previews = source.previews()
    assert all(not preview.issues for preview in previews)
    assert _indexes(_path(source))


def test_read_only_execution_does_not_prepare_an_unindexed_source(registered_sources):
    source = registered_sources
    before = hashlib.sha256(_path(source).read_bytes()).hexdigest()
    assert source.metric().value == 30
    result = read_business_object(
        source.db,
        tenant_id=source.tenant_id,
        account_id="reader",
        definition=source.definition,
        object_type="order",
        key={"id": "A"},
    )
    assert result.attributes["amount"] == 10
    assert not _indexes(_path(source))
    assert hashlib.sha256(_path(source).read_bytes()).hexdigest() == before


def test_preflight_never_rewrites_an_existing_archive(registered_sources):
    source = registered_sources
    snapshot_id = uuid4()
    archive = _path(source, snapshot_id=snapshot_id)
    archive.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(_path(source))) as live, closing(sqlite3.connect(archive)) as target:
        live.backup(target)
    before = hashlib.sha256(archive.read_bytes()).hexdigest()
    source.definition.bindings[0]._snapshot_id = snapshot_id
    [preview] = source.previews()
    assert not preview.issues
    assert hashlib.sha256(archive.read_bytes()).hexdigest() == before
    assert not _indexes(_path(source))
    assert source.metric().value == 30


def test_live_index_budget_and_identifiers_are_generic(registered_sources):
    source = registered_sources
    path = _path(source)
    with closing(sqlite3.connect(path)) as connection, connection:
        # Exercise arbitrary quoted physical identifiers rather than business-specific names.
        for index in range(12):
            connection.execute(f'ALTER TABLE sheet_0 ADD COLUMN "arbitrary {index}" TEXT')
    specifications = [("visible_to", f"arbitrary {index}") for index in range(12)]
    oversized = tuple(f"arbitrary {index}" for index in range(12))
    store.prepare_table_indexes(
        tenant_id=source.tenant_id,
        dataset_id=source.dataset.id,
        table_id=source.assets[0],
        index_columns=[oversized, *specifications],
    )
    before = _indexes(path)
    assert 1 <= len(before) <= 8
    store.prepare_table_indexes(
        tenant_id=source.tenant_id,
        dataset_id=source.dataset.id,
        table_id=source.assets[0],
        index_columns=specifications[::-1],
    )
    assert _indexes(path) == before
    with closing(sqlite3.connect(path)) as connection:
        assert all(len(connection.execute(f'PRAGMA index_info("{name}")').fetchall()) <= 8 for name, _ in before)


def test_invalid_index_columns_roll_back_partial_preparation(registered_sources):
    source = registered_sources
    with pytest.raises(ValueError, match="unavailable table columns"):
        store.prepare_table_indexes(
            tenant_id=source.tenant_id,
            dataset_id=source.dataset.id,
            table_id=source.assets[0],
            index_columns=[("id",), ("absent column",)],
        )
    assert not _indexes(_path(source))
    assert source.metric().value == 30


def test_concurrent_preparation_keeps_one_shared_index_budget(registered_sources):
    source = registered_sources
    fields = ["id", "amount", "customer", "threshold", "ordered_at", "visible_to"]
    specifications = [(left, right) for left in fields for right in reversed(fields) if left != right]

    def prepare(reverse):
        store.prepare_table_indexes(
            tenant_id=source.tenant_id,
            dataset_id=source.dataset.id,
            table_id=source.assets[0],
            index_columns=list(reversed(specifications)) if reverse else specifications,
        )

    with ThreadPoolExecutor(max_workers=2) as executor:
        list(executor.map(prepare, [False, True]))
    assert len(_indexes(_path(source))) == 8
