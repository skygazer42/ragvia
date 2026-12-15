"""Registered, authorized Table Store files share one ontology row set."""

import json
import sqlite3
from copy import deepcopy
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from uuid import UUID, uuid4

import pytest
from fastapi import HTTPException
from pydantic import ValidationError
from sqlalchemy import JSON, MetaData, create_engine
from sqlalchemy.orm import Session
from sqlalchemy.pool import StaticPool

import app.models.registry  # noqa: F401
from app.infrastructure.config import settings
from app.models.datasets.access import DatasetGroupPermission, DatasetPermission
from app.models.datasets.records import Dataset
from app.models.documents.access import DocumentGroupPermission, DocumentPermission
from app.models.documents.records import Document
from app.models.identity.workspaces import Tenant, TenantGroup, TenantGroupMember, TenantMember
from app.rag.kg.enterprise_ontology.behaviors import RuleRequest, read_rule, run_function
from app.rag.kg.enterprise_ontology.definition import ObjectBinding, OntologyDefinition
from app.rag.kg.enterprise_ontology.metrics import MetricQuery, evaluate_snapshot_metric
from app.rag.kg.enterprise_ontology.objects import read_business_object, read_related_objects
from app.rag.kg.enterprise_ontology.snapshots import preview_bindings
from app.services.tables import store
from app.services.tables.store import import_table_document, run_table_query
from app.services.tables.store_paths import table_store_path


@dataclass
class RegisteredSources:
    db: Session
    dataset: Dataset
    documents: list[Document]
    assets: list[str]
    definition: OntologyDefinition

    @property
    def tenant_id(self) -> UUID:
        return self.dataset.tenant_id

    def metric(self, query: MetricQuery | None = None):
        return evaluate_snapshot_metric(
            self.db,
            tenant_id=self.tenant_id,
            account_id="reader",
            definition=self.definition,
            metric_id="revenue",
            query=MetricQuery() if query is None else query,
        )

    def opt_in(self):
        payload = self.definition.model_dump(mode="json", by_alias=True)
        payload["bindings"][0]["additional_asset_ids"] = [self.assets[1]]
        self.definition = OntologyDefinition.model_validate(payload)

    def previews(self):
        return preview_bindings(
            self.db,
            tenant_id=self.tenant_id,
            account_id="reader",
            definition=self.definition,
        )

    def freeze(self):
        [preview] = self.previews()
        assert not preview.issues
        self.definition.bindings[0].asset_revision = preview.asset_revision
        return preview

    def replay(self, *, identity="C"):
        path = table_store_path(
            tenant_id=self.tenant_id,
            dataset_id=self.dataset.id,
            document_id=self.documents[1].id,
        )
        with sqlite3.connect(path) as connection:
            connection.execute(
                "INSERT INTO sheet_0 VALUES (?, 7, 'G', 35, '2026-11-03T00:00:00Z', 'reader')", (identity,)
            )


@pytest.fixture
def registered_sources(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "TABLE_STORE_DIR", str(tmp_path / "store"))
    monkeypatch.setattr(settings, "LOCAL_DEV_TENANT_BOOTSTRAP_ENABLED", False)
    engine = create_engine("sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool)
    metadata = MetaData()
    for model in (Dataset, Document):
        model.__table__.to_metadata(metadata).c["metadata"].type = JSON()
    for model in (
        Tenant,
        TenantMember,
        TenantGroup,
        TenantGroupMember,
        DatasetPermission,
        DatasetGroupPermission,
        DocumentPermission,
        DocumentGroupPermission,
    ):
        model.__table__.to_metadata(metadata)
    metadata.create_all(engine)
    with Session(engine, expire_on_commit=False) as db:
        tenant_id = uuid4()
        dataset = Dataset(tenant_id=tenant_id, owner_id="owner", name="orders")
        db.add_all(
            [
                Tenant(id=tenant_id, name="tables"),
                dataset,
                TenantMember(tenant_id=tenant_id, user_id="reader", role="member"),
            ]
        )
        db.flush()
        documents = []
        assets = []
        rows = [
            "A,10,G,35,2026-11-01T00:00:00Z,reader\nB,20,G,35,2026-11-02T00:00:00Z,reader\n",
            "C,7,G,35,2026-11-03T00:00:00Z,reader\n",
        ]
        for index, content in enumerate(rows):
            path = tmp_path / f"orders-{index}.csv"
            path.write_text("id,amount,customer,threshold,ordered_at,visible_to\n" + content, encoding="utf-8")
            document = Document(
                tenant_id=tenant_id,
                dataset_id=dataset.id,
                filename=path.name,
                file_type="csv",
                file_path=str(path),
                file_size=path.stat().st_size,
                status="completed",
                owner_id="owner",
                access_mode="inherit",
            )
            db.add(document)
            db.flush()
            tables = import_table_document(
                tenant_id=tenant_id,
                dataset_id=dataset.id,
                document_id=document.id,
                file_path=path,
                max_rows=100,
                max_cols=20,
                sample_rows=8,
            )
            document.doc_metadata = {
                "table_store": {"tables": [json.loads(json.dumps(asdict(table), default=str)) for table in tables]}
            }
            documents.append(document)
            assets.append(tables[0].table_id)
        db.commit()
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
                            "threshold": "number",
                            "ordered_at": "datetime",
                        },
                    }
                },
                "bindings": [
                    {
                        "object_type": "order",
                        "role": "primary",
                        "asset_id": assets[0],
                        "identity_columns": ["id"],
                        "row_access_column": "visible_to",
                        "columns": {name: name for name in ["id", "amount", "customer", "threshold", "ordered_at"]},
                    }
                ],
                "relations": {"same_customer": {"from": "order", "to": "order", "cardinality": "many_to_many"}},
                "relation_bindings": {
                    "same_customer": {"source_columns": ["customer"], "target_columns": ["customer"]}
                },
                "metrics": {
                    "revenue": {
                        "object_type": "order",
                        "property": "amount",
                        "aggregate": "sum",
                        "allowed_filters": ["customer"],
                        "dimensions": ["customer"],
                        "time_property": "ordered_at",
                    }
                },
                "functions": {"total_revenue": {"metric": "revenue"}},
                "rules": {
                    "over_limit": {
                        "object_type": "order",
                        "conditions": [
                            {
                                "property": "threshold",
                                "operator": "lt",
                                "operand": "function",
                                "function": "total_revenue",
                                "function_filters": {"customer": "customer"},
                            },
                        ],
                    }
                },
            }
        )
        yield RegisteredSources(db, dataset, documents, assets, definition)
    engine.dispose()


def test_second_file_requires_opt_in_and_every_runtime_uses_the_same_rows(registered_sources):
    source = registered_sources
    assert source.metric().complete and source.metric().value == 30
    original = source.definition.model_dump(mode="json", by_alias=True)
    assert "additional_asset_ids" not in original["bindings"][0]
    source.opt_in()
    preview = source.freeze()
    assert preview.row_count is None  # The binding has an account-specific row policy.
    result = source.metric()
    assert result.complete and result.value == 37
    grouped = source.metric(MetricQuery(filters={"customer": "G"}, group_by=["customer"]))
    assert grouped.complete and [(group.dimensions, group.value) for group in grouped.groups] == [
        ({"customer": "G"}, 37)
    ]
    window = source.metric(MetricQuery(start=datetime(2026, 11, 3, tzinfo=UTC), end=datetime(2026, 11, 4, tzinfo=UTC)))
    assert window.complete and window.value == 7
    obj = read_business_object(
        source.db,
        tenant_id=source.tenant_id,
        account_id="reader",
        definition=source.definition,
        object_type="order",
        key={"id": "C"},
    )
    assert obj.attributes["amount"] == 7
    related = read_related_objects(
        source.db,
        tenant_id=source.tenant_id,
        account_id="reader",
        definition=source.definition,
        relation_id="same_customer",
        from_object="order",
        key={"id": "C"},
    )
    assert related.complete and {obj.key["id"] for obj in related.objects} == {"A", "B", "C"}
    function = run_function(
        source.db,
        tenant_id=source.tenant_id,
        account_id="reader",
        version_id=uuid4(),
        definition=source.definition,
        function_id="total_revenue",
        request=MetricQuery(),
    )
    assert function.result.complete and function.result.value == 37
    rule = read_rule(
        source.db,
        tenant_id=source.tenant_id,
        account_id="reader",
        version_id=uuid4(),
        definition=source.definition,
        rule_id="over_limit",
        request=RuleRequest(key={"id": "C"}),
    )
    assert rule.outcome == "true" and rule.functions[0].value == 37


@pytest.mark.parametrize("identity", ["C", None, "", "   "])
@pytest.mark.parametrize("grouped", [False, True])
def test_changed_data_cannot_turn_37_into_a_complete_44(registered_sources, identity, grouped):
    source = registered_sources
    source.opt_in()
    source.freeze()
    source.replay(identity=identity)
    [preview] = source.previews()
    assert "missing_or_duplicate_identity" in {issue.code for issue in preview.issues}
    with pytest.raises(HTTPException) as error:
        source.metric(MetricQuery(group_by=["customer"] if grouped else []))
    assert error.value.status_code == 409
    if identity == "C":
        with pytest.raises(HTTPException) as duplicate:
            read_business_object(
                source.db,
                tenant_id=source.tenant_id,
                account_id="reader",
                definition=source.definition,
                object_type="order",
                key={"id": "C"},
            )
        assert duplicate.value.status_code == 409


def test_single_source_sum_also_rejects_replayed_identity(registered_sources):
    source = registered_sources
    path = table_store_path(
        tenant_id=source.tenant_id, dataset_id=source.dataset.id, document_id=source.documents[0].id
    )
    with sqlite3.connect(path) as connection:
        connection.execute("INSERT INTO sheet_0 SELECT * FROM sheet_0 WHERE id = 'A'")
    with pytest.raises(HTTPException) as error:
        source.metric()
    assert error.value.status_code == 409


def test_each_additional_document_must_be_readable(registered_sources):
    source = registered_sources
    source.documents[1].access_mode = "only_me"
    source.db.commit()
    source.opt_in()
    with pytest.raises(HTTPException) as error:
        source.metric()
    assert error.value.status_code == 403


@pytest.mark.parametrize("source_index", [0, 1])
@pytest.mark.parametrize("state", ["disabled_at", "archived_at", "draft"])
def test_a_frozen_binding_stops_using_inactive_sources(registered_sources, source_index, state):
    source = registered_sources
    source.opt_in()
    source.freeze()
    assert source.metric().value == 37
    document = source.documents[source_index]
    if state == "draft":
        document.publication_status = "draft"
    else:
        setattr(document, state, datetime.now(UTC))
    source.db.commit()
    with pytest.raises(HTTPException) as error:
        source.metric()
    assert error.value.status_code == 404
    if state == "draft":
        document.publication_status = "published"
    else:
        setattr(document, state, None)
    source.db.commit()
    assert source.metric().value == 37


def test_additional_assets_cannot_cross_datasets(registered_sources):
    source = registered_sources
    other = Dataset(tenant_id=source.tenant_id, name="other", owner_id="owner")
    source.db.add(other)
    source.db.flush()
    source.documents[1].dataset_id = other.id
    source.db.commit()
    source.opt_in()
    with pytest.raises(HTTPException, match="same dataset"):
        source.metric()


def test_fls_blocks_required_metric_columns_across_all_sources(registered_sources):
    source = registered_sources
    source.dataset.dataset_metadata = {
        "fls_policy": {
            "version": "1",
            "rules": [
                {
                    "id": "amount",
                    "name": "amount",
                    "enabled": True,
                    "sources": ["table_store"],
                    "column_name_regex": "^amount$",
                    "allow_roles": ["admin"],
                    "allow_account_ids": [],
                }
            ],
        }
    }
    source.db.commit()
    source.opt_in()
    [preview] = source.previews()
    assert any(issue.code == "unavailable_column" and issue.field == "amount" for issue in preview.issues)
    with pytest.raises(PermissionError):
        source.metric()


def test_row_scope_applies_to_every_source_before_identity_check(registered_sources):
    source = registered_sources
    source.opt_in()
    source.replay(identity="C")
    path = table_store_path(
        tenant_id=source.tenant_id, dataset_id=source.dataset.id, document_id=source.documents[1].id
    )
    with sqlite3.connect(path) as connection:
        connection.execute("UPDATE sheet_0 SET visible_to = 'someone-else'")
    source.freeze()
    assert source.metric().value == 30 and source.metric().complete


def test_combined_revision_tracks_source_membership_and_schema(registered_sources):
    source = registered_sources
    [single] = source.previews()
    source.opt_in()
    multi = source.freeze()
    assert multi.asset_revision != single.asset_revision
    source.definition.bindings[0].additional_asset_ids = []
    with pytest.raises(HTTPException) as error:
        source.metric()
    assert error.value.status_code == 409


def test_union_cannot_read_unregistered_physical_tables(registered_sources):
    source = registered_sources
    with pytest.raises(ValueError, match="table_reference_not_allowed"):
        run_table_query(
            tenant_id=source.tenant_id,
            dataset_id=source.dataset.id,
            table_id=source.assets[0],
            additional_table_ids=[source.assets[1]],
            source_columns=["id", "amount"],
            sql="SELECT * FROM bound_1.sheet_0",
            max_rows=10,
            max_cols=10,
            max_bytes=4096,
        )


def test_second_workbook_sheet_requires_the_same_explicit_opt_in(registered_sources, tmp_path):
    import pandas as pd

    source = registered_sources
    workbook = tmp_path / "both-sheets.xlsx"
    with pd.ExcelWriter(workbook) as writer:
        for index, document in enumerate(source.documents):
            pd.read_csv(document.file_path).to_excel(writer, sheet_name=f"orders-{index}", index=False)
    document = source.documents[0]
    tables = import_table_document(
        tenant_id=source.tenant_id,
        dataset_id=source.dataset.id,
        document_id=document.id,
        file_path=workbook,
        max_rows=100,
        max_cols=20,
        sample_rows=8,
    )
    document.doc_metadata = {
        "table_store": {"tables": [json.loads(json.dumps(asdict(table), default=str)) for table in tables]}
    }
    source.db.commit()
    source.assets[1] = tables[1].table_id
    assert source.metric().value == 30
    source.opt_in()
    source.freeze()
    result = source.metric()
    assert result.complete and result.value == 37


@pytest.mark.parametrize("frozen", [False, True])
def test_additional_source_types_and_shape_are_verified(registered_sources, frozen):
    source = registered_sources
    source.opt_in()
    if frozen:
        source.freeze()
    metadata = deepcopy(source.documents[1].doc_metadata)
    metadata["table_store"]["tables"][0]["columns"][1]["dtype"] = "object"
    source.documents[1].doc_metadata = metadata
    source.db.commit()
    with pytest.raises(HTTPException) as error:
        source.metric()
    assert error.value.status_code == (409 if frozen else 422)


def test_additional_source_cannot_cross_tenants(registered_sources):
    source = registered_sources
    source.documents[1].tenant_id = uuid4()
    source.db.commit()
    source.opt_in()
    with pytest.raises(HTTPException) as error:
        source.metric()
    assert error.value.status_code == 404


def test_identity_guard_checks_the_whole_row_scope_even_for_an_empty_metric_group(registered_sources):
    source = registered_sources
    source.opt_in()
    source.freeze()
    source.replay()
    with pytest.raises(HTTPException) as error:
        source.metric(MetricQuery(filters={"customer": "missing"}, group_by=["customer"]))
    assert error.value.status_code == 409


def test_mapped_business_keys_cannot_collapse_distinct_raw_identities(registered_sources):
    source = registered_sources
    source.definition.bindings[0].columns["id"].values = {"A": "same", "B": "same"}
    [preview] = source.previews()
    assert "missing_or_duplicate_identity" in {issue.code for issue in preview.issues}
    with pytest.raises(HTTPException) as error:
        source.metric()
    assert error.value.status_code == 409


def test_identity_probe_and_sum_share_the_same_sqlite_snapshot(registered_sources, monkeypatch):
    source = registered_sources
    source.opt_in()
    source.freeze()
    execute = store._execute_table_query
    mutated = False

    def execute_with_concurrent_replay(connection, **kwargs):
        nonlocal mutated
        result = execute(connection, **kwargs)
        if not mutated and 'AS "identities"' in kwargs["normalized_sql"]:
            mutated = True
            source.replay()
        return result

    monkeypatch.setattr(store, "_execute_table_query", execute_with_concurrent_replay)
    result = source.metric()
    assert mutated and result.complete and result.value == 37
    with pytest.raises(HTTPException) as error:
        source.metric()
    assert error.value.status_code == 409


@pytest.mark.parametrize(
    "changes",
    [
        {"role": "enrichment"},
        {"role": "document_evidence"},
        {"asset_id": "catalog:table"},
        {"additional_asset_ids": ["primary"]},
        {"additional_asset_ids": ["extra", "extra"]},
    ],
)
def test_additional_asset_contract_is_explicit_and_primary_only(changes):
    payload = {"object_type": "order", "role": "primary", "asset_id": "primary", "additional_asset_ids": ["extra"]}
    with pytest.raises(ValidationError):
        ObjectBinding.model_validate(payload | changes)
