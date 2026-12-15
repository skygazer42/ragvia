"""Read a live catalogue twice in the same session while the source changes."""

from uuid import uuid4

import pytest
from fastapi import HTTPException
from sqlalchemy import JSON, MetaData, create_engine, event
from sqlalchemy.orm import Session
from sqlalchemy.pool import StaticPool

from app.infrastructure.config import settings
from app.models.connectors.configs import ConnectorConfig
from app.models.datasets.access import DatasetPermissionEnum
from app.models.datasets.catalog import DbCatalogColumn, DbCatalogTable
from app.models.datasets.records import Dataset
from app.models.identity.workspaces import Tenant, TenantMember
from app.rag.kg.enterprise_ontology.mysql_source import authorized_mysql_asset


@pytest.fixture
def catalogue(monkeypatch):
    monkeypatch.setattr(settings, "LOCAL_DEV_TENANT_BOOTSTRAP_ENABLED", False)
    engine = create_engine("sqlite://", poolclass=StaticPool)
    metadata = MetaData()
    for model in (Tenant, TenantMember, Dataset, ConnectorConfig, DbCatalogTable, DbCatalogColumn):
        table = model.__table__.to_metadata(metadata)
        for column in table.columns:
            if column.name in {"metadata", "config", "state"}:
                column.type = JSON()
    metadata.create_all(engine)
    tenant, dataset_id = uuid4(), uuid4()
    with Session(engine, expire_on_commit=False) as db:
        dataset = Dataset(id=dataset_id, tenant_id=tenant, owner_id="owner", name="orders")
        member = TenantMember(tenant_id=tenant, user_id="reader", role="member")
        connector = ConnectorConfig(
            id=uuid4(),
            tenant_id=tenant,
            dataset_id=dataset_id,
            name="orders",
            connector_id="mysql_catalog",
            config={"database": "reporting", "host": "first.invalid"},
        )
        table = DbCatalogTable(
            id=uuid4(),
            tenant_id=tenant,
            dataset_id=dataset_id,
            engine="mysql",
            db_name="reporting",
            table_name="orders",
            connector_config_id=connector.id,
            fingerprint="v1",
            columns=[DbCatalogColumn(name="id"), DbCatalogColumn(name="amount")],
        )
        db.add_all([Tenant(id=tenant, name="tenant"), dataset, member, connector, table])
        db.commit()
        yield db, dataset, member, connector, table
    engine.dispose()


def _asset(db, table):
    return authorized_mysql_asset(
        db, tenant_id=table.tenant_id, account_id="reader", asset_id=f"catalog:{table.id}", expected_revision="v1"
    )


@pytest.mark.parametrize("change", ["access", "member", "columns", "policy", "connector", "revision", "disabled"])
def test_existing_reader_sees_committed_catalogue_changes(catalogue, change):
    db, dataset, member, connector, table = catalogue
    original = _asset(db, table)
    assert original.columns == {"id", "amount"}
    with Session(db.get_bind()) as writer:
        if change == "access":
            writer.get(Dataset, dataset.id).permission = DatasetPermissionEnum.ONLY_ME
        elif change == "member":
            writer.get(TenantMember, member.id).is_active = False
        elif change == "columns":
            writer.get(DbCatalogTable, table.id).columns = [DbCatalogColumn(name="id")]
        elif change == "policy":
            writer.get(Dataset, dataset.id).dataset_metadata = {
                "fls_policy": {
                    "version": "1",
                    "rules": [
                        {
                            "id": "amount",
                            "name": "amount",
                            "enabled": True,
                            "sources": ["db_catalog"],
                            "column_name_regex": "^amount$",
                            "allow_roles": ["admin"],
                            "allow_account_ids": [],
                        }
                    ],
                }
            }
        elif change == "connector":
            writer.get(ConnectorConfig, connector.id).config = {"database": "reporting", "host": "second.invalid"}
        elif change == "revision":
            writer.get(DbCatalogTable, table.id).fingerprint = "v2"
        else:
            writer.get(ConnectorConfig, connector.id).enabled = False
        writer.commit()
    if change == "connector":
        assert _asset(db, table).connector.config["host"] == "second.invalid"
    elif change in {"columns", "policy"}:
        assert _asset(db, table).columns == {"id"}
    else:
        with pytest.raises(HTTPException) as error:
            _asset(db, table)
        assert error.value.status_code == (403 if change in {"member", "access"} else 409)


def test_read_scope_loads_current_catalogue_in_a_bounded_number_of_round_trips(catalogue):
    db, _, _, _, table = catalogue
    db.expunge_all()
    queries = []
    engine = db.get_bind()

    def track(_conn, _cursor, sql, *_args):
        if sql.lstrip().upper().startswith("SELECT"):
            queries.append(sql)

    event.listen(engine, "before_cursor_execute", track)
    try:
        assert _asset(db, table).columns == {"id", "amount"}
    finally:
        event.remove(engine, "before_cursor_execute", track)
    assert len(queries) <= 3
