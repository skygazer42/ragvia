"""Permission-scoped live reads from registered MySQL catalog assets."""

from contextlib import closing
from dataclasses import dataclass
from typing import Any
from uuid import UUID

import pymysql
from fastapi import HTTPException
from pymysql.cursors import Cursor
from sqlalchemy import and_, select
from sqlalchemy.orm import Session

from app.connectors.catalog import catalog_url
from app.models.connectors.configs import ConnectorConfig
from app.models.datasets.catalog import DbCatalogColumn, DbCatalogTable
from app.models.datasets.records import Dataset
from app.services.connectors.configs import build_saved_connector_run_config
from app.services.datasets.management import assert_dataset_readable, ensure_member
from app.services.tables.field_security import FlsUserContext, build_fls_column_mask_map, parse_fls_policy_from_metadata


@dataclass(frozen=True, slots=True)
class IntegerPrimaryKeyQuery:
    columns: tuple[str, ...]
    sql: str
    parameters: tuple


def _has_integer_primary_key(cursor: Cursor, table: str, columns: tuple[str, ...]) -> bool:
    # Open the table first: the transaction's metadata lock pins its definition
    # until the aggregate finishes. Catalog fingerprints alone do not prove uniqueness.
    cursor.execute(f"SELECT 1 FROM {mysql_identifier(table)} LIMIT 0")
    cursor.execute(
        "SELECT s.COLUMN_NAME, c.DATA_TYPE, c.IS_NULLABLE "
        "FROM information_schema.STATISTICS s LEFT JOIN information_schema.COLUMNS c "
        "ON c.TABLE_SCHEMA = s.TABLE_SCHEMA AND c.TABLE_NAME = s.TABLE_NAME AND c.COLUMN_NAME = s.COLUMN_NAME "
        "WHERE s.TABLE_SCHEMA = DATABASE() AND s.TABLE_NAME = %s AND s.INDEX_NAME = 'PRIMARY' "
        "ORDER BY s.SEQ_IN_INDEX",
        (table,),
    )
    rows = cursor.fetchall()
    integer_types = {"tinyint", "smallint", "mediumint", "int", "bigint"}
    return tuple(row[0] for row in rows) == columns and all(
        data_type in integer_types and nullable == "NO" for _, data_type, nullable in rows
    )


@dataclass(frozen=True)
class MysqlAsset:
    id: str
    table_name: str
    columns: set[str]
    connector: ConnectorConfig
    revision: str

    def select(
        self, sql: str, parameters: tuple = (), *, limit: int, indexed: IntegerPrimaryKeyQuery | None = None
    ) -> list[tuple[Any, ...]]:
        url = catalog_url(engine_name="mysql", config=build_saved_connector_run_config(self.connector))
        try:
            with (
                closing(pymysql.connect(**url.translate_connect_args(username="user"), **url.query)) as conn,
                conn.cursor() as cursor,
            ):
                cursor.execute("SET time_zone = '+00:00'")
                cursor.execute("START TRANSACTION READ ONLY")
                if indexed is not None and _has_integer_primary_key(cursor, self.table_name, indexed.columns):
                    sql, parameters = indexed.sql, indexed.parameters
                cursor.execute(sql, parameters)
                return list(cursor.fetchmany(limit))
        except (pymysql.OperationalError, pymysql.ProgrammingError) as exc:
            code = exc.args[0]
            if code in {1054, 1146}:
                raise HTTPException(status_code=409, detail="MySQL asset schema changed; review its binding") from exc
            raise HTTPException(status_code=503, detail="MySQL asset is unavailable") from exc


def mysql_identifier(name: str) -> str:
    delimiter = chr(96)
    return delimiter + name.replace(delimiter, delimiter * 2) + delimiter


def authorized_mysql_asset(
    db: Session,
    *,
    tenant_id: UUID,
    account_id: str,
    asset_id: str,
    expected_revision: str | None = None,
) -> MysqlAsset:
    try:
        table_id = UUID(asset_id.removeprefix("catalog:"))
    except ValueError as exc:
        raise HTTPException(status_code=422, detail="Invalid DB Catalog asset ID") from exc
    row = db.execute(
        select(DbCatalogTable.table_name, DbCatalogTable.db_name, DbCatalogTable.fingerprint, Dataset, ConnectorConfig)
        .select_from(DbCatalogTable)
        .join(Dataset, and_(Dataset.id == DbCatalogTable.dataset_id, Dataset.tenant_id == DbCatalogTable.tenant_id))
        .outerjoin(
            ConnectorConfig,
            and_(
                ConnectorConfig.id == DbCatalogTable.connector_config_id,
                ConnectorConfig.tenant_id == DbCatalogTable.tenant_id,
                ConnectorConfig.dataset_id == DbCatalogTable.dataset_id,
                ConnectorConfig.enabled.is_(True),
                ConnectorConfig.connector_id == "mysql_catalog",
            ),
        )
        .where(
            DbCatalogTable.id == table_id,
            DbCatalogTable.tenant_id == tenant_id,
            DbCatalogTable.engine == "mysql",
        )
        .execution_options(populate_existing=True)
    ).one_or_none()
    if row is None:
        raise HTTPException(status_code=404, detail="MySQL catalog asset not found")
    table_name, database, revision, dataset, connector = row
    assert_dataset_readable(db, dataset, account_id)
    if expected_revision is not None and revision != expected_revision:
        raise HTTPException(status_code=409, detail="MySQL asset schema changed; review its binding")
    if connector is None or connector.config["database"].strip() != database:
        raise HTTPException(status_code=409, detail="MySQL asset requires its current saved connector")
    columns = set(db.scalars(select(DbCatalogColumn.name).where(DbCatalogColumn.table_id == table_id)))
    policy = parse_fls_policy_from_metadata(dataset.dataset_metadata)
    if policy is not None:
        member = ensure_member(db, tenant_id, account_id)
        columns -= build_fls_column_mask_map(
            policy,
            source="db_catalog",
            columns=sorted(columns),
            ctx=FlsUserContext(account_id=account_id, role=member.role.lower()),
        ).keys()
    return MysqlAsset(asset_id, table_name, columns, connector, revision)
