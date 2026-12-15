"""Capture immutable registered tables and resolve them for one authorized read."""

import hashlib
import sqlite3
from collections import defaultdict
from contextlib import ExitStack, closing
from datetime import UTC, datetime
from functools import lru_cache
from pathlib import Path
from uuid import UUID, uuid4

from fastapi import HTTPException
from pydantic import BaseModel, ConfigDict, field_validator
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app.models.knowledge_graph.enterprise_ontology import EnterpriseOntologyDataSnapshot, EnterpriseOntologyVersion
from app.rag.kg.enterprise_ontology.definition import ObjectBinding, OntologyDefinition
from app.rag.kg.enterprise_ontology.snapshots import (
    authorized_snapshot,
    authorized_snapshot_set,
    identity_check_sql,
    snapshot_query_sources,
    snapshot_schema_revision,
)
from app.services.tables.store import run_table_query
from app.services.tables.store_paths import (
    parse_table_id,
    quote_sqlite_ident,
    sql_table_name_for_sheet,
    table_store_path,
)


class SnapshotInfo(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    id: UUID
    version_id: UUID
    label: str
    observed_at: datetime
    captured_at: datetime
    table_count: int

    @field_validator("captured_at", "observed_at")
    @classmethod
    def utc_time(cls, value: datetime) -> datetime:
        return value.replace(tzinfo=UTC) if value.tzinfo is None else value.astimezone(UTC)


def list_data_snapshots(
    db: Session, tenant_id: UUID, version_id: UUID, *, at: datetime | None = None
) -> list[SnapshotInfo]:
    model = EnterpriseOntologyDataSnapshot
    statement = select(
        model.id, model.version_id, model.label, model.observed_at, model.captured_at, model.table_count
    ).where(model.tenant_id == tenant_id, model.version_id == version_id)
    if at is not None:
        statement = statement.where(model.observed_at <= at.astimezone(UTC))
    return [
        SnapshotInfo.model_validate(row) for row in db.execute(statement.order_by(model.observed_at.desc()).limit(100))
    ]


def snapshot_observation_time(db: Session, tenant_id: UUID, version_id: UUID, snapshot_id: UUID) -> datetime:
    """Anchor relative dates before planning. Source permissions are resolved again at execution."""
    model = EnterpriseOntologyDataSnapshot
    instant = db.scalar(
        select(model.observed_at).where(
            model.tenant_id == tenant_id, model.version_id == version_id, model.id == snapshot_id
        )
    )
    if instant is None:
        raise HTTPException(404, "该运行版本中没有这份数据快照。")
    return SnapshotInfo.utc_time(instant)


def _sources(db: Session, tenant_id: UUID, account_id: str, definition: OntologyDefinition):
    sources = {}
    for binding in definition.bindings:
        if binding.role == "document_evidence":
            continue
        if binding.edo_binding is not None or binding.asset_id.startswith("catalog:"):
            raise HTTPException(422, "此版本含在线数据源，请先将历史台账登记为表格资产。")
        document, table, columns, _ = authorized_snapshot_set(
            db, tenant_id=tenant_id, account_id=account_id, binding=binding
        )
        if table.truncated:
            raise HTTPException(409, "数据源未完整导入，无法保存完整快照。")
        if not set(binding.identity_columns) <= columns or (
            binding.row_access_column and binding.row_access_column not in columns
        ):
            raise HTTPException(403, "当前账号无法读取快照所需的身份列。")
        for asset_id in (binding.asset_id, *binding.additional_asset_ids):
            sources[asset_id] = (document.dataset_id, snapshot_schema_revision(table))
    for relation in definition.relation_bindings.values():
        if relation.bridge_asset_id:
            doc, table, _ = authorized_snapshot(
                db, tenant_id=tenant_id, account_id=account_id, asset_id=relation.bridge_asset_id
            )
            if table.truncated:
                raise HTTPException(409, "关系表未完整导入。")
            sources[relation.bridge_asset_id] = (doc.dataset_id, snapshot_schema_revision(table))
    if not sources:
        raise HTTPException(422, "请先绑定已登记的表格资产并发布版本。")
    return {asset: {"dataset": str(dataset), "schema": schema} for asset, (dataset, schema) in sources.items()}


def _paths(tenant_id: UUID, snapshot_id: UUID, sources: dict) -> dict[Path, Path]:
    files = {}
    for asset_id, item in sources.items():
        parsed = parse_table_id(asset_id)
        if parsed is None:
            raise HTTPException(409, "不可识别的快照来源。")
        dataset_id = UUID(item["dataset"])
        live = table_store_path(tenant_id=tenant_id, dataset_id=dataset_id, document_id=parsed.document_id)
        files[live] = table_store_path(
            tenant_id=tenant_id, dataset_id=dataset_id, document_id=parsed.document_id, snapshot_id=snapshot_id
        )
    return files


@lru_cache(maxsize=128)
def _digest(path: Path, stat_key: tuple[int, ...]) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _file_digest(path: Path) -> str:
    stat = path.stat()
    return _digest(path, (stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns))


def _snapshot_indexes(definition: OntologyDefinition) -> dict[UUID, dict[str, list[tuple[str, ...]]]]:
    metrics = defaultdict(list)
    for metric in definition.metrics.values():
        metrics[metric.object_type].append(metric)
    indexes = defaultdict(dict)
    for binding in definition.bindings:
        if binding.role != "primary":
            continue
        scope = [binding.row_access_column] if binding.row_access_column else []
        keys = [tuple([*scope, *binding.identity_columns])]
        for metric in metrics[binding.object_type]:
            fields = [*metric.required_filters, *metric.allowed_filters]
            if metric.time_property:
                fields.append(metric.time_property)
            if not fields:
                continue
            fields.append(metric.property)
            columns = tuple(dict.fromkeys([*scope, *(binding.columns[name].column for name in fields)]))
            # Keep archive growth bounded when an object declares many different metrics.
            if columns not in keys and len(columns) <= 8:
                keys.append(columns)
            if len(keys) == 3:
                break
        for asset in (binding.asset_id, *binding.additional_asset_ids):
            parsed = parse_table_id(asset)
            table = sql_table_name_for_sheet(parsed.sheet_index)
            table_keys = indexes[parsed.document_id].setdefault(table, [])
            table_keys.extend(key for key in keys if key not in table_keys)
    return indexes


def _copy_tables(files: dict[Path, Path], definition: OntologyDefinition, cleanup: ExitStack) -> dict[str, str]:
    # Hold read transactions on every workbook before copying the first one.
    with ExitStack() as stack:
        pending = []
        for live, archive in files.items():
            source = stack.enter_context(closing(sqlite3.connect(live.resolve().as_uri() + "?mode=ro", uri=True)))
            source.execute("BEGIN")
            source.execute("SELECT rootpage FROM sqlite_master LIMIT 1").fetchone()
            pending.append((source, archive))
        for source, archive in pending:
            archive.touch(exist_ok=False)
            cleanup.callback(archive.unlink, missing_ok=True)
            with closing(sqlite3.connect(archive)) as target:
                source.backup(target)
                target.execute("PRAGMA journal_mode=DELETE")
    indexes = _snapshot_indexes(definition)
    for live, archive in files.items():
        with closing(sqlite3.connect(archive)) as target, target:
            for table, keys in indexes.get(UUID(live.stem), {}).items():
                for i, key in enumerate(keys[:3]):
                    columns = ", ".join(quote_sqlite_ident(column) for column in key)
                    name = quote_sqlite_ident(f"history_{table}_{i}")
                    target.execute(f"CREATE INDEX {name} ON {quote_sqlite_ident(table)} ({columns})")
    return {p.name: _file_digest(p) for p in files.values()}


def _verify_identities(
    db: Session, tenant_id: UUID, account_id: str, definition: OntologyDefinition, snapshot_id: UUID
) -> None:
    for binding in definition.bindings:
        if binding.role != "primary":
            continue
        doc, table, allowed, _ = authorized_snapshot_set(
            db, tenant_id=tenant_id, account_id=account_id, binding=binding
        )
        sql, params = identity_check_sql(
            binding, table.sql_table, account_id, object_definition=definition.object_types[binding.object_type]
        )
        check = run_table_query(
            tenant_id=tenant_id,
            dataset_id=doc.dataset_id,
            table_id=binding.asset_id,
            snapshot_id=snapshot_id,
            sql=sql,
            parameters=params,
            max_rows=1,
            max_cols=1,
            max_bytes=4096,
            **snapshot_query_sources(binding, allowed),
        )
        if check["rows"] or check["truncated"]:
            raise HTTPException(409, "快照中存在缺失或重复的业务主键，请先预检绑定。")


def capture_data_snapshot(
    db: Session,
    *,
    tenant_id: UUID,
    account_id: str,
    version: EnterpriseOntologyVersion,
    label: str,
    request_id: UUID,
    observed_at: datetime | None,
) -> SnapshotInfo:
    model = EnterpriseOntologyDataSnapshot
    version_id = version.id
    db.execute(select(EnterpriseOntologyVersion.id).where(EnterpriseOntologyVersion.id == version_id).with_for_update())
    existing = db.scalar(
        select(model).where(
            model.tenant_id == tenant_id, model.version_id == version_id, model.request_id == request_id
        )
    )
    if existing is not None:
        info = SnapshotInfo.model_validate(existing)
        if (
            existing.created_by != account_id
            or info.label != label
            or (info.observed_at if existing.manifest["explicit_time"] else None) != observed_at
        ):
            raise HTTPException(409, "同一请求已用于其他快照。")
        return info
    definition = OntologyDefinition.model_validate(version.definition)
    sources = _sources(db, tenant_id, account_id, definition)
    now = datetime.now(UTC)
    instant = observed_at.astimezone(UTC) if observed_at is not None else now
    if instant > now:
        raise HTTPException(422, "业务时间不能晚于当前时间。")
    identifier = uuid4()
    files = _paths(tenant_id, identifier, sources)
    with ExitStack() as cleanup:
        try:
            digests = _copy_tables(files, definition, cleanup)
            _verify_identities(db, tenant_id, account_id, definition, identifier)
            row = model(
                id=identifier,
                version_id=version_id,
                tenant_id=tenant_id,
                request_id=request_id,
                created_by=account_id,
                label=label,
                observed_at=instant,
                captured_at=now,
                table_count=len(sources),
                manifest={"sources": sources, "files": digests, "explicit_time": observed_at is not None},
            )
            db.add(row)
            db.flush()
            info = SnapshotInfo.model_validate(row)
            db.commit()
        except IntegrityError as exc:
            db.rollback()
            raise HTTPException(409, "该版本在此业务时间已有快照。") from exc
        except (sqlite3.Error, OSError) as exc:
            raise HTTPException(409, "无法完整保存快照，请检查来源表和存储空间。") from exc
        cleanup.pop_all()
    return info


def resolve_data_snapshot(
    db: Session,
    *,
    tenant_id: UUID,
    account_id: str,
    version_id: UUID,
    definition: OntologyDefinition,
    snapshot_id: UUID,
) -> tuple[OntologyDefinition, SnapshotInfo]:
    model = EnterpriseOntologyDataSnapshot
    row = db.scalar(
        select(model).where(model.id == snapshot_id, model.tenant_id == tenant_id, model.version_id == version_id)
    )
    if row is None:
        raise HTTPException(404, "该运行版本中没有这份数据快照。")
    sources = _sources(db, tenant_id, account_id, definition)
    if sources != row.manifest["sources"]:
        raise HTTPException(409, "快照来源或表结构已变化，请复核绑定。")
    try:
        files = _paths(tenant_id, snapshot_id, sources)
        if any(_file_digest(path) != row.manifest["files"][path.name] for path in files.values()):
            raise HTTPException(409, "快照文件已变化，无法核验。")
    except OSError as exc:
        raise HTTPException(409, "快照文件不可用，请检查历史存储。") from exc
    info = SnapshotInfo.model_validate(row)
    bindings = []
    for original in definition.bindings:
        binding: ObjectBinding = original.model_copy(update={"snapshot_observed_at": info.observed_at})
        binding._snapshot_id = snapshot_id
        if row.created_by == account_id and binding.role == "primary":
            binding._identity_checked_for = (tenant_id, account_id)
        bindings.append(binding)
    return definition.model_copy(update={"bindings": bindings}), info
