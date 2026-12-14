"""Resumable document preparation. Only the final transaction changes the active version."""

import asyncio
import logging
from contextlib import aclosing
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from uuid import UUID, uuid4

from fastapi import HTTPException
from sqlalchemy import Engine, select
from sqlalchemy.orm import Session, load_only

from app.infrastructure.security.roles import UserRoles
from app.models.datasets.records import Dataset
from app.models.knowledge_graph.enterprise_ontology import (
    EnterpriseOntology,
    EnterpriseOntologyBindingJob,
    EnterpriseOntologyDataset,
    EnterpriseOntologyVersion,
)
from app.rag.kg.enterprise_ontology.activation import switch_dataset_version
from app.rag.kg.enterprise_ontology.definition import OntologyDefinition
from app.rag.kg.enterprise_ontology.documents import (
    PendingPipeline,
    load_document_chunks,
    pending_dataset_pipelines,
    save_binding_evidence,
)
from app.rag.kg.enterprise_ontology.preview import preview_ontology_extraction
from app.rag.llm.factory import create_llm_client
from app.services.datasets.management import assert_dataset_writable, ensure_member, get_dataset

logger = logging.getLogger(__name__)
_LEASE = timedelta(minutes=15)


@dataclass(frozen=True, slots=True)
class BindingTarget:
    tenant_id: UUID
    account_id: str
    ontology_id: UUID
    version_id: UUID
    dataset_id: UUID


def require_editor(db: Session, tenant_id: UUID, account_id: str, *, publish: bool = False) -> None:
    member = ensure_member(db, tenant_id, account_id)
    roles = UserRoles.ADMIN_ROLES if publish else UserRoles.EDIT_ROLES
    if member.role.lower() not in roles:
        raise HTTPException(status_code=403, detail="No ontology management permission")


def _dataset(db: Session, target: BindingTarget, *, lock: bool = False) -> Dataset:
    require_editor(db, target.tenant_id, target.account_id, publish=True)
    if lock:
        db.execute(
            select(Dataset.id)
            .where(Dataset.tenant_id == target.tenant_id, Dataset.id == target.dataset_id)
            .with_for_update()
        )
    dataset = get_dataset(db, target.tenant_id, target.dataset_id)
    assert_dataset_writable(db, dataset, target.account_id)
    return dataset


def _version(db: Session, target: BindingTarget) -> tuple[EnterpriseOntology, EnterpriseOntologyVersion]:
    # Polling only needs ownership. Load the definition lazily for pending documents.
    row = db.execute(
        select(EnterpriseOntology, EnterpriseOntologyVersion)
        .join(EnterpriseOntologyVersion, EnterpriseOntologyVersion.ontology_id == EnterpriseOntology.id)
        .options(
            load_only(EnterpriseOntology.id, EnterpriseOntology.tenant_id),
            load_only(EnterpriseOntologyVersion.id, EnterpriseOntologyVersion.ontology_id),
        )
        .where(
            EnterpriseOntology.tenant_id == target.tenant_id,
            EnterpriseOntology.id == target.ontology_id,
            EnterpriseOntologyVersion.id == target.version_id,
        )
    ).one_or_none()
    if row is None:
        raise HTTPException(status_code=404, detail="Ontology release not found")
    return row[0], row[1]


def _pointer(db: Session, target: BindingTarget) -> tuple[UUID, datetime] | None:
    row = db.get(EnterpriseOntologyDataset, target.dataset_id, populate_existing=True)
    return (row.version_id, row.updated_at) if row is not None else None


def _expired(job: EnterpriseOntologyBindingJob) -> bool:
    updated = job.updated_at
    if updated.tzinfo is None:
        updated = updated.replace(tzinfo=UTC)
    return job.state == "running" and updated < datetime.now(UTC) - _LEASE


def start_binding(
    db: Session, target: BindingTarget
) -> tuple[EnterpriseOntologyBindingJob, bool, tuple[UUID, datetime] | None]:
    _dataset(db, target, lock=True)
    _version(db, target)
    job = db.get(EnterpriseOntologyBindingJob, target.dataset_id, with_for_update=True, populate_existing=True)
    if job is not None and job.state == "running" and not _expired(job):
        if job.created_by != target.account_id or job.version_id != target.version_id:
            raise HTTPException(status_code=409, detail="该知识库正在准备其他绑定，请在完成后重试。")
        return job, False, None
    previous = _pointer(db, target)
    if job is None:
        job = EnterpriseOntologyBindingJob(dataset_id=target.dataset_id, tenant_id=target.tenant_id)
        db.add(job)
    job.id = uuid4()
    job.version_id = target.version_id
    job.created_by = target.account_id
    job.state = "running"
    job.total = job.prepared = job.reused = 0
    job.error = None
    job.updated_at = datetime.now(UTC)
    db.commit()
    return job, True, previous


def _attempt(db: Session, target: BindingTarget, job_id: UUID, *, lock: bool = False) -> EnterpriseOntologyBindingJob:
    job = db.get(EnterpriseOntologyBindingJob, target.dataset_id, populate_existing=True, with_for_update=lock)
    if (
        job is None
        or job.tenant_id != target.tenant_id
        or job.id != job_id
        or job.version_id != target.version_id
        or job.created_by != target.account_id
    ):
        raise HTTPException(status_code=404, detail="绑定任务不存在或已被新的任务替换。")
    return job


def read_binding_job(db: Session, target: BindingTarget, job_id: UUID) -> EnterpriseOntologyBindingJob:
    _dataset(db, target)
    _version(db, target)
    job = _attempt(db, target, job_id)
    if _expired(job):
        raise HTTPException(status_code=409, detail="任务已中断，请重新发起绑定以继续准备剩余文档。")
    return job


class _InactiveAttemptError(Exception):
    """A late worker no longer owns the job and must not change its receipt."""


def _running_attempt(
    db: Session, target: BindingTarget, job_id: UUID, *, lock: bool = False
) -> EnterpriseOntologyBindingJob:
    job = _attempt(db, target, job_id, lock=lock)
    if job.state != "running" or _expired(job):
        raise _InactiveAttemptError
    return job


def _start_progress(
    db: Session, target: BindingTarget, job_id: UUID
) -> tuple[OntologyDefinition, dict[UUID, PendingPipeline]] | None:
    _dataset(db, target)
    _running_attempt(db, target, job_id)
    _, version = _version(db, target)
    pending, reused = pending_dataset_pipelines(
        db,
        tenant_id=target.tenant_id,
        dataset_id=target.dataset_id,
        version_id=target.version_id,
        account_id=target.account_id,
    )
    work = (OntologyDefinition.model_validate(version.definition), pending) if pending else None
    job = _running_attempt(db, target, job_id, lock=True)
    job.total = len(pending) + reused
    job.prepared = job.reused = reused
    job.updated_at = datetime.now(UTC)
    db.commit()
    return work


async def _prepare(
    engine: Engine,
    target: BindingTarget,
    job_id: UUID,
    definition: OntologyDefinition,
    pending: dict[UUID, PendingPipeline],
) -> None:
    async with aclosing(await create_llm_client()) as client:
        for document_id, work in pending.items():
            with Session(engine, expire_on_commit=False) as db:
                _dataset(db, target)
                _running_attempt(db, target, job_id)
                document, pipeline, chunks = load_document_chunks(
                    db, target.tenant_id, target.account_id, document_id, None
                )
                if (
                    document.dataset_id != target.dataset_id
                    or document.disabled_at is not None
                    or document.archived_at is not None
                    or document.publication_status != "published"
                    or pipeline != work.pipeline_hash
                ):
                    raise HTTPException(status_code=409, detail="文档或当前版本已变更。")
                chunks = [chunk for chunk in chunks if work.needs(chunk)]
                db.commit()
                try:
                    previews = await preview_ontology_extraction(definition, chunks, llm_client=client)
                except ValueError as exc:
                    raise HTTPException(
                        status_code=502, detail="Model returned an invalid ontology extraction response"
                    ) from exc
                db.expire_all()
                _dataset(db, target)
                job = _running_attempt(db, target, job_id, lock=True)
                job.prepared += 1
                job.updated_at = datetime.now(UTC)
                save_binding_evidence(
                    db,
                    tenant_id=target.tenant_id,
                    dataset_id=target.dataset_id,
                    account_id=target.account_id,
                    document_id=document_id,
                    version_id=target.version_id,
                    pipeline_hash=pipeline,
                    previews=previews,
                )


def _record_failure(engine: Engine, target: BindingTarget, job_id: UUID, exc: BaseException) -> None:
    with Session(engine) as db:
        job = db.get(EnterpriseOntologyBindingJob, target.dataset_id, with_for_update=True)
        if job is None or job.id != job_id or job.state != "running" or _expired(job):
            return
        job.state = "failed"
        job.error = "文档准备失败，请重试以继续处理剩余文档。"
        if isinstance(exc, HTTPException) and exc.status_code == 409:
            job.error = "文档或绑定状态已变化，请检查文档后重试。"
        elif isinstance(exc, HTTPException) and exc.status_code == 502:
            job.error = "文档抽取结果无效，请重试以继续准备。"
        job.updated_at = datetime.now(UTC)
        db.commit()


async def _execute_binding(
    engine: Engine, target: BindingTarget, job_id: UUID, previous: tuple[UUID, datetime] | None
) -> EnterpriseOntologyBindingJob:
    try:
        with Session(engine, expire_on_commit=False) as db:
            work = _start_progress(db, target, job_id)
        if work is not None:
            await _prepare(engine, target, job_id, *work)
        with Session(engine, expire_on_commit=False) as db:
            dataset = _dataset(db, target, lock=True)
            job = _running_attempt(db, target, job_id, lock=True)
            if _pointer(db, target) != previous:
                raise HTTPException(status_code=409, detail="绑定已更改，请刷新后重试。")
            workspace, version = _version(db, target)
            # The switch checks coverage under lock and commits the pointer and receipt together.
            job.state = "succeeded"
            job.updated_at = datetime.now(UTC)
            switch_dataset_version(db, dataset, workspace, version, account_id=target.account_id)
            return job
    except _InactiveAttemptError:
        raise
    except (Exception, asyncio.CancelledError) as exc:
        _record_failure(engine, target, job_id, exc)
        raise


async def bind_dataset(db: Session, target: BindingTarget) -> EnterpriseOntologyBindingJob:
    """Wait for a newly claimed job, preserving the synchronous endpoint's error responses."""
    job, started, previous = start_binding(db, target)
    if not started:
        raise HTTPException(status_code=409, detail="该知识库正在准备绑定，请等待当前任务完成。")
    job_id = job.id
    engine = db.get_bind().engine
    # Accessing an expired receipt can start a read transaction even after the claim committed.
    db.rollback()
    try:
        return await _execute_binding(engine, target, job_id, previous)
    except _InactiveAttemptError as exc:
        raise HTTPException(status_code=409, detail="绑定任务已中断，请重新发起绑定。") from exc


async def run_binding_job(
    engine: Engine, target: BindingTarget, job_id: UUID, previous: tuple[UUID, datetime] | None
) -> None:
    try:
        await _execute_binding(engine, target, job_id, previous)
    except _InactiveAttemptError:
        return
    except Exception:
        logger.exception("Ontology binding job %s failed", job_id)
