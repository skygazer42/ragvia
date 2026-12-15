"""Read an authorized release, plan without holding a connection, then execute under current access."""

from dataclasses import dataclass
from uuid import UUID

from fastapi import HTTPException
from sqlalchemy import Engine
from sqlalchemy.orm import Session

from app.infrastructure.runtime.async_bridge import run_blocking_in_thread
from app.rag.kg.enterprise_ontology.activation import (
    active_dataset_version,
    active_version_id,
    published_version,
    readable_dataset_versions,
)
from app.rag.kg.enterprise_ontology.consumption import (
    OntologyAnswer,
    OntologyQuestion,
    PlanningClient,
    QuestionPlan,
    execute_question_plan,
    plan_question,
    resolve_question_time,
)
from app.rag.kg.enterprise_ontology.definition import OntologyDefinition
from app.rag.kg.enterprise_ontology.versions import require_published_release
from app.services.datasets.management import assert_dataset_readable, ensure_member, get_dataset


@dataclass(frozen=True, slots=True)
class _PublishedQuestion:
    version_id: UUID
    definition: OntologyDefinition
    request: OntologyQuestion
    dataset_id: UUID | None


def _resolve(
    engine: Engine,
    tenant_id: UUID,
    account_id: str,
    request: OntologyQuestion,
    release: tuple[UUID, UUID] | None,
    dataset_id: UUID | None,
) -> _PublishedQuestion:
    with Session(engine) as db:
        if release is not None:
            ensure_member(db, tenant_id, account_id)
            version = require_published_release(db, tenant_id, *release)
        elif dataset_id is not None:
            assert_dataset_readable(db, get_dataset(db, tenant_id, dataset_id), account_id)
            version = active_dataset_version(db, tenant_id, dataset_id)
        else:
            bindings = readable_dataset_versions(db, tenant_id, account_id, request.dataset_ids)
            candidates = {version: dataset for dataset, version in bindings.items() if version is not None}
            if not candidates:
                raise HTTPException(404, "请选择启用了企业本体的知识库")
            if len(candidates) != 1:
                raise HTTPException(
                    409,
                    {
                        "message": "请选择入口知识库或指定本体版本",
                        "versions": [
                            {"version_id": str(key), "dataset_id": str(dataset)} for key, dataset in candidates.items()
                        ],
                    },
                )
            [(version_id, dataset_id)] = candidates.items()
            version = published_version(db, tenant_id, version_id)
        if version is None:
            raise HTTPException(404, "知识库没有启用企业本体")
        if dataset_id is not None:
            request = request.model_copy(
                update={"dataset_ids": list(dict.fromkeys([dataset_id, *request.dataset_ids]))}
            )
        return _PublishedQuestion(
            version.id,
            OntologyDefinition.model_validate(version.definition),
            resolve_question_time(db, tenant_id, version.id, request),
            dataset_id,
        )


def _execute(
    engine: Engine, tenant_id: UUID, account_id: str, question: _PublishedQuestion, plan: QuestionPlan
) -> OntologyAnswer:
    with Session(engine) as db:
        ensure_member(db, tenant_id, account_id)
        if question.dataset_id is not None:
            current = active_version_id(db, tenant_id, question.dataset_id)
            if current != question.version_id:
                raise HTTPException(409, "知识库的本体版本已切换，请重新提问。")
            try:
                assert_dataset_readable(db, get_dataset(db, tenant_id, question.dataset_id), account_id)
            except HTTPException as exc:
                if exc.status_code not in {403, 404}:
                    raise
                return OntologyAnswer(
                    ontology_version_id=question.version_id,
                    plan=plan,
                    answer="知识库不可读",
                    unavailable=["知识库不可读"],
                )
        return execute_question_plan(
            db,
            tenant_id=tenant_id,
            account_id=account_id,
            definition=question.definition,
            version_id=question.version_id,
            request=question.request,
            plan=plan,
        )


async def answer_published_question(
    engine: Engine,
    tenant_id: UUID,
    account_id: str,
    request: OntologyQuestion,
    llm_client: PlanningClient,
    *,
    release: tuple[UUID, UUID] | None = None,
    dataset_id: UUID | None = None,
) -> OntologyAnswer:
    question = await run_blocking_in_thread(_resolve, engine, tenant_id, account_id, request, release, dataset_id)
    plan = await plan_question(question.definition, question.request, llm_client)
    return await run_blocking_in_thread(_execute, engine, tenant_id, account_id, question, plan)
