"""Generate metric wrappers and persist tests and reviews against saved definitions."""

import json
from datetime import UTC, datetime
from decimal import Decimal
from typing import Annotated
from uuid import UUID

from fastapi import HTTPException
from pydantic import BaseModel, ConfigDict, StringConstraints, model_validator
from sqlalchemy import select, update
from sqlalchemy.orm import Session

from app.infrastructure.exceptions import MimirQError
from app.infrastructure.hashing import stable_json_hash
from app.models.knowledge_graph.enterprise_ontology import EnterpriseOntology, EnterpriseOntologyFunctionCandidate
from app.rag.kg.enterprise_ontology.definition import FunctionDefinition, OntologyDefinition, SemanticId
from app.rag.kg.enterprise_ontology.metrics import MetricQuery, MetricResult, evaluate_snapshot_metric
from app.rag.kg.enterprise_ontology.snapshots import preview_bindings
from app.rag.kg.enterprise_ontology.versions import StaleDraftError, get_version, update_draft
from app.rag.llm.base import BaseLLMClient
from app.rag.llm.models import LLMMessage, LLMRole

BusinessText = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=4000)]


class InvalidFunctionCandidateError(MimirQError):
    def __init__(self) -> None:
        super().__init__(
            "模型未返回有效的指标函数候选", error_code="ONTOLOGY_FUNCTION_CANDIDATE_INVALID", status_code=502
        )


class FunctionCandidateProposal(BaseModel):
    model_config = ConfigDict(extra="forbid")

    function_id: SemanticId
    function: FunctionDefinition
    explanation: BusinessText

    @model_validator(mode="after")
    def check_function(self):
        if self.function.generated_candidate_id is not None:
            raise ValueError("Candidate provenance is assigned only when reviewed")
        if not self.function.label:
            raise ValueError("A generated function requires a business label")
        return self


class FunctionCandidateCase(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    name: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=120)]
    query: MetricQuery
    expected_value: Decimal | None
    expected_comparison_value: Decimal | None = None

    @model_validator(mode="after")
    def check_expectations(self):
        if self.query.group_by:
            raise ValueError("Scalar ontology functions do not accept grouping dimensions")
        if self.query.comparison is not None and "expected_comparison_value" not in self.model_fields_set:
            raise ValueError("Supply an independent expected comparison value")
        if self.query.comparison is None and self.expected_comparison_value is not None:
            raise ValueError("A comparison expectation requires a comparison query")
        if len(self.query.filters) > 16:
            raise ValueError("A test case supports at most sixteen filters")
        return self


class FunctionCandidateCaseResult(BaseModel):
    case: FunctionCandidateCase
    result: MetricResult
    passed: bool


class FunctionCandidateTestRun(BaseModel):
    dependency_digest: str
    tested_by: str
    tested_at: datetime
    passed: bool
    results: list[FunctionCandidateCaseResult]


def dependency_digest(definition: OntologyDefinition, proposal: FunctionCandidateProposal) -> str:
    metrics = {}
    pending = [proposal.function.metric]
    while pending:
        metric_id = pending.pop()
        if metric_id in metrics:
            continue
        metric = definition.metrics[metric_id]
        metrics[metric_id] = metric.model_dump(mode="json")
        if metric.formula is not None:
            pending.append(metric.formula.metric)
    objects = {definition.metrics[name].object_type for name in metrics}
    dependencies = {
        "ontology": definition.ontology,
        "proposal": proposal.model_dump(mode="json"),
        "metrics": metrics,
        "objects": {name: definition.object_types[name].model_dump(mode="json") for name in sorted(objects)},
        "bindings": [
            binding.model_dump(mode="json") for binding in definition.bindings if binding.object_type in objects
        ],
    }
    return stable_json_hash(dependencies, length=64)


def _workspace(
    db: Session, workspace: EnterpriseOntology, expected_revision: int, *, lock: bool = False
) -> EnterpriseOntology:
    statement = (
        select(EnterpriseOntology)
        .where(EnterpriseOntology.id == workspace.id, EnterpriseOntology.tenant_id == workspace.tenant_id)
        .execution_options(populate_existing=True)
    )
    current = db.scalar(statement.with_for_update() if lock else statement)
    if current is None or current.draft_revision != expected_revision:
        raise StaleDraftError("Ontology draft changed; reload the saved draft")
    return current


def list_function_candidates(db: Session, workspace: EnterpriseOntology) -> list[EnterpriseOntologyFunctionCandidate]:
    return list(
        db.scalars(
            select(EnterpriseOntologyFunctionCandidate)
            .where(
                EnterpriseOntologyFunctionCandidate.tenant_id == workspace.tenant_id,
                EnterpriseOntologyFunctionCandidate.ontology_id == workspace.id,
            )
            .order_by(EnterpriseOntologyFunctionCandidate.created_at.desc())
            .execution_options(populate_existing=True)
        )
    )


def get_function_candidate(
    db: Session, workspace: EnterpriseOntology, candidate_id: UUID
) -> EnterpriseOntologyFunctionCandidate | None:
    return db.scalar(
        select(EnterpriseOntologyFunctionCandidate)
        .where(
            EnterpriseOntologyFunctionCandidate.id == candidate_id,
            EnterpriseOntologyFunctionCandidate.tenant_id == workspace.tenant_id,
            EnterpriseOntologyFunctionCandidate.ontology_id == workspace.id,
        )
        .execution_options(populate_existing=True)
    )


def _validate_proposal(
    definition: OntologyDefinition, proposal: FunctionCandidateProposal, *, candidate_id: UUID | None = None
) -> None:
    current = definition.functions.get(proposal.function_id)
    if current is not None and (candidate_id is None or current.generated_candidate_id != candidate_id):
        raise ValueError("Function identifier already exists; choose a new identifier")
    payload = definition.model_dump(mode="json", by_alias=True)
    payload["functions"][proposal.function_id] = proposal.function.model_dump(mode="json")
    OntologyDefinition.model_validate(payload)


def _frozen_definition(
    db: Session, workspace: EnterpriseOntology, definition: OntologyDefinition, account_id: str
) -> OntologyDefinition:
    previews = preview_bindings(db, tenant_id=workspace.tenant_id, account_id=account_id, definition=definition)
    if any(preview.issues for preview in previews):
        raise ValueError("Resolve data binding issues before generating or testing a function")
    return definition.model_copy(
        update={
            "bindings": [
                binding.model_copy(update={"asset_revision": preview.asset_revision})
                for binding, preview in zip(definition.bindings, previews, strict=True)
            ]
        }
    )


async def generate_function_candidate(
    db: Session,
    workspace: EnterpriseOntology,
    *,
    expected_revision: int,
    requirement: str,
    account_id: str,
    llm_client: BaseLLMClient,
    version_id: UUID | None = None,
) -> EnterpriseOntologyFunctionCandidate:
    current = _workspace(db, workspace, expected_revision)
    definition = OntologyDefinition.model_validate(current.draft)
    if version_id is not None:
        version = get_version(db, current, version_id)
        if version is None:
            raise ValueError("Ontology release not found in this workspace")
        definition = OntologyDefinition.model_validate(version.definition)
    if not definition.metrics:
        raise ValueError("Declare a metric and its business meaning before generating a function")
    # Authorization and schema preflight remain with the existing binding owner; no samples leave the platform.
    _frozen_definition(db, current, definition, account_id)
    schema = FunctionCandidateProposal.model_json_schema()
    schema["$defs"]["FunctionDefinition"]["properties"]["metric"]["enum"] = sorted(definition.metrics)
    catalog = {
        "metrics": {key: item.model_dump(mode="json") for key, item in definition.metrics.items()},
        "objects": {key: item.model_dump(mode="json") for key, item in definition.object_types.items()},
        "existing_functions": sorted(definition.functions),
        "requirement": requirement,
    }
    db.commit()  # No transaction or row lock is held over the model request.
    try:
        proposal = FunctionCandidateProposal.model_validate(
            await llm_client.chat_with_schema(
                [
                    LLMMessage(
                        role=LLMRole.SYSTEM,
                        content=(
                            "Propose one metric-backed number function for this requirement. Use only a declared metric "
                            "whose business meaning is explicit. Copy its definition; do not invent a formula, Python, SQL "
                            "or source data. Explain how it meets the requirement. If no declared metric meets it, return "
                            "an empty object so the user can supply the missing business definition. Return JSON only."
                        ),
                    ),
                    LLMMessage(role=LLMRole.USER, content=json.dumps(catalog, ensure_ascii=False)),
                ],
                response_schema=schema,
                temperature=0.1,
            )
        )
        _validate_proposal(definition, proposal)
    except ValueError as exc:
        raise InvalidFunctionCandidateError() from exc
    current = _workspace(db, workspace, expected_revision, lock=True)
    saved = OntologyDefinition.model_validate(current.draft)
    _validate_proposal(saved, proposal)
    # A published source may be used only while the dependencies still match the target draft.
    if version_id is not None:
        source = definition.model_copy(
            update={
                "bindings": [binding.model_copy(update={"asset_revision": None}) for binding in definition.bindings]
            }
        )
        target = saved.model_copy(
            update={"bindings": [binding.model_copy(update={"asset_revision": None}) for binding in saved.bindings]}
        )
        if dependency_digest(source, proposal) != dependency_digest(target, proposal):
            raise StaleDraftError("Published metric dependencies differ from the saved draft")
    row = EnterpriseOntologyFunctionCandidate(
        tenant_id=current.tenant_id,
        ontology_id=current.id,
        draft_revision=expected_revision,
        function_id=proposal.function_id,
        proposal=proposal.model_dump(mode="json"),
        requirement=requirement,
        definition_digest=dependency_digest(saved, proposal),
        created_by=account_id,
    )
    db.add(row)
    db.commit()
    db.refresh(row)
    return row


def candidate_is_stale(
    row: EnterpriseOntologyFunctionCandidate, workspace: EnterpriseOntology, definition: OntologyDefinition
) -> bool:
    if row.applied_revision is None and workspace.draft_revision != row.draft_revision:
        return True
    proposal = FunctionCandidateProposal.model_validate(row.proposal)
    if proposal.function.metric not in definition.metrics:
        return True
    applied = definition.functions.get(proposal.function_id)
    if row.applied_revision is not None and (
        applied is None
        or applied.generated_candidate_id != row.id
        or applied.model_copy(update={"generated_candidate_id": None}) != proposal.function
    ):
        return True
    return dependency_digest(definition, proposal) != row.definition_digest


def readable_candidate_test_ids(
    db: Session,
    workspace: EnterpriseOntology,
    definition: OntologyDefinition,
    rows: list[EnterpriseOntologyFunctionCandidate],
    *,
    account_id: str,
) -> set[UUID]:
    """Use one authorization snapshot for this list only, then check each saved dependency digest."""
    own = [
        row
        for row in rows
        if row.test_run is not None
        and row.test_run["tested_by"] == account_id
        and row.proposal["function"]["metric"] in definition.metrics
    ]
    if not own:
        return set()
    try:
        frozen = _frozen_definition(db, workspace, definition, account_id)
    except (PermissionError, ValueError):
        return set()
    except HTTPException as exc:
        if exc.status_code in {403, 404}:
            return set()
        raise
    return {
        row.id
        for row in own
        if row.test_run["dependency_digest"]
        == dependency_digest(frozen, FunctionCandidateProposal.model_validate(row.proposal))
    }


def _candidate_revision(row: EnterpriseOntologyFunctionCandidate, revision: int) -> None:
    if row.candidate_revision != revision:
        raise StaleDraftError("Function candidate changed; reload its latest state")


def _write_candidate(
    db: Session, row: EnterpriseOntologyFunctionCandidate, revision: int, **values
) -> EnterpriseOntologyFunctionCandidate:
    changed = db.scalar(
        update(EnterpriseOntologyFunctionCandidate)
        .where(
            EnterpriseOntologyFunctionCandidate.id == row.id,
            EnterpriseOntologyFunctionCandidate.tenant_id == row.tenant_id,
            EnterpriseOntologyFunctionCandidate.candidate_revision == revision,
        )
        .values(candidate_revision=revision + 1, **values)
        .returning(EnterpriseOntologyFunctionCandidate.id)
    )
    if changed is None:
        raise StaleDraftError("Function candidate changed; reload its latest state")
    return row


def edit_function_candidate(
    db: Session,
    workspace: EnterpriseOntology,
    row: EnterpriseOntologyFunctionCandidate,
    *,
    expected_revision: int,
    candidate_revision: int,
    proposal: FunctionCandidateProposal,
) -> EnterpriseOntologyFunctionCandidate:
    current = _workspace(db, workspace, expected_revision, lock=True)
    _candidate_revision(row, candidate_revision)
    if row.applied_revision is not None:
        raise ValueError("An applied candidate is fixed; generate a new function identifier for a changed definition")
    definition = OntologyDefinition.model_validate(current.draft)
    _validate_proposal(definition, proposal, candidate_id=row.id)
    _write_candidate(
        db,
        row,
        candidate_revision,
        proposal=proposal.model_dump(mode="json"),
        function_id=proposal.function_id,
        draft_revision=expected_revision,
        definition_digest=dependency_digest(definition, proposal),
        test_run=None,
        reviewed_by=None,
        reviewed_at=None,
    )
    db.commit()
    db.refresh(row)
    return row


def _matches(value: Decimal | int | float | None, expected: Decimal | None) -> bool:
    return value is None if expected is None else value is not None and Decimal(str(value)) == expected


def test_function_candidate(
    db: Session,
    workspace: EnterpriseOntology,
    row: EnterpriseOntologyFunctionCandidate,
    *,
    expected_revision: int,
    candidate_revision: int,
    cases: list[FunctionCandidateCase],
    account_id: str,
) -> EnterpriseOntologyFunctionCandidate:
    current = _workspace(db, workspace, expected_revision)
    _candidate_revision(row, candidate_revision)
    if row.applied_revision is not None:
        raise ValueError("An applied candidate is fixed")
    draft = OntologyDefinition.model_validate(current.draft)
    if candidate_is_stale(row, current, draft):
        raise StaleDraftError("Candidate dependencies changed; save the candidate again before testing")
    proposal = FunctionCandidateProposal.model_validate(row.proposal)
    definition = _frozen_definition(db, current, draft, account_id)
    db.commit()
    results = []
    for case in cases:
        result = evaluate_snapshot_metric(
            db,
            definition=definition,
            metric_id=proposal.function.metric,
            query=case.query,
            tenant_id=current.tenant_id,
            account_id=account_id,
        )
        passed = result.complete and result.groups is None and _matches(result.value, case.expected_value)
        if case.query.comparison is not None:
            passed = (
                passed
                and result.comparison is not None
                and result.comparison.complete
                and _matches(result.comparison.value, case.expected_comparison_value)
            )
        results.append(FunctionCandidateCaseResult(case=case, result=result, passed=passed))
    _workspace(db, workspace, expected_revision, lock=True)
    run = FunctionCandidateTestRun(
        dependency_digest=dependency_digest(definition, proposal),
        tested_by=account_id,
        tested_at=datetime.now(UTC),
        passed=all(item.passed for item in results),
        results=results,
    )
    _write_candidate(
        db, row, candidate_revision, test_run=run.model_dump(mode="json"), reviewed_by=None, reviewed_at=None
    )
    db.commit()
    db.refresh(row)
    return row


def validate_generated_functions(
    db: Session, workspace: EnterpriseOntology, definition: OntologyDefinition, *, check_dependencies: bool = True
) -> None:
    candidates = {
        row.id: row
        for row in db.scalars(
            select(EnterpriseOntologyFunctionCandidate)
            .where(
                EnterpriseOntologyFunctionCandidate.ontology_id == workspace.id,
                EnterpriseOntologyFunctionCandidate.tenant_id == workspace.tenant_id,
                EnterpriseOntologyFunctionCandidate.function_id.in_(definition.functions),
            )
            .execution_options(populate_existing=True)
        )
    }
    reserved = {row.function_id for row in candidates.values()}
    for function_id, function in definition.functions.items():
        if function.generated_candidate_id is None:
            if function_id in reserved:
                raise ValueError("Generated function identifiers require their persisted test and review provenance")
            continue
        row = candidates.get(function.generated_candidate_id)
        if row is None or row.applied_revision is None or row.reviewed_by is None or row.test_run is None:
            raise ValueError("Generated functions require persisted passing tests and explicit review")
        proposal = FunctionCandidateProposal.model_validate(row.proposal)
        run = FunctionCandidateTestRun.model_validate(row.test_run)
        executable = function.model_copy(update={"generated_candidate_id": None})
        if (
            function_id != proposal.function_id
            or (check_dependencies and executable != proposal.function)
            or not run.passed
            or not run.results
            or not all(item.passed and item.result.complete for item in run.results)
            or (check_dependencies and dependency_digest(definition, proposal) != run.dependency_digest)
        ):
            raise ValueError(
                "Generated function or metric/binding dependencies changed; regenerate and test a new candidate"
            )


def review_apply_function_candidate(
    db: Session,
    workspace: EnterpriseOntology,
    row: EnterpriseOntologyFunctionCandidate,
    *,
    expected_revision: int,
    candidate_revision: int,
    account_id: str,
) -> EnterpriseOntology:
    current = _workspace(db, workspace, expected_revision)
    _candidate_revision(row, candidate_revision)
    definition = OntologyDefinition.model_validate(current.draft)
    if row.applied_revision is not None or candidate_is_stale(row, current, definition):
        raise StaleDraftError("Candidate was applied or its saved draft changed")
    proposal = FunctionCandidateProposal.model_validate(row.proposal)
    _validate_proposal(definition, proposal)
    frozen = _frozen_definition(db, current, definition, account_id)
    if row.test_run is None:
        raise ValueError("Run independent expected-value tests before reviewing this candidate")
    run = FunctionCandidateTestRun.model_validate(row.test_run)
    if run.tested_by != account_id:
        raise ValueError("Run independent expected-value tests in your own data scope before review")
    if not run.passed or not run.results or not all(item.passed and item.result.complete for item in run.results):
        raise ValueError("All candidate tests must return complete matching results before review")
    if run.dependency_digest != dependency_digest(frozen, proposal):
        raise StaleDraftError("Metric/binding dependencies changed; test the candidate again")
    current = _workspace(db, workspace, expected_revision, lock=True)
    functions = {
        **definition.functions,
        proposal.function_id: proposal.function.model_copy(update={"generated_candidate_id": row.id}),
    }
    _write_candidate(
        db,
        row,
        candidate_revision,
        reviewed_by=account_id,
        reviewed_at=datetime.now(UTC),
        applied_revision=expected_revision + 1,
    )
    # update_draft commits the receipt and compare-and-swap update in one transaction.
    return update_draft(
        db, current, definition.model_copy(update={"functions": functions}), expected_revision=expected_revision
    )
