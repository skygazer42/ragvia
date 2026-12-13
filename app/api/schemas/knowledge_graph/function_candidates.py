"""Saved metric-function candidate requests and server-owned verification results."""

from datetime import datetime
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field

from app.rag.kg.enterprise_ontology.function_candidates import (
    BusinessText,
    FunctionCandidateCase,
    FunctionCandidateProposal,
    FunctionCandidateTestRun,
)


class FunctionCandidateGenerate(BaseModel):
    model_config = ConfigDict(extra="forbid")

    expected_revision: int = Field(ge=1)
    requirement: BusinessText
    version_id: UUID | None = None


class FunctionCandidateUpdate(FunctionCandidateProposal):
    expected_revision: int = Field(ge=1)
    candidate_revision: int = Field(ge=1)


class FunctionCandidateTestRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    expected_revision: int = Field(ge=1)
    candidate_revision: int = Field(ge=1)
    cases: list[FunctionCandidateCase] = Field(min_length=1, max_length=12)


class FunctionCandidateReview(BaseModel):
    model_config = ConfigDict(extra="forbid")

    expected_revision: int = Field(ge=1)
    candidate_revision: int = Field(ge=1)


class FunctionCandidateView(FunctionCandidateProposal):
    id: UUID
    ontology_id: UUID
    draft_revision: int
    candidate_revision: int
    requirement: str
    stale: bool
    test_run: FunctionCandidateTestRun | None
    test_run_restricted: bool = False
    reviewed_by: str | None
    reviewed_at: datetime | None
    applied_revision: int | None
