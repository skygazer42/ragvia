import importlib.util
import sqlite3
from contextlib import closing
from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4

import pytest
from alembic.migration import MigrationContext
from alembic.operations import Operations
from fastapi import FastAPI
from fastapi.testclient import TestClient
from pydantic import ValidationError
from sqlalchemy import create_engine, inspect
from sqlalchemy.orm import Session
from sqlalchemy.pool import StaticPool

import app.models.registry  # noqa: F401
from app.api.schemas.knowledge_graph import FunctionCandidateTestRequest
from app.api.v1.knowledge_graph import enterprise_ontology as routes
from app.infrastructure.config import settings
from app.infrastructure.database.connection import get_db
from app.infrastructure.exceptions import register_exception_handlers
from app.models.identity.workspaces import TenantMember
from app.models.knowledge_graph.enterprise_ontology import (
    EnterpriseOntology,
    EnterpriseOntologyFunctionCandidate,
    EnterpriseOntologyVersion,
)
from app.rag.kg.enterprise_ontology import function_candidates as candidates
from app.rag.kg.enterprise_ontology import metrics
from app.rag.kg.enterprise_ontology.behaviors import run_function
from app.rag.kg.enterprise_ontology.definition import OntologyDefinition, load_ontology_definition
from app.rag.kg.enterprise_ontology.metrics import MetricQuery
from app.rag.kg.enterprise_ontology.skills import build_question_skill_package
from app.rag.kg.enterprise_ontology.snapshots import BindingPreview
from app.rag.kg.enterprise_ontology.versions import StaleDraftError, create_ontology, publish_version, update_draft
from tests.test_enterprise_ontology_definition import MAINTENANCE_YAML

PROPOSAL = {
    "function_id": "open_orders",
    "function": {"metric": "open_count", "label": "Open orders"},
    "explanation": "Count distinct open work orders in the caller's authorized rows.",
}


class Client:
    def __init__(self, payload=None, callback=None):
        self.payload = PROPOSAL if payload is None else payload
        self.callback = callback
        self.calls = []

    async def chat_with_schema(self, messages, **kwargs):
        self.calls.append((messages, kwargs))
        if self.callback is not None:
            self.callback()
        return self.payload

    async def aclose(self):
        pass


@pytest.fixture
def store(monkeypatch):
    engine = create_engine("sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool)
    for model in (TenantMember, EnterpriseOntology, EnterpriseOntologyVersion, EnterpriseOntologyFunctionCandidate):
        model.__table__.create(engine)
    payload = load_ontology_definition(MAINTENANCE_YAML, format="yaml").model_dump(mode="json", by_alias=True)
    payload["bindings"][1]["row_access_column"] = "visible_to"
    payload["object_types"]["work_order"]["properties"]["amount"] = "number"
    payload["bindings"][1]["columns"]["amount"] = "amount"
    payload["metrics"] = {
        "open_count": {
            "object_type": "work_order",
            "property": "order_id",
            "aggregate": "count_distinct",
            "label": "Open work orders",
            "required_filters": {"status": "OPEN"},
            "allowed_filters": ["equipment_id"],
            "time_property": "due_at",
        }
    }
    tenant_id = uuid4()
    with (
        Session(engine, expire_on_commit=False) as db,
        closing(sqlite3.connect(":memory:", check_same_thread=False)) as source,
    ):
        source.execute(
            "CREATE TABLE orders (id TEXT, asset_id TEXT, state TEXT, deadline TEXT, visible_to TEXT, amount REAL)"
        )
        source.executemany(
            "INSERT INTO orders VALUES (?, ?, ?, ?, ?, ?)",
            [
                ("WO-1", "E-1", "OPEN", "2026-11-03T00:00:00Z", "editor", 30),
                ("WO-2", "E-1", "CLOSED", "2026-11-04T00:00:00Z", "editor", 50),
                ("WO-3", "E-2", "OPEN", "2026-11-05T00:00:00Z", "editor", 60),
                ("WO-4", "E-1", "OPEN", "2026-11-03T00:00:00Z", "other", 999),
            ],
        )
        workspace = create_ontology(db, tenant_id, OntologyDefinition.model_validate(payload), account_id="editor")
        for user, role in (("editor", "editor"), ("owner", "owner"), ("viewer", "viewer")):
            db.add(TenantMember(tenant_id=tenant_id, user_id=user, role=role))
        db.commit()
        controls = SimpleNamespace(revision="schema-v1", complete=True)

        def previews(_db, *, tenant_id: object, account_id: str, definition):
            assert tenant_id == workspace.tenant_id
            if account_id == "denied":
                raise PermissionError("source denied")
            return [
                BindingPreview(
                    asset_id=b.asset_id,
                    object_type=b.object_type,
                    role=b.role,
                    identity_columns=b.identity_columns,
                    asset_revision=controls.revision,
                )
                for b in definition.bindings
            ]

        def authorized(_db, *, tenant_id, account_id, asset_id, expected_revision):
            assert tenant_id == workspace.tenant_id and expected_revision == controls.revision
            if account_id == "denied":
                raise PermissionError("source denied")
            return (
                SimpleNamespace(dataset_id=uuid4(), updated_at=None),
                SimpleNamespace(sql_table="orders", table_id=asset_id, truncated=not controls.complete),
                {"id", "asset_id", "state", "deadline", "visible_to", "amount"},
            )

        monkeypatch.setattr(candidates, "preview_bindings", previews)
        monkeypatch.setattr(routes, "preview_bindings", previews)
        monkeypatch.setattr(metrics, "authorized_snapshot", authorized)
        monkeypatch.setattr(
            metrics,
            "run_table_query",
            lambda **kw: {
                "rows": source.execute(kw["sql"], kw["parameters"]).fetchall(),
                "truncated": False,
            },
        )
        yield SimpleNamespace(db=db, engine=engine, workspace=workspace, controls=controls, source=source)
    engine.dispose()


async def generate(store, client=None, **kwargs):
    return await candidates.generate_function_candidate(
        store.db,
        store.workspace,
        expected_revision=store.workspace.draft_revision,
        requirement="Count open work orders using the declared metric.",
        account_id="editor",
        llm_client=client or Client(),
        **kwargs,
    )


def case(expected=2, **query):
    return candidates.FunctionCandidateCase(
        name="Independent business expectation", query=MetricQuery(**query), expected_value=expected
    )


def test_candidate(store, row, cases=None):
    return candidates.test_function_candidate(
        store.db,
        store.workspace,
        row,
        expected_revision=store.workspace.draft_revision,
        candidate_revision=row.candidate_revision,
        cases=[case()] if cases is None else cases,
        account_id="editor",
    )


# This is a helper, not a pytest test.
test_candidate.__test__ = False


def apply(store, row):
    return candidates.review_apply_function_candidate(
        store.db,
        store.workspace,
        row,
        expected_revision=store.workspace.draft_revision,
        candidate_revision=row.candidate_revision,
        account_id="editor",
    )


def frozen(store):
    return candidates._frozen_definition(
        store.db, store.workspace, OntologyDefinition.model_validate(store.workspace.draft), "editor"
    )


@pytest.mark.asyncio
async def test_generated_candidate_is_persisted_and_schema_is_bound_to_saved_metrics(store):
    client = Client()
    row = await generate(store, client)
    assert row.test_run is None and row.reviewed_by is None
    store.db.expire_all()
    saved = candidates.get_function_candidate(store.db, store.workspace, row.id)
    assert saved.proposal["function"]["metric"] == "open_count"
    assert client.calls[0][1]["response_schema"]["$defs"]["FunctionDefinition"]["properties"]["metric"]["enum"] == [
        "open_count"
    ]
    assert "WO-1" not in client.calls[0][0][1].content
    other = create_ontology(
        store.db, uuid4(), OntologyDefinition.model_validate(store.workspace.draft), account_id="other"
    )
    assert candidates.get_function_candidate(store.db, other, row.id) is None
    assert candidates.list_function_candidates(store.db, other) == []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "payload",
    [
        {},
        {**PROPOSAL, "function": {"metric": "missing", "label": "Missing"}},
        {**PROPOSAL, "function": {"metric": "open_count", "label": "Code", "executor": "python"}},
        {**PROPOSAL, "code": "return 42"},
    ],
)
async def test_model_contract_failure_never_persists_a_candidate(store, payload):
    with pytest.raises(candidates.InvalidFunctionCandidateError):
        await generate(store, Client(payload))
    assert candidates.list_function_candidates(store.db, store.workspace) == []


@pytest.mark.asyncio
async def test_missing_metrics_and_stale_generation_fail_before_persistence(store):
    old = OntologyDefinition.model_validate(store.workspace.draft)
    empty = old.model_copy(update={"metrics": {}})
    update_draft(store.db, store.workspace, empty, expected_revision=1)
    client = Client()
    with pytest.raises(ValueError, match="Declare a metric"):
        await generate(store, client)
    assert not client.calls
    update_draft(store.db, store.workspace, old, expected_revision=2)

    def change_draft():
        update_draft(store.db, store.workspace, old, expected_revision=3)

    with pytest.raises(StaleDraftError):
        await generate(store, Client(callback=change_draft))
    assert candidates.list_function_candidates(store.db, store.workspace) == []


@pytest.mark.asyncio
async def test_independent_cases_keep_zero_empty_time_status_and_row_access_distinct(store):
    row = await generate(store)
    cases = [
        case(),
        case(1, filters={"equipment_id": "E-1"}),
        case(0, filters={"equipment_id": "absent"}),
        case(0, start="2027-01-01T00:00:00Z", end="2027-02-01T00:00:00Z"),
    ]
    test_candidate(store, row, cases)
    assert row.test_run["passed"] and [r["result"]["value"] for r in row.test_run["results"]] == [2, 1, 0, 0]
    store.db.expire_all()
    saved = candidates.get_function_candidate(store.db, store.workspace, row.id)
    assert saved.test_run["tested_by"] == "editor" and len(saved.test_run["results"]) == 4
    apply(store, row)
    assert store.workspace.draft_revision == 2 and row.reviewed_by == "editor" and row.applied_revision == 2
    version = publish_version(
        store.db, store.workspace, expected_revision=2, account_id="owner", frozen_definition=frozen(store)
    )
    package = build_question_skill_package(store.workspace, version)
    definition = OntologyDefinition.model_validate(version.definition)
    result = run_function(
        store.db,
        version_id=version.id,
        tenant_id=store.workspace.tenant_id,
        account_id="editor",
        definition=definition,
        function_id="open_orders",
        request=MetricQuery(),
    )
    assert result.result.value == 2 and result.result.complete
    draft = OntologyDefinition.model_validate(store.workspace.draft)
    draft.object_types["equipment"].label = "Changed later"
    update_draft(store.db, store.workspace, draft, expected_revision=2)
    second = publish_version(
        store.db, store.workspace, expected_revision=3, account_id="owner", frozen_definition=frozen(store)
    )
    assert second.id != version.id and version.definition["object_types"]["equipment"]["label"] is None
    assert build_question_skill_package(store.workspace, version) == package


@pytest.mark.asyncio
@pytest.mark.parametrize("expected,complete", [(99, True), (2, False), (None, True)])
async def test_failed_incomplete_or_missing_results_cannot_be_reviewed(store, expected, complete):
    row = await generate(store)
    store.controls.complete = complete
    test_candidate(store, row, [case(expected)])
    assert not row.test_run["passed"]
    with pytest.raises(ValueError, match="complete matching"):
        apply(store, row)
    assert row.reviewed_by is None and store.workspace.draft_revision == 1


@pytest.mark.asyncio
async def test_untested_edits_stale_revisions_and_changed_source_schema_invalidate_review(store):
    row = await generate(store)
    with pytest.raises(ValueError, match="independent"):
        apply(store, row)
    test_candidate(store, row)
    revision = row.candidate_revision
    proposal = candidates.FunctionCandidateProposal.model_validate(
        {**PROPOSAL, "explanation": "Reviewed business meaning"}
    )
    candidates.edit_function_candidate(
        store.db, store.workspace, row, expected_revision=1, candidate_revision=revision, proposal=proposal
    )
    assert row.test_run is None
    with pytest.raises(StaleDraftError):
        candidates.test_function_candidate(
            store.db,
            store.workspace,
            row,
            expected_revision=1,
            candidate_revision=revision,
            cases=[case()],
            account_id="editor",
        )
    test_candidate(store, row)
    store.controls.revision = "schema-v2"
    with pytest.raises(StaleDraftError, match="dependencies"):
        apply(store, row)
    test_candidate(store, row)
    update_draft(
        store.db, store.workspace, OntologyDefinition.model_validate(store.workspace.draft), expected_revision=1
    )
    with pytest.raises(StaleDraftError):
        apply(store, row)


@pytest.mark.asyncio
@pytest.mark.parametrize("change", ["function", "metric", "binding", "provenance"])
async def test_changed_generated_definition_cannot_reuse_publication_review(store, change):
    row = await generate(store)
    test_candidate(store, row)
    apply(store, row)
    payload = store.workspace.draft.copy()
    import copy

    payload = copy.deepcopy(payload)
    if change == "function":
        payload["functions"]["open_orders"]["label"] = "Changed"
    elif change == "metric":
        payload["metrics"]["open_count"]["required_filters"] = {"status": "CLOSED"}
    elif change == "binding":
        payload["bindings"][1]["asset_id"] = "ops.other"
    else:
        payload["functions"]["open_orders"].pop("generated_candidate_id")
    definition = OntologyDefinition.model_validate(payload)
    if change == "provenance":
        with pytest.raises(ValueError, match="provenance"):
            update_draft(store.db, store.workspace, definition, expected_revision=2)
    else:
        update_draft(store.db, store.workspace, definition, expected_revision=2)
        with pytest.raises(ValueError, match="dependencies changed"):
            publish_version(
                store.db, store.workspace, expected_revision=3, account_id="owner", frozen_definition=frozen(store)
            )


@pytest.mark.asyncio
async def test_failed_apply_transaction_does_not_persist_a_review(store, monkeypatch):
    row = await generate(store)
    test_candidate(store, row)

    def conflict(*_args, **_kwargs):
        raise StaleDraftError("concurrent draft update")

    monkeypatch.setattr(candidates, "update_draft", conflict)
    with pytest.raises(StaleDraftError):
        apply(store, row)
    store.db.rollback()
    saved = candidates.get_function_candidate(store.db, store.workspace, row.id)
    assert saved.reviewed_by is None and saved.applied_revision is None
    assert store.workspace.draft_revision == 1


def test_bounded_contract_rejects_client_pass_flags_missing_expectations_and_grouping():
    for payload in (
        {"name": "test", "query": {}, "passed": True},
        {"name": "test", "query": {}},
        {"name": "test", "query": {"group_by": ["equipment_id"]}, "expected_value": 2},
    ):
        with pytest.raises(ValidationError):
            candidates.FunctionCandidateCase.model_validate(payload)
    with pytest.raises(ValidationError):
        FunctionCandidateTestRequest(expected_revision=1, candidate_revision=1, cases=[case()] * 13)


def test_additive_candidate_migration_upgrades_and_downgrades_disposable_storage():
    path = Path(__file__).resolve().parents[1] / "alembic/versions/0036_ontology_function_candidates.py"
    spec = importlib.util.spec_from_file_location("candidate_migration", path)
    migration = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(migration)
    assert len(migration.revision) <= 32
    engine = create_engine("sqlite://")
    try:
        with engine.begin() as connection:
            with Operations.context(MigrationContext.configure(connection)):
                migration.upgrade()
                table = EnterpriseOntologyFunctionCandidate.__table__
                inspector = inspect(connection)
                assert {item["name"] for item in inspector.get_columns(table.name)} == set(table.c.keys())
                assert {item["name"] for item in inspector.get_indexes(table.name)} == {
                    "ix_ontology_function_candidates_workspace"
                }
                migration.downgrade()
                assert table.name not in inspect(connection).get_table_names()
    finally:
        engine.dispose()


@pytest.mark.asyncio
async def test_deadline_boundaries_are_tested_by_the_existing_calculation_owner(store):
    definition = OntologyDefinition.model_validate(store.workspace.draft)
    definition.metrics["open_count"].before_observation = True
    update_draft(store.db, store.workspace, definition, expected_revision=1)
    row = await generate(store)
    test_candidate(
        store,
        row,
        [
            case(0, observed_at="2026-11-02T00:00:00Z"),
            case(0, observed_at="2026-11-03T00:00:00Z"),
            case(1, observed_at="2026-11-03T00:00:01Z"),
            case(2, observed_at="2026-11-06T00:00:00Z"),
        ],
    )
    assert row.test_run["passed"]


@pytest.mark.asyncio
async def test_complete_empty_sum_is_distinct_from_zero_and_incomplete_results(store):
    definition = OntologyDefinition.model_validate(store.workspace.draft)
    definition.metrics["open_count"].aggregate = "sum"
    definition.metrics["open_count"].property = "amount"
    update_draft(store.db, store.workspace, definition, expected_revision=1)
    row = await generate(store)
    test_candidate(store, row, [case(90), case(None, filters={"equipment_id": "absent"})])
    assert row.test_run["passed"] and row.test_run["results"][1]["result"]["value"] is None
    test_candidate(store, row, [case(0, filters={"equipment_id": "absent"})])
    assert not row.test_run["passed"]


@pytest.mark.asyncio
async def test_comparison_requires_independent_complete_matching_expectations(store):
    row = await generate(store)
    query = MetricQuery(
        start="2026-11-01T00:00:00Z",
        end="2026-12-01T00:00:00Z",
        comparison={"start": "2026-10-01T00:00:00Z", "end": "2026-11-01T00:00:00Z"},
    )
    with pytest.raises(ValidationError, match="independent"):
        candidates.FunctionCandidateCase(name="Missing comparison expectation", query=query, expected_value=2)
    comparison = candidates.FunctionCandidateCase(
        name="Period comparison", query=query, expected_value=2, expected_comparison_value=0
    )
    test_candidate(store, row, [comparison])
    assert row.test_run["passed"]
    wrong = comparison.model_copy(update={"expected_comparison_value": Decimal(9)})
    test_candidate(store, row, [wrong])
    assert not row.test_run["passed"]


@pytest.mark.asyncio
async def test_source_authorization_is_rechecked_and_denials_never_record_success(store):
    row = await generate(store)
    with pytest.raises(PermissionError):
        candidates.test_function_candidate(
            store.db,
            store.workspace,
            row,
            expected_revision=1,
            candidate_revision=1,
            cases=[case()],
            account_id="denied",
        )
    assert row.test_run is None


@pytest.mark.asyncio
async def test_published_source_is_workspace_scoped_and_legacy_manual_functions_remain_usable(store):
    version = publish_version(
        store.db, store.workspace, expected_revision=1, account_id="owner", frozen_definition=frozen(store)
    )
    row = await generate(store, version_id=version.id)
    assert row.draft_revision == 1
    with pytest.raises(ValueError, match="release not found"):
        await generate(store, version_id=uuid4())
    definition = OntologyDefinition.model_validate(store.workspace.draft)
    definition.functions["legacy"] = candidates.FunctionCandidateProposal.model_validate(
        {**PROPOSAL, "function_id": "legacy"}
    ).function
    update_draft(store.db, store.workspace, definition, expected_revision=1)
    published = publish_version(
        store.db, store.workspace, expected_revision=2, account_id="owner", frozen_definition=frozen(store)
    )
    assert published.definition["functions"]["legacy"]["metric"] == "open_count"


@pytest.mark.asyncio
@pytest.mark.parametrize("with_provenance", [False, True])
async def test_generic_draft_update_cannot_bypass_candidate_tests_and_review(store, with_provenance):
    row = await generate(store)
    definition = OntologyDefinition.model_validate(store.workspace.draft)
    function = candidates.FunctionCandidateProposal.model_validate(PROPOSAL).function
    if with_provenance:
        function.generated_candidate_id = row.id
    definition.functions["open_orders"] = function
    with pytest.raises(ValueError, match="review"):
        update_draft(store.db, store.workspace, definition, expected_revision=1)
    store.db.rollback()
    assert store.workspace.draft_revision == 1


def test_api_candidate_workflow_enforces_membership_revisions_and_publisher_role(store, monkeypatch):
    monkeypatch.setattr(settings, "AUTH_MODE", "header")
    monkeypatch.setattr(settings, "LOCAL_DEV_TENANT_BOOTSTRAP_ENABLED", False)

    async def make_client():
        return Client()

    monkeypatch.setattr(routes, "create_llm_client", make_client)
    app = FastAPI()
    app.include_router(routes.router, prefix="/ontologies")
    register_exception_handlers(app)

    def database():
        with Session(store.engine) as db:
            yield db

    app.dependency_overrides[get_db] = database
    headers = {"X-Tenant-ID": str(store.workspace.tenant_id), "X-User-ID": "editor"}
    base = f"/ontologies/{store.workspace.id}"
    with TestClient(app) as client:
        request = {"expected_revision": 1, "requirement": "Count open orders"}
        assert (
            client.post(
                base + "/function-candidates/generate", json=request, headers={**headers, "X-User-ID": "viewer"}
            ).status_code
            == 403
        )
        generated = client.post(base + "/function-candidates/generate", json=request, headers=headers)
        assert generated.status_code == 201, generated.text
        row = generated.json()
        path = base + "/function-candidates/" + row["id"]
        assert client.get(base + "/function-candidates", headers=headers).json()[0]["id"] == row["id"]
        assert (
            client.post(
                path + "/review-apply", json={"expected_revision": 1, "candidate_revision": 1}, headers=headers
            ).status_code
            == 422
        )
        tested = client.post(
            path + "/tests",
            json={
                "expected_revision": 1,
                "candidate_revision": 1,
                "cases": [{"name": "Independent", "query": {}, "expected_value": 2}],
            },
            headers=headers,
        )
        assert tested.status_code == 200, tested.text
        assert tested.json()["test_run"]["passed"]
        reviewed = client.post(
            path + "/review-apply", json={"expected_revision": 1, "candidate_revision": 2}, headers=headers
        )
        assert reviewed.status_code == 200, reviewed.text
        assert reviewed.json()["draft_revision"] == 2
        assert client.post(base + "/versions", json={"expected_revision": 2}, headers=headers).status_code == 403
        published = client.post(
            base + "/versions", json={"expected_revision": 2}, headers={**headers, "X-User-ID": "owner"}
        )
        assert published.status_code == 201, published.text
        assert published.json()["definition"]["functions"]["open_orders"]["generated_candidate_id"] == row["id"]
        assert (
            client.post(
                path + "/tests",
                json={
                    "expected_revision": 1,
                    "candidate_revision": 2,
                    "cases": [{"name": "Forged", "query": {}, "expected_value": 2, "passed": True}],
                },
                headers=headers,
            ).status_code
            == 422
        )
        assert (
            client.get(base + "/function-candidates", headers={**headers, "X-Tenant-ID": str(uuid4())}).status_code
            == 403
        )


@pytest.mark.asyncio
async def test_saved_test_results_follow_reader_identity_and_current_source_access(store, monkeypatch):
    row = await generate(store)
    test_candidate(store, row)
    monkeypatch.setattr(settings, "AUTH_MODE", "header")
    monkeypatch.setattr(settings, "LOCAL_DEV_TENANT_BOOTSTRAP_ENABLED", False)
    app = FastAPI()
    app.include_router(routes.router, prefix="/ontologies")
    register_exception_handlers(app)
    app.dependency_overrides[get_db] = lambda: store.db
    headers = {"X-Tenant-ID": str(store.workspace.tenant_id), "X-User-ID": "editor"}
    path = f"/ontologies/{store.workspace.id}/function-candidates"
    with TestClient(app) as client:
        own = client.get(path, headers=headers)
        assert own.status_code == 200
        assert own.json()[0]["test_run"]["results"][0]["result"]["value"] == 2
        other = client.get(path, headers={**headers, "X-User-ID": "owner"})
        assert other.status_code == 200
        assert other.json()[0]["test_run"] is None
        assert other.json()[0]["test_run_restricted"]

        def revoked(*args, **kwargs):
            raise PermissionError("Source permission was revoked")

        monkeypatch.setattr(candidates, "preview_bindings", revoked)
        revoked_view = client.get(path, headers=headers)
        assert revoked_view.status_code == 200
        assert revoked_view.json()[0]["test_run"] is None
        assert revoked_view.json()[0]["test_run_restricted"]


@pytest.mark.asyncio
async def test_review_requires_tests_in_the_reviewers_own_data_scope(store):
    row = await generate(store)
    test_candidate(store, row)
    with pytest.raises(ValueError, match="own data scope"):
        candidates.review_apply_function_candidate(
            store.db, store.workspace, row, expected_revision=1,
            candidate_revision=row.candidate_revision, account_id="owner",
        )
