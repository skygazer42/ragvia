"""Review status, dependency scope and publication of saved function candidates."""

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from sqlalchemy import event
from sqlalchemy.orm import Session

from app.api.v1.knowledge_graph import enterprise_ontology as routes
from app.infrastructure.config import settings
from app.infrastructure.database.connection import get_db
from app.infrastructure.exceptions import register_exception_handlers
from app.rag.kg.enterprise_ontology import function_candidates as candidates
from app.rag.kg.enterprise_ontology.definition import OntologyDefinition
from app.rag.kg.enterprise_ontology.versions import get_ontology, publish_version, update_draft
from tests.test_enterprise_ontology_function_candidates import (
    PROPOSAL,
    Client,
    apply,
    frozen,
    generate,
)
from tests.test_enterprise_ontology_function_candidates import store as store
from tests.test_enterprise_ontology_function_candidates import (
    test_candidate as run_cases,
)


@pytest.fixture
def listing(store, monkeypatch):
    monkeypatch.setattr(settings, "AUTH_MODE", "header")
    monkeypatch.setattr(settings, "LOCAL_DEV_TENANT_BOOTSTRAP_ENABLED", False)
    app = FastAPI()
    app.include_router(routes.router, prefix="/ontologies")
    register_exception_handlers(app)
    app.dependency_overrides[get_db] = lambda: store.db
    path = f"/ontologies/{store.workspace.id}/function-candidates"
    with TestClient(app) as client:

        def read(user="editor"):
            result = client.get(path, headers={"X-Tenant-ID": str(store.workspace.tenant_id), "X-User-ID": user})
            assert result.status_code == 200, result.text
            return result.json()

        yield read


@pytest.mark.asyncio
async def test_unrelated_edit_does_not_invalidate_an_already_publishable_review(store, listing):
    row = await generate(store)
    run_cases(store, row)
    apply(store, row)
    definition = OntologyDefinition.model_validate(store.workspace.draft)
    definition.object_types["equipment"].label = "New display label"
    update_draft(store.db, store.workspace, definition, expected_revision=2)
    version = publish_version(
        store.db, store.workspace, expected_revision=3, account_id="owner", frozen_definition=frozen(store)
    )
    assert version.definition["functions"]["open_orders"]["generated_candidate_id"] == str(row.id)
    [view] = listing()
    assert view["applied_revision"] == 2 and view["stale"] is False
    changed = OntologyDefinition.model_validate(store.workspace.draft)
    changed.metrics["open_count"].required_filters["status"] = "CLOSED"
    update_draft(store.db, store.workspace, changed, expected_revision=3)
    [view] = listing()
    assert view["stale"] and view["test_run"] is None


@pytest.mark.asyncio
async def test_listing_refreshes_changes_committed_by_another_editor(store, listing):
    row = await generate(store)
    run_cases(store, row)
    assert listing()[0]["test_run"]["passed"]
    with Session(store.engine) as writer:
        workspace = get_ontology(writer, store.workspace.tenant_id, store.workspace.id)
        candidate = candidates.get_function_candidate(writer, workspace, row.id)
        candidates.edit_function_candidate(
            writer,
            workspace,
            candidate,
            expected_revision=1,
            candidate_revision=candidate.candidate_revision,
            proposal=candidates.FunctionCandidateProposal.model_validate(
                {**PROPOSAL, "explanation": "New explanation"}
            ),
        )
    [view] = listing()
    assert view["explanation"] == "New explanation" and view["test_run"] is None


@pytest.mark.asyncio
async def test_listing_checks_one_source_snapshot_per_request_and_rechecks_on_the_next(
    store, listing, monkeypatch, record_property
):
    for i in range(12):
        row = await generate(store, Client({**PROPOSAL, "function_id": f"orders_{i}"}))
        run_cases(store, row)
    preflight = candidates.preview_bindings
    inspections = []

    def inspect_source(db, **options):
        inspections.append(options["account_id"])
        return preflight(db, **options)

    monkeypatch.setattr(candidates, "preview_bindings", inspect_source)
    rows = listing()
    assert len(rows) == 12 and all(r["test_run"]["passed"] for r in rows)
    record_property("candidate_listing_binding_checks", len(inspections))
    assert inspections == ["editor"]
    assert all(r["test_run_restricted"] and r["test_run"] is None for r in listing("owner"))
    assert inspections == ["editor"]
    store.controls.revision = "schema-2"
    assert all(r["test_run_restricted"] and r["test_run"] is None for r in listing())
    assert inspections == ["editor", "editor"]


@pytest.mark.asyncio
async def test_publishing_many_approved_functions_does_not_query_each_receipt_separately(store, record_property):
    for i in range(12):
        row = await generate(store, Client({**PROPOSAL, "function_id": f"orders_{i}"}))
        run_cases(store, row)
        apply(store, row)
    definition = frozen(store)
    statements = []

    def record(_conn, _cursor, sql, *_args):
        if sql.lstrip().startswith("SELECT") and "enterprise_ontology_function_candidates" in sql:
            statements.append(sql)

    event.listen(store.engine, "before_cursor_execute", record)
    try:
        published = publish_version(
            store.db, store.workspace, expected_revision=13, account_id="owner", frozen_definition=definition
        )
    finally:
        event.remove(store.engine, "before_cursor_execute", record)
    assert len(published.definition["functions"]) == 12
    record_property("candidate_publish_selects", len(statements))
    assert len(statements) == 1
