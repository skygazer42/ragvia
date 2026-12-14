"""Action replays and workflow status when business receipts arrive out of order."""

import os
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier
from uuid import uuid4

import httpx
import pytest
from fastapi import HTTPException
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.models.knowledge_graph.enterprise_ontology import (
    EnterpriseOntologyActionRequest,
    EnterpriseOntologyWorkflowRequest,
)
from app.rag.kg.enterprise_ontology import action_workflows, actions
from app.rag.kg.enterprise_ontology.definition import OntologyDefinition
from tests.test_enterprise_ontology_actions import _mock_target, _receipt
from tests.test_enterprise_ontology_actions import saved_action as saved_action


def _definition():
    return OntologyDefinition.model_validate(
        {
            "schema_version": 1,
            "ontology": "maintenance",
            "object_types": {"order": {"key": ["id"], "properties": {"id": "string"}}},
            "bindings": [
                {
                    "object_type": "order",
                    "role": "primary",
                    "asset_id": "fixture",
                    "identity_columns": ["id"],
                    "columns": {"id": "id"},
                }
            ],
            "actions": {name: {"object_type": "order", "target": "maintenance"} for name in ("close_order", "notify")},
            "action_workflows": {"finish": {"actions": ["close_order", "notify"]}},
        }
    )


@pytest.mark.parametrize("outcome", ["succeeded", "failed"])
@pytest.mark.parametrize("stale", ["submitted", "opposite", "other_receipt"])
def test_terminal_receipt_cannot_regress_while_waiting_for_sync(saved_action, monkeypatch, outcome, stale):
    advance, request_id, _ = saved_action
    receipt = {**_receipt(request_id), "status": outcome}
    later = {**receipt, "sync_status": "synced"}
    if stale == "submitted":
        later["status"] = "submitted"
    elif stale == "opposite":
        later["status"] = "failed" if outcome == "succeeded" else "succeeded"
    else:
        later["receipt_id"] = "unrelated"
    replies = iter([receipt, later, {**receipt, "sync_status": "synced"}])
    calls = []

    def respond(request):
        calls.append(request.method)
        return httpx.Response(200, json=next(replies))

    _mock_target(monkeypatch, respond)
    original = advance("execute")
    assert original.state == outcome and original.receipt.sync_status == "pending"
    assert advance("receipt") == original
    assert advance("execute") == original
    synced = advance("receipt")
    assert synced.state == outcome and synced.receipt.sync_status == "synced"
    assert calls == ["POST", "GET", "GET"]


def test_session_that_previously_read_ready_does_not_dispatch_a_second_time(saved_action, monkeypatch):
    advance, request_id, engine = saved_action
    calls = []

    def respond(request):
        calls.append(request.headers["Idempotency-Key"])
        return httpx.Response(200, json=_receipt(request_id))

    _mock_target(monkeypatch, respond)
    with Session(engine, expire_on_commit=False) as old:
        ready = old.scalar(select(EnterpriseOntologyActionRequest))
        old.commit()
        assert ready.state == "ready"
        result = advance("execute")
        replay = actions.advance_action(
            old,
            tenant_id=ready.tenant_id,
            account_id=ready.owner_id,
            definition=_definition(),
            version_id=ready.version_id,
            request_id=request_id,
            authorization="Bearer fixture",
            operation="execute",
        )
    assert replay == result
    assert calls == [str(request_id)]


def test_completed_execute_response_settles_a_concurrent_submitted_receipt(saved_action, monkeypatch):
    advance, request_id, _ = saved_action

    def respond(request):
        if request.method == "GET":
            return httpx.Response(200, json={**_receipt(request_id), "status": "submitted"})
        assert advance("receipt").state == "submitted"
        return httpx.Response(200, json={**_receipt(request_id), "sync_status": "synced"})

    _mock_target(monkeypatch, respond)
    result = advance("execute")
    assert result.state == "succeeded" and result.receipt.sync_status == "synced"
    assert advance("execute") == result


@pytest.mark.parametrize("status", ["succeeded", "failed"])
@pytest.mark.parametrize("sync", ["synced", "failed"])
def test_execute_settles_the_same_pending_terminal_receipt(saved_action, monkeypatch, status, sync):
    advance, request_id, _ = saved_action
    terminal = {**_receipt(request_id), "status": status}
    requests = []

    def respond(request):
        requests.append(request.method)
        if request.method == "GET":
            return httpx.Response(200, json=terminal)
        first = advance("receipt")
        assert first.state == status and first.receipt.sync_status == "pending"
        return httpx.Response(200, json={**terminal, "sync_status": sync})

    _mock_target(monkeypatch, respond)
    settled = advance("execute")
    assert settled.state == status and settled.receipt.sync_status == sync
    assert advance("receipt") == settled
    assert requests == ["POST", "GET"]


@pytest.fixture
def workflow_operation(saved_action):
    _, _, engine = saved_action
    EnterpriseOntologyWorkflowRequest.__table__.create(engine)
    definition = _definition()
    identity = uuid4()
    with Session(engine, expire_on_commit=False) as db:
        existing = db.scalar(select(EnterpriseOntologyActionRequest))
        tenant, version = existing.tenant_id, existing.version_id
        workflow = action_workflows.create_workflow(
            db,
            tenant_id=tenant,
            account_id="operator",
            version_id=version,
            workflow_id="finish",
            definition=definition,
            inputs=action_workflows.WorkflowInput(
                request_id=identity, steps=[action_workflows.WorkflowStepInput(key={"id": "WO-01"}) for _ in range(2)]
            ),
        )

    def perform(operation, step=0):
        with Session(engine, expire_on_commit=False) as db:
            row = action_workflows.read_workflow(db, tenant, "operator", version, identity, lock=True)
            return action_workflows.advance_workflow(
                db,
                row,
                account_id="operator",
                definition=definition,
                operation=operation,
                step_index=step,
                authorization="Bearer fixture",
            )

    return workflow, perform


def test_workflow_return_after_dispatch_observes_concurrent_cancellation(workflow_operation, monkeypatch):
    workflow, perform = workflow_operation

    def respond(request):
        assert perform("cancel").canceled
        return httpx.Response(200, json=_receipt(workflow.steps[0].inputs.request_id))

    _mock_target(monkeypatch, respond)
    assert perform("preview").steps[0].action.state == "ready"
    result = perform("execute")
    assert result.steps[0].action.state == "succeeded"
    assert result.canceled
    assert perform("cancel") == result
    with pytest.raises(HTTPException) as error:
        perform("preview", 1)
    assert error.value.status_code == 409


@pytest.mark.parametrize("wrong_step", [0, 7])
def test_stale_workflow_page_cannot_cancel_a_different_step(workflow_operation, monkeypatch, wrong_step):
    workflow, perform = workflow_operation
    request_id = workflow.steps[0].inputs.request_id
    _mock_target(monkeypatch, lambda _: httpx.Response(200, json=_receipt(request_id)))
    assert perform("preview").current_step == 0
    assert perform("execute").current_step == 1
    with pytest.raises(HTTPException) as error:
        perform("cancel", wrong_step)
    assert error.value.status_code == 409
    assert perform("preview", 1).steps[1].action.state == "ready"
    stopped = perform("cancel", 1)
    assert stopped.canceled
    assert perform("cancel", 1) == stopped
    assert perform("receipt", 0).steps[0].action.state == "succeeded"
    with pytest.raises(HTTPException, match="canceled"):
        perform("execute", 1)


@pytest.mark.skipif(os.getenv("RAGVIA_ONTOLOGY_POSTGRES") != "1", reason="Needs isolated local PostgreSQL")
def test_six_concurrent_execute_requests_dispatch_once_with_preloaded_ready_rows(monkeypatch, record_property):
    from app.infrastructure.config import settings
    from scripts.perf.pstack_ontology_chain_bench import ACTOR, TENANT
    from scripts.perf.pstack_ontology_evidence_bench import VERSION, seed
    from scripts.perf.pstack_wave5_bench import isolated_database

    definition = _definition()
    request_id = uuid4()
    calls = []
    barrier = Barrier(6, timeout=30)
    monkeypatch.setattr(settings, "ONTOLOGY_ACTION_TARGETS", {str(TENANT): {"maintenance": "http://target.test"}})
    monkeypatch.setattr(actions, "read_business_object", lambda *_args, **_kwargs: None)

    def respond(request):
        assert request.url.path == "/execute"
        calls.append(request.headers["Idempotency-Key"])
        return httpx.Response(200, json={**_receipt(request_id), "sync_status": "synced"})

    _mock_target(monkeypatch, respond)
    with isolated_database("ragvia-local-preview-postgres-recovery", 55590) as (engine, cleanup):
        seed(engine, 1)
        EnterpriseOntologyActionRequest.__table__.create(engine)
        with Session(engine) as db:
            actions.prepare_action(
                db,
                tenant_id=TENANT,
                account_id=ACTOR,
                definition=definition,
                version_id=VERSION,
                action_id="close_order",
                inputs=actions.ActionInput(request_id=request_id, key={"id": "WO-01"}),
                authorization="Bearer fixture",
            )

        def execute(_index):
            with Session(engine, expire_on_commit=False) as db:
                row = db.get(EnterpriseOntologyActionRequest, (TENANT, request_id))
                assert row.state == "ready"
                db.commit()
                barrier.wait()
                return actions.advance_action(
                    db,
                    tenant_id=TENANT,
                    account_id=ACTOR,
                    definition=definition,
                    version_id=VERSION,
                    request_id=row.request_id,
                    operation="execute",
                    authorization="Bearer fixture",
                )

        with ThreadPoolExecutor(max_workers=barrier.parties) as workers:
            views = list(workers.map(execute, range(barrier.parties)))
        record_property("execute_requests", len(views))
        record_property("target_dispatches", len(calls))
        assert calls == [str(request_id)]
        assert all(v.state in {"dispatching", "succeeded"} for v in views)
        assert any(v.state == "succeeded" for v in views)
        with Session(engine) as db:
            final = db.get(EnterpriseOntologyActionRequest, (TENANT, request_id))
            assert final.state == "succeeded" and final.receipt["request_id"] == str(request_id)
        assert engine.pool.checkedout() == 0
    assert cleanup["dropped"]
