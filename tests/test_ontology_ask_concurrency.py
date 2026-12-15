"""Published questions must not starve unrelated requests or retain obsolete scopes."""

import asyncio
from datetime import UTC, datetime
from threading import Event

import pytest
from fastapi import HTTPException
from sqlalchemy.orm import Session

from app.api.v1.knowledge_graph import enterprise_ontology as routes
from app.models.identity.workspaces import TenantMember
from app.models.knowledge_graph.enterprise_ontology import EnterpriseOntologyDataset
from app.rag.kg.enterprise_ontology import metrics
from app.rag.kg.enterprise_ontology.consumption import OntologyQuestion
from tests.test_enterprise_ontology_multi_assets import registered_sources as registered_sources
from tests.test_ontology_data_history import ledger as ledger


@pytest.mark.asyncio
@pytest.mark.parametrize("cancel", [False, True])
async def test_a_slow_metric_keeps_the_event_loop_available_and_joins_on_cancel(ledger, monkeypatch, cancel):
    source, version = ledger
    entered = asyncio.Event()
    release = Event()
    finished = Event()
    loop = asyncio.get_running_loop()
    query = metrics.run_table_query

    def slow_query(**kwargs):
        loop.call_soon_threadsafe(entered.set)
        try:
            assert release.wait(2), "A synchronous query blocked the event loop"
            return query(**kwargs)
        finally:
            finished.set()

    class Planner:
        async def chat_with_schema(self, *_args, **_kwargs):
            return {"metric_id": "revenue"}

        async def aclose(self):
            pass

    async def create_client():
        return Planner()

    monkeypatch.setattr(metrics, "run_table_query", slow_query)
    monkeypatch.setattr(routes, "create_llm_client", create_client)
    request = OntologyQuestion(question="核对台账收入")
    task = asyncio.create_task(
        routes.ask_ontology_route(version.ontology_id, version.id, request, source.db, source.tenant_id, "reader")
    )
    try:
        await asyncio.wait_for(entered.wait(), 6)
        if cancel:
            task.cancel()
            await asyncio.sleep(0)
        waiting_for_query = not finished.is_set() and not task.done()
    finally:
        release.set()
    if cancel:
        with pytest.raises(asyncio.CancelledError):
            await task
    else:
        answer = await task
        assert answer.metric.complete and answer.metric.value == 37
    assert waiting_for_query and finished.is_set()


@pytest.mark.asyncio
async def test_member_withdrawal_while_planning_prevents_execution(ledger, monkeypatch):
    source, version = ledger
    tenant_id, ontology_id, version_id = source.tenant_id, version.ontology_id, version.id
    engine = source.db.get_bind()
    source.db.rollback()

    class Planner:
        async def chat_with_schema(self, *_args, **_kwargs):
            assert not request_db.in_transaction()
            with Session(engine) as db:
                member = db.query(TenantMember).filter_by(tenant_id=tenant_id, user_id="reader").one()
                member.is_active = False
                db.commit()
            return {"metric_id": "revenue"}

        async def aclose(self):
            pass

    async def create_client():
        return Planner()

    monkeypatch.setattr(routes, "create_llm_client", create_client)
    request = OntologyQuestion(question="核对台账收入")
    with Session(engine) as request_db, pytest.raises(HTTPException) as error:
        await routes.ask_ontology_route(ontology_id, version_id, request, request_db, tenant_id, "reader")
    assert error.value.status_code == 403


@pytest.mark.asyncio
@pytest.mark.parametrize("use_dataset_route", [False, True])
async def test_binding_removed_while_planning_cannot_answer_from_detached_release(
    ledger, monkeypatch, use_dataset_route
):
    source, version = ledger
    engine = source.db.get_bind()
    dataset_id = source.dataset.id
    EnterpriseOntologyDataset.__table__.create(engine)
    source.db.add(
        EnterpriseOntologyDataset(
            tenant_id=source.tenant_id,
            dataset_id=dataset_id,
            version_id=version.id,
            updated_by="owner",
            updated_at=datetime.now(UTC),
        )
    )
    source.db.commit()

    class Planner:
        async def chat_with_schema(self, *_args, **_kwargs):
            with Session(engine) as writer:
                writer.delete(writer.get(EnterpriseOntologyDataset, dataset_id))
                writer.commit()
            return {"metric_id": "revenue"}

        async def aclose(self):
            pass

    async def create_client():
        return Planner()

    monkeypatch.setattr(routes, "create_llm_client", create_client)
    request = OntologyQuestion(question="核对台账收入", dataset_ids=[dataset_id])
    with Session(engine) as db, pytest.raises(HTTPException) as error:
        if use_dataset_route:
            await routes.ask_dataset_ontology_route(dataset_id, request, db, source.tenant_id, "reader")
        else:
            await routes.ask_from_datasets_route(request, db, source.tenant_id, "reader")
    assert error.value.status_code == 409
