"""Dataset binding must survive a disconnected browser and preserve the previous version."""

import asyncio
from datetime import UTC, datetime, timedelta
from uuid import uuid4

import pytest
from fastapi import BackgroundTasks

from app.models.identity.workspaces import TenantMember
from app.models.knowledge_graph.enterprise_ontology import EnterpriseOntologyDocument
from app.rag.kg.enterprise_ontology import binding_jobs
from app.rag.kg.enterprise_ontology.preview import ChunkPreview
from app.rag.kg.enterprise_ontology.versions import publish_version
from tests.test_enterprise_ontology_activation import _active_url, _chunk, _document
from tests.test_enterprise_ontology_activation import activation as activation


def test_binding_start_returns_before_work_and_duplicate_clicks_reattach(activation, monkeypatch):
    db, client, dataset, workspace = activation
    version = publish_version(db, workspace, expected_revision=1, account_id="reviewer")
    url = f"/api/v1/kg/ontologies/{workspace.id}/versions/{version.id}/datasets/{dataset.id}/bind-jobs"
    scheduled = []
    monkeypatch.setattr(BackgroundTasks, "add_task", lambda self, *args: scheduled.append(args))
    response = client.post(url)
    assert response.status_code == 202, response.text
    job = response.json()
    assert job["state"] == "running"
    assert client.get(_active_url(dataset)).json()["version_id"] is None
    assert client.post(url).json()["id"] == job["id"]
    assert len(scheduled) == 1
    assert client.get(url + "/" + str(uuid4())).status_code == 404


def test_retry_prepares_only_unfinished_documents(activation, monkeypatch):
    db, client, dataset, workspace = activation
    version = publish_version(db, workspace, expected_revision=1, account_id="reviewer")
    url = f"/api/v1/kg/ontologies/{workspace.id}/versions/{version.id}/datasets/{dataset.id}/bind-jobs"
    for _ in range(2):
        _chunk(db, _document(db, dataset), 0, "approved")
    db.commit()
    seen = []

    class Model:
        async def aclose(self):
            pass

    async def create_client():
        return Model()

    async def extract(definition, chunks, *, llm_client):
        seen.append(chunks[0].document_id)
        if len(seen) == 2:
            raise ValueError("bad response")
        return [ChunkPreview(document_id=c.document_id, chunk_id=c.id, page=None) for c in chunks]

    monkeypatch.setattr(binding_jobs, "create_llm_client", create_client)
    monkeypatch.setattr(binding_jobs, "preview_ontology_extraction", extract)
    first = client.post(url).json()
    failed = client.get(url + "/" + first["id"]).json()
    assert (failed["state"], failed["total"], failed["prepared"]) == ("failed", 2, 1)
    assert client.get(_active_url(dataset)).json()["version_id"] is None
    second = client.post(url).json()
    done = client.get(url + "/" + second["id"]).json()
    assert (done["state"], done["prepared"], done["reused"]) == ("succeeded", 2, 1)
    assert seen[0] != seen[1] == seen[2]
    assert client.get(_active_url(dataset)).json()["version_id"] == str(version.id)


def test_revoked_publisher_cannot_activate_pending_job(activation):
    db, client, dataset, workspace = activation
    version = publish_version(db, workspace, expected_revision=1, account_id="reviewer")
    target = binding_jobs.BindingTarget(dataset.tenant_id, "reviewer", workspace.id, version.id, dataset.id)
    job, _, previous = binding_jobs.start_binding(db, target)
    db.query(TenantMember).filter_by(user_id="reviewer").update({"role": "normal"})
    db.commit()
    asyncio.run(binding_jobs.run_binding_job(db.get_bind(), target, job.id, previous))
    db.refresh(job)
    assert job.state == "failed"
    assert client.get(_active_url(dataset)).json()["version_id"] is None


def test_expired_worker_must_not_revive_a_job_after_clients_saw_a_conflict(activation):
    db, client, dataset, workspace = activation
    version = publish_version(db, workspace, expected_revision=1, account_id="reviewer")
    target = binding_jobs.BindingTarget(dataset.tenant_id, "reviewer", workspace.id, version.id, dataset.id)
    job, _, previous = binding_jobs.start_binding(db, target)
    job.updated_at = datetime.now(UTC) - timedelta(hours=1)
    db.commit()
    url = f"/api/v1/kg/ontologies/{workspace.id}/versions/{version.id}/datasets/{dataset.id}/bind-jobs/{job.id}"
    assert client.get(url).status_code == 409
    asyncio.run(binding_jobs.run_binding_job(db.get_bind(), target, job.id, previous))
    assert client.get(_active_url(dataset)).json()["version_id"] is None


def test_replayed_completion_never_reactivates_a_cleared_binding(activation):
    db, client, dataset, workspace = activation
    version = publish_version(db, workspace, expected_revision=1, account_id="reviewer")
    target = binding_jobs.BindingTarget(dataset.tenant_id, "reviewer", workspace.id, version.id, dataset.id)
    job, _, previous = binding_jobs.start_binding(db, target)
    asyncio.run(binding_jobs.run_binding_job(db.get_bind(), target, job.id, previous))
    assert client.get(_active_url(dataset)).json()["version_id"] == str(version.id)
    assert client.delete(_active_url(dataset)).status_code == 200
    asyncio.run(binding_jobs.run_binding_job(db.get_bind(), target, job.id, previous))
    assert client.get(_active_url(dataset)).json()["version_id"] is None
    db.refresh(job)
    assert job.state == "succeeded"


@pytest.mark.parametrize("interruption", ["expired", "unbound"])
def test_interrupted_extraction_cannot_save_or_activate(activation, monkeypatch, interruption):
    db, client, dataset, workspace = activation
    version = publish_version(db, workspace, expected_revision=1, account_id="reviewer")
    _chunk(db, _document(db, dataset), 0, "approved")
    db.commit()
    target = binding_jobs.BindingTarget(dataset.tenant_id, "reviewer", workspace.id, version.id, dataset.id)
    job, _, previous = binding_jobs.start_binding(db, target)

    class Client:
        async def aclose(self):
            pass

    async def create_client():
        return Client()

    async def delayed_extract(definition, chunks, *, llm_client):
        if interruption == "unbound":
            assert client.delete(_active_url(dataset)).status_code == 200
        else:
            job.updated_at = datetime.now(UTC) - timedelta(hours=1)
            db.commit()
        return [ChunkPreview(document_id=c.document_id, chunk_id=c.id, page=None) for c in chunks]

    monkeypatch.setattr(binding_jobs, "create_llm_client", create_client)
    monkeypatch.setattr(binding_jobs, "preview_ontology_extraction", delayed_extract)
    asyncio.run(binding_jobs.run_binding_job(db.get_bind(), target, job.id, previous))
    assert db.query(EnterpriseOntologyDocument).count() == 0
    assert client.get(_active_url(dataset)).json()["version_id"] is None
    if interruption == "unbound":
        db.refresh(job)
        assert job.state == "failed" and job.prepared == 0
