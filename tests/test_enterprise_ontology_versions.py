import os
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier
from uuid import uuid4

import pytest
from sqlalchemy import create_engine, select
from sqlalchemy.orm import Session

from app.api.v1.knowledge_graph import enterprise_ontology as routes
from app.models.knowledge_graph.enterprise_ontology import EnterpriseOntology, EnterpriseOntologyVersion
from app.rag.kg.enterprise_ontology.definition import load_ontology_definition
from app.rag.kg.enterprise_ontology.versions import (
    StaleDraftError,
    create_ontology,
    get_ontology,
    publish_version,
    update_draft,
)
from tests.test_enterprise_ontology_activation import activation as activation
from tests.test_enterprise_ontology_preview import MODEL


def test_published_version_is_immutable_and_tenant_scoped():
    engine = create_engine("sqlite://")
    EnterpriseOntology.__table__.create(engine)
    EnterpriseOntologyVersion.__table__.create(engine)
    tenant_id = uuid4()
    definition = load_ontology_definition(MODEL, format="yaml")
    with Session(engine, expire_on_commit=False) as db:
        workspace = create_ontology(db, tenant_id, definition, account_id="editor")
        assert get_ontology(db, uuid4(), workspace.id) is None
        first = publish_version(db, workspace, expected_revision=1, account_id="publisher")
        assert publish_version(db, workspace, expected_revision=1, account_id="publisher").id == first.id
        payload = definition.model_dump(mode="json", by_alias=True)
        payload["object_types"]["work_order"]["label"] = "维修工单"
        updated = type(definition).model_validate(payload)
        update_draft(db, workspace, updated, expected_revision=1)
        with pytest.raises(StaleDraftError):
            publish_version(db, workspace, expected_revision=1, account_id="publisher")
        second = publish_version(db, workspace, expected_revision=2, account_id="publisher")
        assert second.number == 2
        assert second.definition["object_types"]["work_order"]["label"] == "维修工单"
        assert first.definition["object_types"]["work_order"]["label"] == "工单"


@pytest.mark.parametrize("requested", [1, 2])
def test_publishing_uses_the_revision_that_was_actually_preflighted(activation, monkeypatch, requested):
    db, client, _, workspace = activation
    path = f"/api/v1/kg/ontologies/{workspace.id}/versions"
    checked = []

    def preflight(_db, *, definition, **_scope):
        checked.append(definition.object_types["work_order"].label)
        with Session(db.get_bind()) as editor:
            current = editor.get(EnterpriseOntology, workspace.id)
            changed = load_ontology_definition(MODEL.replace("label: 工单", "label: 复核工单"), format="yaml")
            update_draft(editor, current, changed, expected_revision=1)
        return []

    monkeypatch.setattr(routes, "preview_bindings", preflight)
    response = client.post(path, json={"expected_revision": requested})
    assert response.status_code == 409, response.text
    assert checked == (["工单"] if requested == 1 else [])
    assert client.get(path).json() == []


def test_retrying_publish_on_an_old_session_never_freezes_the_old_definition(activation):
    db, _, dataset, workspace = activation
    with Session(db.get_bind()) as editor:
        current = editor.get(EnterpriseOntology, workspace.id)
        changed = load_ontology_definition(MODEL.replace("label: 工单", "label: 新工单"), format="yaml")
        update_draft(editor, current, changed, expected_revision=1)
    assert workspace.draft_revision == 1
    version = routes.publish_version_route(
        workspace.id, routes.OntologyPublishRequest(expected_revision=2), db, dataset.tenant_id, "reviewer"
    )
    assert version.draft_revision == 2
    assert version.definition["object_types"]["work_order"]["label"] == "新工单"


@pytest.mark.skipif(os.getenv("RAGVIA_ONTOLOGY_POSTGRES") != "1", reason="Needs isolated local PostgreSQL")
def test_postgres_two_editors_and_concurrent_publishers_see_one_consistent_release(record_property):
    from scripts.perf.pstack_ontology_chain_bench import ACTOR, TENANT
    from scripts.perf.pstack_ontology_evidence_bench import WORKSPACE, seed
    from scripts.perf.pstack_wave5_bench import isolated_database

    with isolated_database("ragvia-local-preview-postgres-recovery", 55590) as (engine, cleanup):
        seed(engine, 1)
        editors = Barrier(2, timeout=20)

        def edit(label):
            with Session(engine) as db:
                workspace = get_ontology(db, TENANT, WORKSPACE)
                draft = load_ontology_definition(MODEL.replace("label: 工单", "label: " + label), format="yaml")
                editors.wait()
                try:
                    update_draft(db, workspace, draft, expected_revision=1)
                except StaleDraftError:
                    return None
                return label

        with ThreadPoolExecutor(max_workers=2) as pool:
            results = list(pool.map(edit, ["甲工单", "乙工单"]))
        [winner] = [item for item in results if item]
        publish = Barrier(4, timeout=20)

        def release(_):
            with Session(engine, expire_on_commit=False) as db:
                workspace = get_ontology(db, TENANT, WORKSPACE)
                publish.wait()
                version = publish_version(db, workspace, expected_revision=2, account_id=ACTOR)
                return version.id, version.number, version.definition["object_types"]["work_order"]["label"]

        with ThreadPoolExecutor(max_workers=4) as pool:
            versions = list(pool.map(release, range(4)))
        assert len(set(versions)) == 1
        assert versions[0][1:] == (2, winner)
        with Session(engine) as db:
            releases = list(db.scalars(select(EnterpriseOntologyVersion).order_by(EnterpriseOntologyVersion.number)))
            assert [item.draft_revision for item in releases] == [1, 2]
            assert releases[1].id == versions[0][0]
        record_property("successful_saves", sum(item is not None for item in results))
        record_property("published_ids", len(set(versions)))
        assert engine.pool.checkedout() == 0
    assert cleanup["dropped"]
