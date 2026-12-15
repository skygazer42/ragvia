"""Versioned snapshots use immutable files and the reader's current access scope."""

import os
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from datetime import UTC, datetime, timedelta
from threading import Barrier
from uuid import UUID, uuid4

import pytest
from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient
from sqlalchemy.orm import Session

from app.api.v1.knowledge_graph import enterprise_ontology as routes
from app.infrastructure.config import settings
from app.infrastructure.database.connection import get_db
from app.infrastructure.exceptions import register_exception_handlers
from app.models.datasets.records import Dataset
from app.models.identity.workspaces import TenantMember
from app.models.knowledge_graph.enterprise_ontology import (
    EnterpriseOntology,
    EnterpriseOntologyDataSnapshot,
    EnterpriseOntologyFunctionCandidate,
    EnterpriseOntologyVersion,
)
from app.rag.kg.enterprise_ontology import consumption, data_history
from app.rag.kg.enterprise_ontology.definition import OntologyDefinition
from app.rag.kg.enterprise_ontology.suggestions import available_asset_columns
from app.rag.kg.enterprise_ontology.versions import create_ontology, publish_version
from app.services.tables.store_paths import table_store_path
from tests.test_enterprise_ontology_multi_assets import registered_sources as registered_sources

WHEN = datetime(2026, 11, 20, tzinfo=UTC)


@pytest.fixture
def ledger(registered_sources):
    source = registered_sources
    for table in (
        EnterpriseOntology,
        EnterpriseOntologyVersion,
        EnterpriseOntologyDataSnapshot,
        EnterpriseOntologyFunctionCandidate,
    ):
        table.__table__.create(source.db.get_bind())
    source.db.add(TenantMember(tenant_id=source.tenant_id, user_id="owner", role="owner"))
    source.db.commit()
    source.opt_in()
    source.freeze()
    model = source.definition.model_dump(mode="json", by_alias=True)
    model["metrics"]["revenue"]["allowed_filters"].append("id")
    model["named_queries"] = {
        "total": {
            "label": "合计",
            "description": "合计",
            "objects": ["order"],
            "sql": 'SELECT SUM(amount) FROM "order"',
        }
    }
    source.definition = OntologyDefinition.model_validate(model)
    workspace = create_ontology(source.db, source.tenant_id, source.definition, account_id="owner")
    version = publish_version(
        source.db, workspace, expected_revision=1, account_id="owner", frozen_definition=source.definition
    )
    return source, version


def capture(ledger, instant=WHEN, request_id=None):
    source, version = ledger
    return data_history.capture_data_snapshot(
        source.db,
        tenant_id=source.tenant_id,
        account_id="owner",
        version=version,
        request_id=request_id or uuid4(),
        label="十一月台账",
        observed_at=instant,
    )


def read(ledger, identifier, **selection):
    source, version = ledger
    return consumption.execute_question_plan(
        source.db,
        tenant_id=source.tenant_id,
        account_id="reader",
        definition=source.definition,
        version_id=version.id,
        request=consumption.OntologyQuestion(question="核对台账", snapshot_id=identifier),
        plan=consumption.QuestionPlan(**selection),
    )


def test_pinned_metrics_relations_queries_and_functions_survive_new_rows(ledger):
    source, version = ledger
    first = capture(ledger)
    assert first.table_count == 2 and first.observed_at == WHEN
    source.replay(identity="D")
    second = capture(ledger, WHEN + timedelta(days=1))
    assert source.metric().value == 44
    assert read(ledger, first.id, metric_id="revenue").metric.value == 37
    assert read(ledger, second.id, metric_id="revenue").metric.value == 44
    assert read(ledger, first.id, function_id="total_revenue").function.result.value == 37
    assert read(ledger, first.id, query_ids=["total"]).queries[0].rows == [[37]]
    historical = read(
        ledger,
        first.id,
        object_type="order",
        business_key="A",
        include_object=True,
        relation_id="same_customer",
        rule_id="over_limit",
    )
    assert historical.snapshot == first and historical.object.key == {"id": "A"}
    assert {row.key["id"] for row in historical.related.objects} == {"A", "B", "C"}
    assert historical.rule.functions[0].value == 37
    assert not read(ledger, first.id, object_type="order", business_key="D", include_object=True).object
    assert data_history.list_data_snapshots(source.db, source.tenant_id, version.id) == [second, first]
    assert data_history.list_data_snapshots(source.db, source.tenant_id, version.id, at=WHEN + timedelta(hours=1)) == [
        first
    ]
    assert data_history.list_data_snapshots(source.db, source.tenant_id, version.id, at=WHEN - timedelta(days=1)) == []
    assert source.definition.bindings[0].snapshot_observed_at is None
    assert read(ledger, None, metric_id="revenue").metric.value == 44


def test_object_scoped_metric_never_uses_new_keys_from_live_rows(ledger):
    source, _ = ledger
    first = capture(ledger)
    source.replay(identity="D")
    scope = {"object_type": "order", "metric_id": "revenue"}
    assert read(ledger, first.id, business_key="A", **scope).metric.value == 10
    assert read(ledger, None, business_key="D", **scope).metric.value == 7
    missing = read(ledger, first.id, business_key="D", **scope)
    assert missing.metric is None and missing.unavailable


@pytest.mark.parametrize("change", ["tenant", "version", "withdraw", "delete", "tamper", "date", "future", "action"])
def test_snapshot_never_switches_to_the_live_table_when_history_is_unavailable(ledger, change):
    source, version = ledger
    first = capture(ledger)
    source.replay(identity="D")
    options = {
        "tenant_id": source.tenant_id,
        "account_id": "reader",
        "version_id": version.id,
        "definition": source.definition,
        "snapshot_id": first.id,
    }
    doc = source.documents[1]
    path = table_store_path(
        tenant_id=source.tenant_id, dataset_id=source.dataset.id, document_id=doc.id, snapshot_id=first.id
    )
    if change == "tenant":
        options["tenant_id"] = uuid4()
    elif change == "version":
        options["version_id"] = uuid4()
    elif change == "withdraw":
        doc.disabled_at = datetime.now(UTC)
        source.db.commit()
    elif change == "delete":
        path.unlink()
    elif change == "tamper":
        with path.open("ab") as stream:
            stream.write(b"changed")
    with pytest.raises(HTTPException) as exc:
        if change == "date":
            read(ledger, first.id, metric_id="revenue", as_of="2026-11-22")
        elif change == "future":
            capture(ledger, datetime.now(UTC) + timedelta(days=1))
        elif change == "action":
            read(ledger, first.id, action_id="update")
        else:
            data_history.resolve_data_snapshot(source.db, **options)
    assert exc.value.status_code in {403, 404, 409, 422}


def test_snapshot_replay_has_one_manifest_and_removes_failed_copies(ledger):
    source, version = ledger
    request_id = uuid4()
    first = capture(ledger, request_id=request_id)
    assert capture(ledger, request_id=request_id) == first
    with pytest.raises(HTTPException) as error:
        capture(ledger, WHEN + timedelta(days=2), request_id=request_id)
    assert error.value.status_code == 409
    with pytest.raises(HTTPException) as error:
        capture(ledger)
    assert error.value.status_code == 409
    directory = table_store_path(
        tenant_id=source.tenant_id, dataset_id=source.dataset.id, document_id=source.documents[0].id
    ).parent
    assert len(list(directory.glob("*.hdb"))) == 2
    assert len(data_history.list_data_snapshots(source.db, source.tenant_id, version.id)) == 1


def test_snapshot_selection_respects_instant_across_timezones(ledger):
    source, version = ledger
    item = capture(ledger)
    before = datetime.fromisoformat("2026-11-20T07:59:59+08:00")
    exact = datetime.fromisoformat("2026-11-19T19:00:00-05:00")
    assert data_history.list_data_snapshots(source.db, source.tenant_id, version.id, at=before) == []
    assert data_history.list_data_snapshots(source.db, source.tenant_id, version.id, at=exact) == [item]


def test_snapshot_idempotency_distinguishes_explicit_time_from_capture_time(ledger):
    explicit, automatic = uuid4(), uuid4()
    first = capture(ledger, WHEN, request_id=explicit)
    assert capture(ledger, datetime.fromisoformat("2026-11-20T08:00:00+08:00"), request_id=explicit) == first
    now = capture(ledger, None, request_id=automatic)
    assert capture(ledger, None, request_id=automatic) == now
    for instant, identifier in [(None, explicit), (now.observed_at, automatic)]:
        with pytest.raises(HTTPException) as error:
            capture(ledger, instant, request_id=identifier)
        assert error.value.status_code == 409


def test_ask_uses_snapshot_clock_in_planning_and_execution(ledger, monkeypatch):
    source, version = ledger
    item = capture(ledger)
    source.replay(identity="D")
    monkeypatch.setattr(settings, "AUTH_MODE", "header")
    monkeypatch.setattr(settings, "LOCAL_DEV_TENANT_BOOTSTRAP_ENABLED", False)
    observations = []

    class Planner:
        async def chat_with_schema(self, messages, **_kwargs):
            observations.append(messages[0].content)
            return {"metric_id": "revenue"}

        async def aclose(self):
            pass

    async def planner():
        return Planner()

    monkeypatch.setattr(routes, "create_llm_client", planner)
    app = FastAPI()
    app.include_router(routes.router, prefix="/ontologies")
    app.dependency_overrides[get_db] = lambda: source.db
    register_exception_handlers(app)
    path = f"/ontologies/{version.ontology_id}/versions/{version.id}/ask"
    headers = {"X-Tenant-ID": str(source.tenant_id), "X-User-ID": "reader"}
    payload = {
        "snapshot_id": str(item.id),
        "question": "那只看 customer 为 G 的呢？",
        "history": [{"role": "user", "content": "本月的 revenue 是多少？"}],
    }
    with TestClient(app, headers=headers) as client:
        response = client.post(path, json=payload)
        assert response.status_code == 200, response.text
        data = response.json()
        assert data["snapshot"]["id"] == str(item.id)
        assert data["metric"]["value"] == 37
        assert data["metric"]["query"]["filters"] == {"customer": "G"}
        assert data["metric"]["query"]["start"].startswith("2026-11-01")
        assert not observations
        # A semantic question still needs the model. It must see the same clock as the direct path.
        payload["question"] = "那只看 customer 为 G 的销售收入呢？"
        planned = client.post(path, json=payload)
        assert planned.status_code == 200, planned.text
        assert planned.json()["metric"]["query"] == data["metric"]["query"]
        assert planned.json()["metric"]["value"] == 37
        assert WHEN.isoformat() in observations[0]
        assert client.post(path, json={**payload, "snapshot_id": str(uuid4())}).status_code == 404
        mismatch = {**payload, "observed_at": (WHEN + timedelta(days=2)).isoformat()}
        assert client.post(path, json=mismatch).status_code == 409
        assert len(observations) == 1


def test_snapshot_api_requires_publication_rights_and_reports_exact_observation(ledger, monkeypatch):
    source, version = ledger
    monkeypatch.setattr(settings, "AUTH_MODE", "header")
    monkeypatch.setattr(settings, "LOCAL_DEV_TENANT_BOOTSTRAP_ENABLED", False)
    app = FastAPI()
    app.include_router(routes.router, prefix="/ontologies")
    app.dependency_overrides[get_db] = lambda: source.db
    register_exception_handlers(app)
    root = f"/ontologies/{version.ontology_id}/versions/{version.id}"
    headers = {"X-Tenant-ID": str(source.tenant_id), "X-User-ID": "reader"}
    payload = {"request_id": str(uuid4()), "label": "首批台账", "observed_at": WHEN.isoformat()}
    with TestClient(app, headers=headers) as client:
        assert client.post(root + "/snapshots", json=payload).status_code == 403
        result = client.post(root + "/snapshots", json=payload, headers={"X-User-ID": "owner"})
        assert result.status_code == 201, result.text
        item = result.json()
        assert UUID(item["version_id"]) == version.id and "manifest" not in item
        assert client.get(root + "/snapshots").json() == [item]
        source.replay(identity="D")
        resp = client.post(root + "/metrics/revenue", params={"snapshot_id": item["id"]}, json={})
        assert resp.status_code == 200 and resp.json()["value"] == 37
        assert resp.json()["query"]["historical_state"] is True
        assert client.post(root + "/metrics/revenue", json={}).json()["value"] == 44


def test_frozen_rows_use_the_readers_current_column_policy_even_in_an_open_session(ledger):
    source, _ = ledger
    item = capture(ledger)
    options = dict(tenant_id=source.tenant_id, account_id="reader", asset_id=source.assets[0])
    assert "amount" in available_asset_columns(source.db, **options)
    assert read(ledger, item.id, metric_id="revenue").metric.value == 37
    with Session(source.db.get_bind()) as writer:
        dataset = writer.get(Dataset, source.dataset.id)
        dataset.dataset_metadata = {
            "fls_policy": {
                "version": "1",
                "rules": [
                    {
                        "id": "amount",
                        "name": "amount",
                        "enabled": True,
                        "sources": ["table_store"],
                        "column_name_regex": "^amount$",
                        "allow_roles": ["admin"],
                        "allow_account_ids": [],
                    }
                ],
            }
        }
        writer.commit()
    assert "amount" not in available_asset_columns(source.db, **options)
    restricted = read(ledger, item.id, metric_id="revenue")
    assert restricted.metric is None and restricted.unavailable
    assert (
        "amount"
        not in read(ledger, item.id, object_type="order", business_key="A", include_object=True).object.attributes
    )


def test_table_definition_drift_invalidates_an_existing_snapshot(ledger):
    source, _ = ledger
    item = capture(ledger)
    metadata = deepcopy(source.documents[1].doc_metadata)
    metadata["table_store"]["tables"][0]["columns"][1]["dtype"] = "object"
    source.documents[1].doc_metadata = metadata
    source.db.commit()
    with pytest.raises(HTTPException) as error:
        read(ledger, item.id, metric_id="revenue")
    assert error.value.status_code == 409


@pytest.mark.skipif(os.getenv("RAGVIA_ONTOLOGY_POSTGRES") != "1", reason="Requires temporary PostgreSQL")
def test_postgres_concurrent_snapshot_writes_publish_once_and_reject_duplicate_times(
    monkeypatch, tmp_path, record_property
):
    from scripts.perf.ontology_snapshot_scale import ACTOR, seed
    from scripts.perf.pstack_wave5_bench import isolated_database

    monkeypatch.setattr(settings, "TABLE_STORE_DIR", str(tmp_path))
    monkeypatch.setattr(settings, "LOCAL_DEV_TENANT_BOOTSTRAP_ENABLED", False)
    with isolated_database("ragvia-local-preview-postgres-recovery", 55590) as (engine, cleanup):
        tenant, path, storage = seed(engine, 1000)
        version_id = UUID(path.rsplit("/", 1)[1])

        def capture_group(times, same_request):
            barrier = Barrier(6, timeout=40)
            once = uuid4()

            def one(i):
                with Session(engine) as db:
                    release = db.get(EnterpriseOntologyVersion, version_id)
                    barrier.wait()
                    try:
                        result = data_history.capture_data_snapshot(
                            db,
                            tenant_id=tenant,
                            account_id=ACTOR,
                            version=release,
                            observed_at=times,
                            label="同批归档",
                            request_id=once if same_request else uuid4(),
                        )
                    except HTTPException as err:
                        assert err.status_code == 409
                        return None
                    return result.id

            with ThreadPoolExecutor(max_workers=6) as pool:
                return list(pool.map(one, range(6)))

        ids = capture_group(WHEN, True)
        assert len(set(ids)) == 1 and ids[0] is not None
        competing = capture_group(WHEN + timedelta(days=1), False)
        assert competing.count(None) == 5
        with Session(engine) as db:
            versions = data_history.list_data_snapshots(db, tenant, version_id)
            assert len(versions) == 2 and versions[1].id == ids[0]
            assert len(list(storage.parent.glob("*.hdb"))) == 2
        record_property("repeated_requests", len(ids))
        record_property("repeated_distinct_ids", len(set(ids)))
        record_property("conflicts", competing.count(None))
        assert engine.pool.checkedout() == 0
    assert cleanup["dropped"] and cleanup["remaining"] == 0
