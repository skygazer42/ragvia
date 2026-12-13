"""An ontology read must not combine different EDO source observations."""

import json
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from contextvars import copy_context
from dataclasses import dataclass, field
from threading import Barrier

import httpx
import pytest
from sqlalchemy.orm import Session

from app.rag.kg.enterprise_ontology import edo_source
from app.rag.kg.enterprise_ontology.definition import ObjectBinding, OntologyDefinition
from app.rag.kg.enterprise_ontology.edo_source import EdoSourceError, authorized_edo_table, edo_authorization
from app.rag.kg.enterprise_ontology.metrics import evaluate_snapshot_metric
from tests.test_enterprise_ontology_edo import SYNCED_AT, TENANT_ID, EdoContract
from tests.test_enterprise_ontology_edo import definition as definition
from tests.test_enterprise_ontology_edo import query as query


@dataclass
class ReadContract:
    revision: int = 7
    projection: str = "projection-7"
    synced_at: str = SYNCED_AT
    sources: dict[str, list[str]] = field(default_factory=lambda: {"obj_1": ["rows-1"], "obj_2": ["rows-2"]})
    empty: bool = False
    partial: bool = False
    loaded_row_count: int | None = None
    reason: str | None = None
    projection_for_sql: Callable[[httpx.Request], str] | None = None
    requests: list[httpx.Request] = field(default_factory=list)

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        assert request.url.host == "edo.test"
        assert request.headers["Authorization"] in {"reader-token", "manager-token"}
        if request.method == "GET":
            assert request.url.path.endswith("/skill")
            return EdoContract.success({"workingRevision": self.revision, "tables": [
                {"name": table, "kind": "OBJECT", "columns": [{"name": "item_id", "type": "STRING"}]}
                for table in self.sources
            ]})
        payload = json.loads(request.content)
        assert request.method == "POST" and request.url.path.endswith("/sql")
        assert payload["expectedWorkingRevision"] == self.revision
        [selected] = payload["tables"]
        table = selected["table"]
        assert selected["columns"] == ["item_id"]
        rows = [] if self.empty else [{"item_id": "item-1"}]
        projection = self.projection_for_sql(request) if self.projection_for_sql else self.projection
        return EdoContract.success({
            "requestId": f"read-{len(self.requests)}", "status": "unsupported" if self.reason else (
                "partial" if self.partial else ("empty" if self.empty else "success")),
            "reasonCode": self.reason, "workingRevision": self.revision,
            "projectionId": None if self.reason else projection,
            "syncedAt": None if self.reason else self.synced_at,
            "sourceDataIds": [] if self.reason else self.sources[table],
            "returnedCount": 0 if self.reason else len(rows), "truncated": self.partial,
            "data": {} if self.reason else {"columns": ["item_id"], "rows": rows,
                                            "tablesRead": [table], "loadedRowCount": (
                                                len(rows) if self.loaded_row_count is None else self.loaded_row_count),
                                            "truncated": False},
        })


@pytest.fixture
def contract(monkeypatch):
    handler = ReadContract()
    client = httpx.Client
    monkeypatch.setattr(edo_source.httpx, "Client",
                        lambda **options: client(transport=httpx.MockTransport(handler), **options))
    monkeypatch.setattr(edo_source.settings, "ONTOLOGY_EDO_ENDPOINTS", {str(TENANT_ID): {"main": "https://edo.test"}})
    return handler


def read_table(*, workspace="maintenance", table="obj_1", revision=7, suffix="", tenant_id=TENANT_ID):
    binding = ObjectBinding(
        object_type="item", role="primary", asset_id=f"edo:{workspace}:{table}",
        identity_columns=["item_id"], columns={"id": "item_id"},
        edo_binding={"endpoint": "main", "ontology_id": workspace, "working_revision": revision, "table": table},
    )
    source = authorized_edo_table(tenant_id=tenant_id, binding=binding)
    return source.select(["item_id"], f'SELECT item_id FROM "{table}" LIMIT 1{suffix}')


@pytest.mark.parametrize("change", ["projection", "synced_at", "sources", "revision", "loaded_row_count"])
def test_one_read_scope_rejects_changed_source_observation(contract, change):
    with edo_authorization("reader-token"):
        assert read_table().complete
        if change == "projection":
            contract.projection = "projection-8"
        elif change == "synced_at":
            contract.synced_at = "2026-11-23T20:01:00Z"
        elif change == "sources":
            contract.sources["obj_1"] = ["replacement-rows"]
        elif change == "loaded_row_count":
            contract.loaded_row_count = 2
        else:
            contract.revision = 8
        with pytest.raises(EdoSourceError) as caught:
            read_table(revision=contract.revision)
    assert caught.value.status_code == 409
    assert caught.value.code == ("edo_revision_drift" if change == "revision" else "edo_projection_unavailable")


def test_empty_result_also_pins_the_source_observation(contract):
    contract.empty = True
    with edo_authorization("reader-token"):
        result = read_table()
        assert result.rows == [] and result.complete
        contract.empty = False
        contract.projection = "projection-8"
        with pytest.raises(EdoSourceError, match="edo_projection_unavailable"):
            read_table()


def test_partial_rows_cannot_mix_different_projections(contract):
    contract.partial = True
    with edo_authorization("reader-token"):
        assert not read_table().complete
        contract.projection = "projection-8"
        with pytest.raises(EdoSourceError, match="edo_projection_unavailable"):
            read_table()


def test_different_tables_can_use_different_sources_in_one_projection(contract):
    with edo_authorization("reader-token"):
        first = read_table()
        contract.loaded_row_count = 2
        second = read_table(table="obj_2")
    assert first.complete and second.complete
    assert first.provenance.source_data_ids == ["rows-1"]
    assert second.provenance.source_data_ids == ["rows-2"]


def test_different_tables_still_share_the_workspace_projection(contract):
    with edo_authorization("reader-token"):
        read_table()
        contract.projection = "projection-8"
        with pytest.raises(EdoSourceError, match="edo_projection_unavailable"):
            read_table(table="obj_2")


def test_source_id_order_is_not_a_source_change(contract):
    contract.sources["obj_1"] = ["a", "b"]
    with edo_authorization("reader-token"):
        read_table()
        contract.sources["obj_1"] = ["b", "a"]
        assert read_table().complete


def test_different_workspaces_have_independent_projections(contract):
    with edo_authorization("reader-token"):
        read_table()
        contract.projection = "another-projection"
        assert read_table(workspace="another").complete


def test_new_request_can_read_a_refreshed_projection(contract):
    with edo_authorization("reader-token"):
        read_table()
    contract.projection = "projection-8"
    with edo_authorization("reader-token"):
        assert read_table().provenance.projection_id == "projection-8"


def test_tenant_namespaces_keep_their_observations_separate(contract, monkeypatch):
    from uuid import UUID

    other_tenant = UUID(int=2)
    monkeypatch.setattr(edo_source.settings, "ONTOLOGY_EDO_ENDPOINTS", {
        str(TENANT_ID): {"main": "https://edo.test"}, str(other_tenant): {"main": "https://edo.test"},
    })
    with edo_authorization("reader-token"):
        read_table()
        contract.projection = "projection-8"
        assert read_table(tenant_id=other_tenant).complete


def test_failed_read_does_not_replace_the_accepted_observation(contract):
    with edo_authorization("reader-token"):
        read_table()
        contract.projection = "projection-8"
        with pytest.raises(EdoSourceError, match="edo_projection_unavailable"):
            read_table()
        contract.projection = "projection-7"
        assert read_table().complete


def test_nested_request_restores_its_callers_credential_and_observation(contract):
    with edo_authorization("reader-token"):
        read_table()
        contract.projection = "projection-8"
        with edo_authorization("manager-token"):
            assert read_table().complete
        contract.projection = "projection-7"
        assert read_table().complete
        contract.projection = "projection-8"
        with pytest.raises(EdoSourceError, match="edo_projection_unavailable"):
            read_table()
    sql_requests = [request for request in contract.requests if request.method == "POST"]
    assert [request.headers["Authorization"] for request in sql_requests] == [
        "reader-token", "manager-token", "reader-token", "reader-token"]


def test_coverage_failure_without_data_does_not_invent_a_snapshot(contract):
    contract.reason = "SKILL_DATA_LIMIT"
    with edo_authorization("reader-token"):
        result = read_table()
        assert not result.complete and result.rows == []
        contract.reason = None
        contract.projection = "projection-8"
        assert read_table().complete


@pytest.mark.parametrize("changed", [False, True])
def test_parallel_reads_share_one_coherent_observation(contract, changed):
    barrier = Barrier(2)

    def projection(request):
        barrier.wait(timeout=5)
        return "projection-8" if changed and "second" in json.loads(request.content)["sql"] else "projection-7"

    contract.projection_for_sql = projection
    with edo_authorization("reader-token"), ThreadPoolExecutor(max_workers=2) as pool:
        calls = [pool.submit(copy_context().run, read_table, suffix=f" /* {name} */") for name in ("first", "second")]
        results = []
        for call in calls:
            try:
                results.append(call.result())
            except EdoSourceError as error:
                results.append(error)
    errors = [result for result in results if isinstance(result, EdoSourceError)]
    assert len(errors) == int(changed)
    assert all(error.status_code == 409 and error.code == "edo_projection_unavailable" for error in errors)
    assert all(result.complete for result in results if not isinstance(result, EdoSourceError))


@pytest.mark.parametrize("drift", ["projection", "loaded_row_count"])
def test_derived_metric_cannot_combine_changed_source_observations(monkeypatch, definition, query, drift):
    payload = definition.model_dump(mode="json", by_alias=True)
    payload["metrics"]["reference"] = {**payload["metrics"]["overdue"], "required_filters": {"status": "CLOSED"}}
    payload["metrics"]["overdue"]["formula"] = {"operation": "difference", "metric": "reference"}
    derived = OntologyDefinition.model_validate(payload)
    original = EdoContract()
    client = httpx.Client
    count = 0

    def changing_projection(request):
        nonlocal count
        response = original(request)
        if request.method == "POST":
            count += 1
            body = response.json()
            if drift == "projection":
                body["data"]["projectionId"] = f"projection-{count}"
            else:
                body["data"]["data"]["loadedRowCount"] += count
            return httpx.Response(200, json=body)
        return response

    monkeypatch.setattr(edo_source.httpx, "Client",
                        lambda **options: client(transport=httpx.MockTransport(changing_projection), **options))
    monkeypatch.setattr(edo_source.settings, "ONTOLOGY_EDO_ENDPOINTS", {str(TENANT_ID): {"main": "https://edo.test"}})
    with Session() as db, edo_authorization("reader-token"), pytest.raises(EdoSourceError) as caught:
        evaluate_snapshot_metric(db, definition=derived, metric_id="overdue", query=query,
                                 tenant_id=TENANT_ID, account_id="reader")
    assert count == 2 and caught.value.status_code == 409
    assert caught.value.code == "edo_projection_unavailable"


@pytest.mark.asyncio
async def test_http_dependency_starts_a_new_observation_for_each_request(contract):
    from fastapi import Depends, FastAPI

    from app.api.dependencies import bind_edo_authorization

    app = FastAPI()

    @app.get("/read", dependencies=[Depends(bind_edo_authorization)])
    def read():
        return {"projection": read_table().provenance.projection_id}

    async with httpx.AsyncClient(transport=httpx.ASGITransport(app), base_url="http://mimir.test",
                                 trust_env=False) as client:
        denied = await client.get("/read")
        assert denied.status_code == 403 and not contract.requests
        first = await client.get("/read", headers={"X-EDO-Authorization": "reader-token"})
        contract.projection = "projection-8"
        second = await client.get("/read", headers={"X-EDO-Authorization": "reader-token"})
    assert first.status_code == second.status_code == 200
    assert first.json() == {"projection": "projection-7"}
    assert second.json() == {"projection": "projection-8"}


@pytest.mark.asyncio
async def test_http_dependency_returns_conflict_when_projection_changes_mid_request(contract):
    from fastapi import Depends, FastAPI

    from app.api.dependencies import bind_edo_authorization

    app = FastAPI()

    @app.get("/read", dependencies=[Depends(bind_edo_authorization)])
    def read():
        read_table()
        contract.projection = "projection-8"
        return {"projection": read_table().provenance.projection_id}

    async with httpx.AsyncClient(transport=httpx.ASGITransport(app), base_url="http://mimir.test",
                                 trust_env=False) as client:
        response = await client.get("/read", headers={"X-EDO-Authorization": "reader-token"})
    assert response.status_code == 409
    assert response.json() == {"detail": "edo_projection_unavailable"}
