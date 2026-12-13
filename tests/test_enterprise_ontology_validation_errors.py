"""Ontology import failures retain safe field issues in the application envelope."""

import json
import secrets
from uuid import uuid4

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import Session
from sqlalchemy.pool import StaticPool

import app.models.registry  # noqa: F401
from app.api.middleware.request_context import RequestContextMiddleware
from app.api.v1.knowledge_graph.enterprise_ontology import router
from app.infrastructure.config import settings
from app.infrastructure.database.connection import Base, get_db
from app.infrastructure.exceptions import register_exception_handlers
from app.infrastructure.security.jwt_tokens import create_access_token
from app.models.identity.workspaces import Tenant, TenantMember

BASE = "/api/v1/kg/ontologies"


@pytest.fixture
def validation_api(monkeypatch):
    monkeypatch.setattr(settings, "AUTH_MODE", "jwt")
    monkeypatch.setattr(settings, "JWT_TENANT_CLAIM", "tenant_id")
    monkeypatch.setattr(settings, "JWT_ENFORCE_TENANT_HEADER_MATCH", True)
    monkeypatch.setattr(settings, "LOCAL_DEV_TENANT_BOOTSTRAP_ENABLED", False)
    monkeypatch.setattr(settings, "SECRET_KEY", secrets.token_urlsafe(48))
    engine = create_engine("sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool)
    Base.metadata.create_all(engine, tables=[Tenant.__table__, TenantMember.__table__])
    tenant = uuid4()
    with Session(engine) as db:
        db.add(Tenant(id=tenant, name="validation-fixture"))
        db.add(TenantMember(tenant_id=tenant, user_id="reviewer", role="owner", is_active=True))
        db.commit()

    def session():
        with Session(engine) as db:
            yield db

    app = FastAPI()
    app.include_router(router, prefix=BASE)
    app.add_middleware(RequestContextMiddleware)
    register_exception_handlers(app)
    app.dependency_overrides[get_db] = session
    token, _expires = create_access_token("reviewer", tenant_id=str(tenant))
    try:
        with TestClient(app, headers={"Authorization": "Bearer " + token, "X-Tenant-ID": str(tenant)}) as client:
            yield client
    finally:
        engine.dispose()


def definition():
    return {"schema_version": 1, "ontology": "validation_fixture",
        "object_types": {"device": {"key": ["id"], "properties": {"id": "string", "status": "string"}}}}


@pytest.mark.parametrize("invalid", ["property_type", "reference"])
def test_import_model_errors_retain_field_reasons_without_input_echo(validation_api, invalid):
    payload = definition()
    marker = "private-input-that-must-not-be-returned"
    if invalid == "property_type":
        payload["object_types"]["device"]["properties"]["status"] = {"type": marker}
    else:
        payload["relations"] = {"located_in": {"from": "device", "to": "absent", "cardinality": "many_to_one"}}
    response = validation_api.post(BASE + "/validate", json={"format": "json", "content": json.dumps(payload)})
    assert response.status_code == 422
    body = response.json()
    assert body["error"] == "VALIDATION_ERROR" and body["request_id"]
    assert body["message"] == "Validation error"
    issues = body["detail"]["errors"]
    assert issues and all(not {"input", "ctx", "url"}.intersection(issue) for issue in issues)
    assert marker not in response.text
    if invalid == "property_type":
        assert issues[0]["loc"] == ["object_types", "device", "properties", "status", "type"]
        assert "Input should be" in issues[0]["msg"]
    else:
        assert "Unknown object type absent" in issues[0]["msg"]


def test_import_syntax_error_still_has_a_readable_line(validation_api):
    response = validation_api.post(BASE + "/validate", json={"format": "json", "content": "{"})
    assert response.status_code == 422
    assert "Invalid JSON syntax at line 1" in response.json()["message"]


def test_valid_import_keeps_the_definition_response(validation_api):
    response = validation_api.post(BASE + "/validate", json={"format": "json", "content": json.dumps(definition())})
    assert response.status_code == 200
    assert response.json()["object_types"]["device"]["key"] == ["id"]
