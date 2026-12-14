from io import BytesIO
from uuid import uuid4

import pytest
from docx import Document as WordDocument
from fastapi import HTTPException

from app.api.v1.knowledge_graph import enterprise_ontology as routes
from app.models.knowledge_graph.enterprise_ontology import EnterpriseOntologyDraftDocument
from app.rag.kg.enterprise_ontology import consumption
from app.rag.kg.enterprise_ontology.consumption import OntologyAnswer, QuestionPlan
from app.rag.kg.enterprise_ontology.definition import DocumentTemplate, OntologyDefinition
from app.rag.kg.enterprise_ontology.drafts import render_draft
from app.rag.kg.enterprise_ontology.objects import BusinessObject, RelatedObjects
from app.rag.kg.enterprise_ontology.versions import publish_version
from tests.test_enterprise_ontology_activation import activation as activation


def test_document_template_marks_unverified_required_fields():
    template = DocumentTemplate.model_validate(
        {
            "title": "整改说明",
            "fields": {
                "device": {"label": "设备", "source": "object_key", "required": True},
                "count": {"label": "逾期数量", "source": "metric", "required": True},
            },
        }
    )
    answer = OntologyAnswer(ontology_version_id=uuid4(), plan=QuestionPlan(business_key="E-102"), answer="没有数量结果")
    draft = render_draft(template, answer, {})
    assert draft.missing_required == ["device", "count"]
    assert "设备" in draft.markdown and "E-102" not in draft.markdown and "待确认" in draft.markdown


@pytest.mark.parametrize("source", ["object", "relation"])
def test_saved_draft_preserves_a_verified_key_until_the_source_is_withdrawn(activation, monkeypatch, source):
    db, client, dataset, workspace = activation
    EnterpriseOntologyDraftDocument.__table__.create(db.get_bind())
    definition = OntologyDefinition.model_validate(
        {
            "schema_version": 1,
            "ontology": workspace.code,
            "object_types": {
                "order": {"key": ["id"], "properties": {"id": "string", "equipment_id": "string"}},
                "equipment": {"key": ["id"], "properties": {"id": "string"}},
            },
            "relations": {"belongs": {"from": "order", "to": "equipment", "cardinality": "many_to_one"}},
            "bindings": [
                {
                    "role": "primary",
                    "object_type": name,
                    "asset_id": name,
                    "identity_columns": ["id"],
                    "columns": {"id": "id", "equipment_id": "equipment_id"} if name == "order" else {"id": "id"},
                }
                for name in ("order", "equipment")
            ],
            "relation_bindings": {"belongs": {"source_columns": ["equipment_id"], "target_columns": ["id"]}},
            "document_templates": {
                "notice": {
                    "title": "维修记录",
                    "fields": {
                        "order": {"label": "工单号", "source": "object_key"},
                        "comment": {"label": "备注", "source": "manual"},
                    },
                }
            },
        }
    )
    version = publish_version(db, workspace, expected_revision=1, account_id="reviewer", frozen_definition=definition)
    path = f"/api/v1/kg/ontologies/{workspace.id}/versions/{version.id}/draft-documents"
    readable = True

    def lookup(_db, **_kwargs):
        if not readable:
            raise HTTPException(status_code=404)
        obj = BusinessObject(
            tenant_id=dataset.tenant_id,
            ontology=workspace.code,
            object_type="order",
            namespace="order",
            key={"id": "WO-01"},
            attributes={},
            asset_id="orders",
            source_updated_at=None,
        )
        return obj if source == "object" else RelatedObjects(relation="belongs", objects=[], complete=True)

    class Planner:
        async def chat_with_schema(self, *_args, **_kwargs):
            return {
                "object_type": "order",
                "business_key": "WO-01",
                "include_object": source == "object",
                "relation_id": "belongs" if source == "relation" else None,
            }

        async def aclose(self):
            pass

    async def factory():
        return Planner()

    monkeypatch.setattr(routes, "create_llm_client", factory)
    monkeypatch.setattr(consumption, "read_business_object", lookup)
    monkeypatch.setattr(consumption, "read_related_objects", lookup)
    response = client.post(
        path,
        json={
            "template_id": "notice",
            "question": {"question": "核实工单 WO-01"},
            "manual_fields": {"comment": "现场核对"},
        },
    )
    assert response.status_code == 201, response.text
    initial = response.json()
    assert initial["missing_required"] == [] and "WO-01" in initial["markdown"]
    saved = path + "/" + initial["id"]
    assert client.get(saved).json() == initial
    exported = client.get(saved + "/docx?final=true")
    assert exported.status_code == 200
    paragraphs = [p.text for p in WordDocument(BytesIO(exported.content)).paragraphs]
    assert "WO-01" in paragraphs and "现场核对" in paragraphs
    readable = False
    revised = client.get(saved).json()
    assert revised["missing_required"] == ["order"]
    assert "WO-01" not in revised["markdown"] and "现场核对" in revised["markdown"]
    assert client.get(saved + "/docx?final=true").status_code == 409
    readable = True
    assert client.get(saved).json() == initial


@pytest.mark.parametrize("field_type", ["string", "integer", "date"])
def test_whitespace_only_manual_fields_remain_unconfirmed(field_type):
    template = DocumentTemplate.model_validate(
        {"title": "整改通知", "fields": {"ref": {"label": "文号", "source": "manual", "type": field_type}}}
    )
    answer = OntologyAnswer(ontology_version_id=uuid4(), plan=QuestionPlan(), answer="")
    draft = render_draft(template, answer, {"ref": "  \t\n　 "})
    assert draft.missing_required == ["ref"]
    assert draft.markdown.endswith("待确认")
