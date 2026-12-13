"""Published Skill catalogs describe supported semantics without source data."""

import json
import re
import sqlite3
from contextlib import closing
from dataclasses import FrozenInstanceError, asdict
from types import SimpleNamespace
from uuid import UUID, uuid4

import pytest
from sqlalchemy.orm import Session

from app.models.knowledge_graph.enterprise_ontology import EnterpriseOntology, EnterpriseOntologyVersion
from app.rag.kg.enterprise_ontology import queries
from app.rag.kg.enterprise_ontology.skills import build_generation_skill_package, build_question_skill_package
from tests.test_enterprise_ontology_fusion import query_definition
from tests.test_enterprise_ontology_skills import BASE, assert_zip, definition, read_files
from tests.test_enterprise_ontology_skills import ontology_api as ontology_api


def json_entries(text):
    return [json.loads(value) for value in re.findall(r"```json\n(.*?)```", text, re.S)]


def catalog_payload():
    payload = definition("catalog", "equipment", "equipment_count", rich=True)
    payload["bindings"][0].pop("edo_binding")
    payload["bindings"][0]["asset_id"] = "registered-snapshot"
    payload["named_queries"] = {"active_list": {
        "label": "活动设备", "description": "按声明状态筛选设备，可用关键词继续筛选。", "objects": ["equipment"],
        "sql": "SELECT id AS internal_sql_marker FROM equipment WHERE status = :status",
        "parameters": {"status": {"type": "string", "enum": ["ACTIVE"]},
                       "keyword": {"type": "string", "required": False}},
        "sources": [str(UUID(int=6100))],
    }}
    payload["concepts"] = {"maintenance_policy": {"label": "维修制度", "aliases": ["检修规定"],
                                                   "description": "设备维修的业务概念。", "sources": [str(UUID(int=6200))]}}
    payload["document_metadata"] = {"reference_no": {"type": "string", "label": "文号", "required": True,
                                                      "method": "manual", "compare_across_documents": True,
                                                      "aliases": ["文件编号"]}}
    return payload


def test_published_skill_catalog_covers_query_concept_and_document_semantics(ontology_api):
    client, engine, tenant = ontology_api
    workspace, version_id = uuid4(), uuid4()
    payload = catalog_payload()
    with Session(engine) as db:
        db.add(EnterpriseOntology(id=workspace, tenant_id=tenant, code="catalog", draft=payload, created_by="owner"))
        db.flush()
        db.add(EnterpriseOntologyVersion(id=version_id, ontology_id=workspace, number=1, draft_revision=1,
                                         definition=payload, created_by="owner"))
        db.commit()
    path = f"{BASE}/{workspace}/versions/{version_id}/skill"
    response = client.get(path)
    package, files = read_files(response)
    assert {"references/queries.md", "references/concepts.md", "references/document-metadata.md"} <= files.keys()
    query = json_entries(files["references/queries.md"])[0]
    assert query["objects"] == ["equipment"]
    assert query["parameters"]["status"] == {"type": "string", "required": True, "enum": ["ACTIVE"]}
    assert query["parameters"]["keyword"]["required"] is False
    assert query["description"] == payload["named_queries"]["active_list"]["description"]
    assert "sql" not in query and "sources" not in query
    concept = json_entries(files["references/concepts.md"])[0]
    assert concept == {"aliases": ["检修规定"], "description": "设备维修的业务概念。"}
    metadata = json_entries(files["references/document-metadata.md"])[0]
    assert metadata["required"] and metadata["compare_across_documents"] and metadata["method"] == "manual"
    assert metadata["aliases"] == ["文件编号"]
    for text in ("具名查询（1）", "知识概念（1）", "文档属性（1）", "active_list", "maintenance_policy", "reference_no"):
        assert text in files["references/index.md"]
    for path_name in ("references/queries.md", "references/concepts.md", "references/document-metadata.md"):
        assert path_name in files["SKILL.md"]
    for hidden in ("internal_sql_marker", str(UUID(int=6100)), str(UUID(int=6200)), "registered-snapshot"):
        assert hidden not in response.text
    assert package["version_id"] == str(version_id) and package["data_included"] is False
    assert_zip(client, path, files, "catalog-v1-question-skill.zip")


def test_object_reference_marks_implicit_business_keys_as_required():
    payload = definition("catalog", "equipment", "count")
    workspace = EnterpriseOntology(id=uuid4(), code="catalog")
    version = EnterpriseOntologyVersion(id=uuid4(), number=1, definition=payload)
    files = {item.path: item.content for item in build_question_skill_package(workspace, version).files}
    text = files["references/objects/equipment.md"]
    assert "| 标识 | 显示名 | 类型 | 必填 | 枚举值 |" in text
    rows = {line.split("|")[1].strip().strip("`"): [part.strip() for part in line.split("|")[1:-1]]
            for line in text.splitlines() if line.startswith("| `")}
    assert rows["serial"][3] == rows["id"][3] == "是"
    assert rows["status"][3] == "否"


def test_absent_capabilities_do_not_create_reference_files():
    workspace = EnterpriseOntology(id=uuid4(), code="catalog")
    version = EnterpriseOntologyVersion(id=uuid4(), number=1, definition=definition("catalog", "equipment", "count"))
    paths = {item.path for item in build_question_skill_package(workspace, version).files}
    assert not {"references/queries.md", "references/concepts.md", "references/document-metadata.md"}.intersection(paths)


def test_static_generation_package_is_deeply_immutable():
    package = build_generation_skill_package()
    original = asdict(package)
    with pytest.raises(FrozenInstanceError):
        package.files[0].content = "changed"
    with pytest.raises(FrozenInstanceError):
        package.summary.file_count = 0
    assert asdict(build_generation_skill_package()) == original


def test_skill_query_catalog_parameters_drive_the_existing_query_runtime(tmp_path, monkeypatch):
    from app.infrastructure.config import settings
    from app.services.tables.store_paths import format_table_id, table_store_path

    tenant, dataset, document = uuid4(), uuid4(), uuid4()
    monkeypatch.setattr(settings, "TABLE_STORE_DIR", str(tmp_path))
    path = table_store_path(tenant_id=tenant, dataset_id=dataset, document_id=document)
    path.parent.mkdir(parents=True)
    with closing(sqlite3.connect(path)) as db:
        db.execute("CREATE TABLE sheet_0 (number TEXT, total NUMERIC, secret TEXT, visible_to TEXT)")
        db.executemany("INSERT INTO sheet_0 VALUES (?, ?, ?, ?)", [
            ("PO-1", 10, "instance-secret", "reader"), ("PO-2", 20, "instance-secret", "reader"),
            ("PO-3", 999, "instance-secret", "other"),
        ])
        db.commit()
    model = query_definition(format_table_id(document_id=document, sheet_index=0))
    model.named_queries["total"].parameters["id"].enum = ["PO-1", "PO-2"]
    workspace = EnterpriseOntology(id=uuid4(), code=model.ontology)
    version = EnterpriseOntologyVersion(id=uuid4(), number=1, definition=model.model_dump(mode="json", by_alias=True))
    files = {item.path: item.content for item in build_question_skill_package(workspace, version).files}
    assert "references/queries.md" in files
    parameter = json_entries(files["references/queries.md"])[0]["parameters"]["id"]
    assert parameter["enum"] == ["PO-1", "PO-2"] and not parameter["required"]
    monkeypatch.setattr(queries, "authorized_snapshot", lambda *_args, **_kwargs: (
        SimpleNamespace(id=document, dataset_id=dataset, updated_at=None),
        SimpleNamespace(sql_table="sheet_0", truncated=False), {"number", "total", "visible_to"},
    ))
    for requested, expected in ((None, 30), (parameter["enum"][0], 10), (parameter["enum"][1], 20)):
        result = queries.run_named_query(None, definition=model, tenant_id=tenant, account_id="reader",
                                         query_id="total", parameters={"id": requested})
        assert result.complete and result.rows == [[expected]]
    assert "instance-secret" not in "\n".join(files.values())
