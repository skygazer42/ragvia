from datetime import UTC, datetime, timedelta
from uuid import uuid4

import pytest
from sqlalchemy import event
from sqlalchemy.orm import Session

from app.api.v1.knowledge_graph.routes_support.projection import _build_ontology_graph_response
from app.api.v1.knowledge_graph.routes_support.types import KGGraphProjectionLimits
from app.models.datasets.records import Dataset
from app.models.documents.records import Document
from app.models.knowledge_graph.enterprise_ontology import EnterpriseOntologyDocument
from app.rag.kg.enterprise_ontology import consumption
from app.rag.kg.enterprise_ontology.documents import dataset_evidence_coverage, save_document_evidence
from app.rag.kg.enterprise_ontology.preview import ChunkPreview, PreviewEntity, chunk_source_hash
from app.rag.kg.extraction.evidence import EvidenceSpan
from tests.test_enterprise_ontology_activation import _chunk, _document, activation  # noqa: F401
from tests.test_enterprise_ontology_concepts import concept_release  # noqa: F401

OBSERVED = datetime(2026, 12, 1, tzinfo=UTC)


def _citations(case, *, selection=None, object_key=None):
    plan = (
        consumption.QuestionPlan(object_type="work_order", business_key=object_key, include_documents=True)
        if object_key
        else consumption.QuestionPlan(concept_ids=["special_assistance"])
    )
    citations, unavailable = consumption.read_ontology_citations(
        case.db,
        tenant_id=case.dataset.tenant_id,
        account_id="reviewer",
        version_id=case.version.id,
        request=consumption.OntologyQuestion(
            question="请提供制度依据。", dataset_ids=[case.dataset.id], document_ids=selection
        ),
        plan=plan,
        definition=case.definition,
        observed_at=OBSERVED,
    )
    assert unavailable == []
    return citations


def _orders(case, count):
    documents = []
    for index in range(count):
        doc = _document(case.db, case.dataset)
        doc.status = "completed"
        doc.updated_at = OBSERVED + timedelta(seconds=index)
        chunk = _chunk(case.db, doc, 0, "approved")
        chunk.content = f"核实工单 WO-{index} 的完成时间"
        span = EvidenceSpan(quote=chunk.content, start_char=0, end_char=len(chunk.content), source="quote")
        preview = ChunkPreview(
            document_id=doc.id,
            chunk_id=chunk.id,
            page=None,
            source_hash=chunk_source_hash(chunk),
            entities=[PreviewEntity(id="order", name=f"WO-{index}", object_type="work_order", evidence=span)],
        )
        case.db.add(
            EnterpriseOntologyDocument(
                version_id=case.version.id,
                tenant_id=doc.tenant_id,
                dataset_id=doc.dataset_id,
                pipeline_hash="approved",
                document_id=doc.id,
                chunks=[preview.model_dump(mode="json")],
            )
        )
        documents.append(doc)
    case.db.commit()
    return documents


def _graph(case, ids, max_events=200):
    return _build_ontology_graph_response(
        case.db,
        tenant_id=case.dataset.tenant_id,
        dataset_id=case.dataset.id,
        version_id=case.version.id,
        allowed_doc_ids=ids,
        limits=KGGraphProjectionLimits(
            max_events=max_events,
            max_entities=200,
            max_links=200,
            include_entity_links=True,
            include_relation_links=True,
            min_shared_events=1,
            max_entity_links=200,
        ),
    )


@pytest.mark.parametrize("state", ["disabled", "archived", "unpublished", "moved"])
def test_citations_recheck_document_lifecycle_and_dataset(concept_release, state):  # noqa: F811
    case = concept_release
    assert [cite.chunk_id for cite in _citations(case)] == [case.chunk.id]
    if state == "moved":
        original = Dataset(tenant_id=case.dataset.tenant_id, name="old", owner_id="reviewer")
        case.db.add(original)
        case.db.flush()
        row = case.db.get(EnterpriseOntologyDocument, (case.version.id, case.policy.id, "approved"))
        row.dataset_id = original.id
    elif state == "unpublished":
        case.policy.publication_status = "draft"
    else:
        setattr(case.policy, state + "_at", OBSERVED)
    case.db.commit()
    assert _citations(case) == []


def test_disabled_document_does_not_block_or_count_towards_activation(concept_release):  # noqa: F811
    case = concept_release
    pending = _document(case.db, case.dataset)
    pending.disabled_at = OBSERVED
    case.db.commit()
    assert dataset_evidence_coverage(
        case.db,
        tenant_id=case.dataset.tenant_id,
        dataset_id=case.dataset.id,
        version_id=case.version.id,
    ) == (1, 1)
    url = f"/api/v1/kg/ontologies/{case.version.ontology_id}/versions/{case.version.id}/datasets/{case.dataset.id}"
    assert case.client.put(url).status_code == 200


def test_graph_and_object_citations_batch_chunks_without_skipping_late_matches(concept_release):  # noqa: F811
    case = concept_release
    docs = _orders(case, 131)
    docs[1].disabled_at = OBSERVED
    docs[2].access_mode = "only_me"
    docs[2].owner_id = "someone-else"
    case.db.commit()
    sql = []
    engine = case.db.get_bind()

    def record(_conn, _cursor, statement, *_args):
        if "FROM document_chunks" in statement:
            sql.append(statement)

    event.listen(engine, "before_cursor_execute", record)
    try:
        assert [cite.document_id for cite in _citations(case, object_key="WO-0")] == [docs[0].id]
        assert 1 <= len(sql) <= 4
        sql.clear()
        graph = _graph(case, [doc.id for doc in docs if doc is not docs[2]])
        assert [node.label for node in graph.nodes] == [f"WO-{i}" for i in reversed(range(131)) if i not in (1, 2)]
        assert 1 <= len(sql) <= 4
    finally:
        event.remove(engine, "before_cursor_execute", record)
    assert _citations(case, object_key="WO-1") == []
    assert _citations(case, object_key="WO-2") == []
    assert _citations(case, object_key="WO-0", selection=[docs[3].id]) == []
    assert _citations(case, object_key="WO-0", selection=[]) == []
    assert len(_citations(case, object_key="WO-0", selection=[docs[0].id] * 2)) == 1


def test_source_version_refreshes_after_another_writer_changes_pipeline(concept_release):  # noqa: F811
    case = concept_release
    assert _citations(case)
    with Session(case.db.get_bind()) as writer:
        document = writer.get(Document, case.policy.id)
        document.doc_metadata = {"active_pipeline_hash": "historical"}
        writer.commit()
    assert _citations(case) == []


def test_a_moved_source_can_be_prepared_in_its_new_dataset(concept_release):  # noqa: F811
    case = concept_release
    saved = case.db.get(EnterpriseOntologyDocument, (case.version.id, case.policy.id, "approved"))
    saved.dataset_id = uuid4()
    case.db.commit()
    row = save_document_evidence(
        case.db,
        tenant_id=case.dataset.tenant_id,
        document=case.policy,
        version_id=case.version.id,
        pipeline_hash="approved",
        previews=[ChunkPreview(document_id=case.policy.id, chunk_id=case.chunk.id, page=1)],
    )
    assert row.dataset_id == case.dataset.id
    assert [cite.document_id for cite in _citations(case)] == [case.policy.id]
