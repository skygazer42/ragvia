from datetime import UTC, datetime
from uuid import uuid4

import pytest
from fastapi import HTTPException
from sqlalchemy import JSON, Column, MetaData, Table, Uuid, create_engine, event, select
from sqlalchemy.orm import Session

import app.models.registry  # noqa: F401
from app.api.schemas.documents import DocumentChunkUpdateRequest
from app.models.documents.records import Document, DocumentChunk
from app.models.knowledge_graph.enterprise_ontology import EnterpriseOntologyDocument
from app.rag.kg.enterprise_ontology import documents
from app.rag.kg.enterprise_ontology.definition import DocumentMetadataField
from app.rag.kg.enterprise_ontology.documents import ManualGraph
from app.rag.kg.enterprise_ontology.metadata import document_metadata_candidate
from app.rag.kg.enterprise_ontology.preview import ChunkPreview, PreviewEntity, chunk_source_hash
from app.rag.kg.extraction.evidence import EvidenceSpan
from app.services.documents import chunks as chunk_service

SOURCE = "工单 WO-01 归属设备 E-102。"


@pytest.fixture
def evidence_db(tmp_path, monkeypatch):
    engine = create_engine(f"sqlite:///{tmp_path / 'evidence.db'}")
    metadata = MetaData()
    Table("datasets", metadata, Column("id", Uuid, primary_key=True), Column("tenant_id", Uuid))
    Table("enterprise_ontology_versions", metadata, Column("id", Uuid, primary_key=True))
    for model in (Document, DocumentChunk):
        model.__table__.to_metadata(metadata).c["metadata"].type = JSON()
    EnterpriseOntologyDocument.__table__.to_metadata(metadata)
    metadata.create_all(engine)
    monkeypatch.setattr(documents, "filter_allowed_document_ids", lambda db, tenant, account, ids: ids)
    monkeypatch.setattr(
        documents, "get_allowed_document_id_sets", lambda db, tenant, account, ids, **kw: (set(ids), set())
    )
    monkeypatch.setattr(chunk_service.dataset_service, "ensure_member", lambda *args: None)
    monkeypatch.setattr(
        chunk_service.document_access_service, "assert_document_writable_for_lifecycle", lambda *args, **kw: None
    )
    monkeypatch.setattr(chunk_service, "audit_log_event", lambda *args, **kw: None)
    monkeypatch.setattr(
        chunk_service, "_reindex_chunk_after_patch", lambda **kw: ("off", {"success": True}, None, None)
    )
    with Session(engine, expire_on_commit=False) as db:
        document, chunk = _source(db, uuid4(), uuid4())
        db.commit()
        yield engine, db, document, chunk
    engine.dispose()


def _source(db, tenant_id, dataset_id):
    document = Document(
        tenant_id=tenant_id,
        dataset_id=dataset_id,
        filename="policy.pdf",
        file_type="pdf",
        file_path="policy.pdf",
        file_size=123,
        publication_status="published",
        status="completed",
        doc_metadata={"active_pipeline_hash": "approved"},
    )
    db.add(document)
    db.flush()
    chunk = DocumentChunk(
        tenant_id=tenant_id,
        document_id=document.id,
        chunk_index=0,
        content=SOURCE,
        page_number=1,
        start_char=0,
        end_char=len(SOURCE),
        doc_metadata={"pipeline_hash": "approved", "section": "maintenance"},
    )
    db.add(chunk)
    db.flush()
    return document, chunk


def _preview(chunk):
    name = "E-103" if "E-103" in chunk.content else "E-102"
    quote = "设备 " + name
    start = chunk.content.index(quote)
    return ChunkPreview(
        document_id=chunk.document_id,
        chunk_id=chunk.id,
        page=chunk.page_number,
        extracted_at=datetime.now(UTC),
        source_hash=chunk_source_hash(chunk),
        entities=[
            PreviewEntity(
                id="E1",
                name=name,
                object_type="equipment",
                evidence=EvidenceSpan(quote, start, start + len(quote), "quote"),
            )
        ],
    )


def _save(db, document, version_id, previews):
    return documents.save_document_evidence(
        db,
        tenant_id=document.tenant_id,
        document=document,
        version_id=version_id,
        pipeline_hash="approved",
        previews=previews,
    )


def _coverage(db, document, version_id):
    return documents.dataset_evidence_coverage(
        db,
        tenant_id=document.tenant_id,
        dataset_id=document.dataset_id,
        version_id=version_id,
    )


def _pending(db, document, version_id):
    return documents.list_unprepared_dataset_documents(
        db,
        tenant_id=document.tenant_id,
        dataset_id=document.dataset_id,
        version_id=version_id,
        account_id="reviewer",
    )


def _require(db, document, version_id):
    return documents.require_dataset_evidence(
        db,
        tenant_id=document.tenant_id,
        dataset_id=document.dataset_id,
        version_id=version_id,
        account_id="reviewer",
    )


def _read(db, document, version_id):
    return documents.load_document_evidence(
        db,
        tenant_id=document.tenant_id,
        account_id="reviewer",
        document_id=document.id,
        version_id=version_id,
    )[2]


def _patch(db, document, chunk, **changes):
    return chunk_service.patch_chunk(
        db=db,
        tenant_id=document.tenant_id,
        account_id="reviewer",
        document_id=document.id,
        chunk_id=chunk.id,
        payload=DocumentChunkUpdateRequest(**changes),
    )


def test_same_chunk_patch_invalidates_every_version_and_preserves_other_chunks(evidence_db):
    _, db, document, chunk = evidence_db
    other = DocumentChunk(
        tenant_id=document.tenant_id,
        document_id=document.id,
        chunk_index=1,
        content=SOURCE,
        page_number=2,
        doc_metadata={"pipeline_hash": "approved"},
    )
    db.add(other)
    db.flush()
    versions = [uuid4(), uuid4()]
    for version in versions:
        _save(db, document, version, [_preview(chunk), _preview(other)])
        assert _coverage(db, document, version) == (1, 1)
        assert _pending(db, document, version) == ([], 1)
        _require(db, document, version)

    _patch(db, document, chunk, content=SOURCE.replace("E-102", "E-103"))

    for version in versions:
        assert _coverage(db, document, version) == (1, 0)
        pending, already = _pending(db, document, version)
        assert already == 0 and len(pending) == 1
        assert {item.id for item in pending[0][2]} == {chunk.id, other.id}
        assert [item.chunk_id for item in _read(db, document, version)] == [other.id]
        with pytest.raises(HTTPException) as failure:
            _require(db, document, version)
        assert failure.value.status_code == 409
        assert str(chunk.id) in failure.value.detail and str(other.id) not in failure.value.detail

    _save(db, document, versions[0], [_preview(chunk)])
    assert _coverage(db, document, versions[0]) == (1, 1)
    assert _pending(db, document, versions[0]) == ([], 1)
    _require(db, document, versions[0])
    assert {item.chunk_id for item in _read(db, document, versions[0])} == {chunk.id, other.id}
    assert (
        next(item for item in _read(db, document, versions[0]) if item.chunk_id == chunk.id).entities[0].name == "E-103"
    )
    assert _coverage(db, document, versions[1]) == (1, 0)


@pytest.mark.parametrize(
    "changes",
    [
        {"page_number": 4},
        {"start_char": 10},
        {"end_char": 100},
        {"metadata": {"section": "revised"}},
    ],
)
def test_position_and_source_metadata_changes_invalidate_even_matching_quotes(evidence_db, changes):
    _, db, document, chunk = evidence_db
    version = uuid4()
    _save(db, document, version, [_preview(chunk)])
    _patch(db, document, chunk, **changes)
    assert _read(db, document, version) == []
    assert _coverage(db, document, version) == (1, 0)
    assert _pending(db, document, version)[1] == 0


def test_unchanged_source_and_index_bookkeeping_keep_evidence(evidence_db):
    _, db, document, chunk = evidence_db
    version = uuid4()
    _save(db, document, version, [_preview(chunk)])
    digest = chunk_source_hash(chunk)
    _patch(
        db,
        document,
        chunk,
        content=SOURCE,
        metadata={
            "section": "maintenance",
            "index_operation_result": {"success": True},
            "embedding_space_hash": "new-index",
        },
    )
    assert chunk_source_hash(chunk) == digest
    assert _coverage(db, document, version) == (1, 1)
    assert _pending(db, document, version) == ([], 1)
    assert len(_read(db, document, version)) == 1


def test_source_commit_invalidates_evidence_before_reindexing_failure(evidence_db, monkeypatch):
    engine, db, document, chunk = evidence_db
    version = uuid4()
    _save(db, document, version, [_preview(chunk)])

    def fail_index(**kwargs):
        with Session(engine) as observer:
            assert _coverage(observer, document, version) == (1, 0)
        raise RuntimeError("index unavailable")

    monkeypatch.setattr(chunk_service, "_reindex_chunk_after_patch", fail_index)
    with pytest.raises(RuntimeError, match="index unavailable"):
        _patch(db, document, chunk, content=SOURCE.replace("E-102", "E-103"))
    assert _read(db, document, version) == []


@pytest.mark.parametrize("mutation", ["content", "page", "metadata", "reenable", "aba"])
def test_stale_inflight_save_is_rejected_after_another_session_commits(evidence_db, mutation):
    engine, db, document, chunk = evidence_db
    version = uuid4()
    _save(db, document, version, [_preview(chunk)])
    stale = _preview(chunk)
    old_payload = db.get(EnterpriseOntologyDocument, (version, document.id, "approved")).chunks
    with Session(engine, expire_on_commit=False) as writer:
        current_document = writer.get(Document, document.id)
        current_chunk = writer.get(DocumentChunk, chunk.id)
        if mutation in {"content", "aba"}:
            _patch(writer, current_document, current_chunk, content=SOURCE.replace("E-102", "E-103"))
            if mutation == "aba":
                _patch(writer, current_document, current_chunk, content=SOURCE)
        elif mutation == "page":
            _patch(writer, current_document, current_chunk, page_number=4)
        elif mutation == "metadata":
            _patch(writer, current_document, current_chunk, metadata={"section": "revised"})
        else:
            current_chunk.disabled_at = datetime.now(UTC)
            writer.commit()
            chunk_service.enable_chunk(
                db=writer,
                tenant_id=document.tenant_id,
                account_id="reviewer",
                document_id=document.id,
                chunk_id=chunk.id,
            )
    with pytest.raises(HTTPException) as failure:
        _save(db, document, version, [stale])
    assert failure.value.status_code == 409
    db.rollback()
    assert db.get(EnterpriseOntologyDocument, (version, document.id, "approved")).chunks == old_payload
    assert _coverage(db, document, version) == (1, 0)
    assert _read(db, document, version) == []


def test_unfingerprinted_model_results_cannot_be_saved_as_current(evidence_db):
    _, db, document, chunk = evidence_db
    preview = _preview(chunk).model_copy(update={"source_hash": None})
    with pytest.raises(HTTPException) as failure:
        _save(db, document, uuid4(), [preview])
    assert failure.value.status_code == 409


def test_synchronous_placeholder_captures_current_page_and_source(evidence_db):
    _, db, document, chunk = evidence_db
    version = uuid4()
    placeholder = ChunkPreview(document_id=document.id, chunk_id=chunk.id, page=99)
    row = _save(db, document, version, [placeholder])
    [stored] = documents.stored_previews(row)
    assert stored.page == chunk.page_number
    assert stored.source_hash == chunk_source_hash(chunk)
    assert _coverage(db, document, version) == (1, 1)


def test_legacy_evidence_requires_preparation_and_keeps_grounded_manual_review(evidence_db):
    _, db, document, chunk = evidence_db
    version = uuid4()
    row = _save(db, document, version, [_preview(chunk)])
    stored = documents.stored_previews(row)[0]
    stored.source_hash = None
    stored.manual_graph = ManualGraph(
        content_hash=documents.content_hash(chunk.content),
        edited_by="reviewer",
        edited_at=datetime.now(UTC),
        entities=stored.entities,
        relations=[],
    )
    candidate = document_metadata_candidate(
        DocumentMetadataField(type="string", method="manual"),
        field="asset_number",
        chunk_id=chunk.id,
        page=chunk.page_number,
        raw="E-102",
        evidence=stored.entities[0].evidence,
        origin="manual",
    )
    candidate.confirmed_by, candidate.confirmed_at = "reviewer", datetime.now(UTC)
    stored.metadata_candidates = [candidate]
    row.chunks = [stored.model_dump(mode="json")]
    db.commit()
    assert _coverage(db, document, version) == (1, 0)
    assert _pending(db, document, version)[1] == 0
    assert _read(db, document, version) == []
    fresh = _preview(chunk).model_copy(update={"entities": []})
    row = _save(db, document, version, [fresh])
    assert documents.stored_previews(row)[0].manual_graph == stored.manual_graph
    assert documents.stored_previews(row)[0].metadata_candidates == [candidate]
    assert _read(db, document, version)[0].entities == stored.entities
    assert _coverage(db, document, version) == (1, 1)


@pytest.mark.asyncio
async def test_disable_and_enable_require_fresh_preparation(evidence_db, monkeypatch):
    from app.rag.retrieval import corpus

    _, db, document, chunk = evidence_db
    versions = [uuid4(), uuid4()]
    for version in versions:
        _save(db, document, version, [_preview(chunk)])

    class Indexer:
        def __init__(self, db):
            pass

        def delete_document_chunk_vectors(self, **kwargs):
            pass

    class Corpus:
        def remove(self, **kwargs):
            pass

    monkeypatch.setattr(chunk_service, "Indexer", Indexer)
    monkeypatch.setattr(corpus, "get_corpus_index", Corpus)
    await chunk_service.disable_chunk(
        db=db,
        tenant_id=document.tenant_id,
        account_id="reviewer",
        document_id=document.id,
        chunk_id=chunk.id,
    )
    disabled_revision = chunk.doc_metadata["_ontology_source_revision"]
    for version in versions:
        assert _coverage(db, document, version) == (1, 0)
        with pytest.raises(HTTPException, match="no enabled chunks"):
            _require(db, document, version)
    chunk_service.enable_chunk(
        db=db,
        tenant_id=document.tenant_id,
        account_id="reviewer",
        document_id=document.id,
        chunk_id=chunk.id,
    )
    assert chunk.doc_metadata["_ontology_source_revision"] != disabled_revision
    for version in versions:
        assert _coverage(db, document, version) == (1, 0)
        assert _pending(db, document, version)[1] == 0
        assert _read(db, document, version) == []
    _save(db, document, versions[0], [_preview(chunk)])
    assert _coverage(db, document, versions[0]) == (1, 1)


@pytest.mark.parametrize(("count", "expected_selects"), [(1, 3), (30, 3), (501, 5)])
def test_activation_evidence_checks_use_bounded_query_batches(evidence_db, count, expected_selects, record_property):
    engine, db, document, chunk = evidence_db
    version = uuid4()
    sources = [(document, chunk)]
    sources.extend(_source(db, document.tenant_id, document.dataset_id) for _ in range(count - 1))
    for source_document, source_chunk in sources:
        db.add(
            EnterpriseOntologyDocument(
                tenant_id=document.tenant_id,
                dataset_id=document.dataset_id,
                version_id=version,
                document_id=source_document.id,
                pipeline_hash="approved",
                chunks=[_preview(source_chunk).model_dump(mode="json")],
            )
        )
    db.commit()
    statements = []

    def record(conn, cursor, statement, parameters, context, executemany):
        if statement.lstrip().upper().startswith("SELECT"):
            statements.append(statement)

    event.listen(engine, "before_cursor_execute", record)
    try:
        _require(db, document, version)
    finally:
        event.remove(engine, "before_cursor_execute", record)
    record_property("document_count", count)
    record_property("select_count", len(statements))
    assert len(statements) == expected_selects
    assert db.scalars(select(EnterpriseOntologyDocument)).all()
