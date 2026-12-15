"""Read and prepare ontology evidence without mixing document or ontology revisions."""

import re
from collections.abc import Collection, Iterator, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from hashlib import sha256
from uuid import UUID, uuid4

from fastapi import HTTPException
from pydantic import AwareDatetime, BaseModel
from sqlalchemy import Select, func, or_, select, tuple_, type_coerce
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Session
from sqlalchemy.sql.elements import ColumnElement

from app.infrastructure.hashing import stable_json_hash
from app.models.documents.records import Document, DocumentChunk
from app.models.knowledge_graph.enterprise_ontology import EnterpriseOntologyDocument
from app.rag.kg.enterprise_ontology.definition import OntologyDefinition
from app.rag.kg.enterprise_ontology.metadata import (
    DocumentMetadataReview,
    DocumentValidity,
    PolicyObservation,
    apply_metadata_review,
    document_metadata_candidate,
    read_document_metadata,
)
from app.rag.kg.enterprise_ontology.preview import ChunkPreview, PreviewEntity, PreviewRelation, chunk_source_hash
from app.rag.kg.extraction.evidence import EvidenceSpan
from app.services.documents.pipeline_versions import get_selected_pipeline_hash
from app.services.documents.read_scope import (
    completed_document_filter,
    filter_allowed_document_ids,
    get_allowed_document_id_sets,
    live_document_filter,
)

_DOCUMENT_BATCH_SIZE = 500
_EVIDENCE_BATCH_SIZE = 64


class ManualGraph(BaseModel):
    content_hash: str
    edited_by: str
    edited_at: AwareDatetime
    entities: list[PreviewEntity]
    relations: list[PreviewRelation]


class StoredChunkPreview(ChunkPreview):
    manual_graph: ManualGraph | None = None


def load_document_chunks(
    db: Session,
    tenant_id: UUID,
    account_id: str,
    document_id: UUID,
    pipeline_hash: str | None = None,
    *,
    limit: int | None = None,
    lock: bool = False,
) -> tuple[Document, str, list[DocumentChunk]]:
    doc = _read_document(db, tenant_id, account_id, document_id, lock=lock)
    selected = get_selected_pipeline_hash(doc.doc_metadata, pipeline_hash) or "legacy"
    statement = _chunk_statement(tenant_id, document_id, selected)
    if limit is not None:
        statement = statement.limit(limit)
    chunks = list(db.scalars(statement))
    if not chunks:
        raise HTTPException(status_code=404, detail="No readable chunks for the selected document version")
    return doc, selected, chunks


def _read_document(db: Session, tenant_id: UUID, account_id: str, document_id: UUID, *, lock: bool = False) -> Document:
    filter_allowed_document_ids(db, tenant_id, account_id, [document_id])
    statement = (
        select(Document)
        .where(Document.tenant_id == tenant_id, Document.id == document_id)
        .execution_options(populate_existing=True)
    )
    if lock:
        statement = statement.with_for_update()
    document = db.scalar(statement)
    if document is None:
        raise HTTPException(status_code=404, detail="Document not found")
    return document


def _chunk_statement(tenant_id: UUID, document_id: UUID, pipeline_hash: str) -> Select[tuple[DocumentChunk]]:
    return _current_chunk_statement(tenant_id, {document_id: pipeline_hash})


def _chunk_pipeline_scope(pipeline_hash: str) -> ColumnElement[bool]:
    stored_pipeline = DocumentChunk.doc_metadata["pipeline_hash"].as_string()
    scope = stored_pipeline == pipeline_hash
    if pipeline_hash == "legacy":
        scope = or_(scope, stored_pipeline.is_(None))
    return scope


def _current_chunk_statement(tenant_id: UUID, pipelines: dict[UUID, str]) -> Select[tuple[DocumentChunk]]:
    document_ids_by_pipeline: dict[str, list[UUID]] = {}
    for document_id, pipeline_hash in pipelines.items():
        document_ids_by_pipeline.setdefault(pipeline_hash, []).append(document_id)
    return (
        select(DocumentChunk)
        .where(
            DocumentChunk.tenant_id == tenant_id,
            DocumentChunk.disabled_at.is_(None),
            or_(
                *(
                    DocumentChunk.document_id.in_(document_ids) & _chunk_pipeline_scope(pipeline_hash)
                    for pipeline_hash, document_ids in document_ids_by_pipeline.items()
                )
            ),
        )
        .order_by(DocumentChunk.document_id, DocumentChunk.chunk_index, DocumentChunk.id)
        .execution_options(populate_existing=True)
    )


def content_hash(text: str) -> str:
    return sha256(text.encode()).hexdigest()


def invalidate_chunk_evidence(chunk: DocumentChunk) -> None:
    """Invalidate every ontology version, including extraction still in flight.

    Persist this revision in the same transaction as the source mutation. Evidence
    stays stored for review history, but cannot count as current or become visible.
    """
    metadata = dict(chunk.doc_metadata) if chunk.doc_metadata is not None else {}
    metadata["_ontology_source_revision"] = uuid4().hex
    chunk.doc_metadata = metadata


def preview_is_current(preview: ChunkPreview, chunk: DocumentChunk) -> bool:
    # Legacy payloads cannot prove source freshness. Prepare them once to capture it.
    return (
        preview.document_id == chunk.document_id
        and preview.chunk_id == chunk.id
        and chunk.disabled_at is None
        and preview.source_hash == chunk_source_hash(chunk)
    )


def visible_chunk(preview: StoredChunkPreview, chunk: DocumentChunk) -> ChunkPreview:
    manual = preview.manual_graph
    if manual is not None and manual.content_hash != content_hash(chunk.content):
        manual = None
    entities = []
    for entity in manual.entities if manual is not None else preview.entities:
        if span_matches(chunk.content, entity.evidence):
            attributes = {
                name: [value for value in values if span_matches(chunk.content, value.evidence)]
                for name, values in entity.attributes.items()
            }
            entities.append(entity.model_copy(update={"attributes": attributes}))
    ids = {entity.id for entity in entities}
    relations = [
        relation
        for relation in (manual.relations if manual is not None else preview.relations)
        if {relation.subject_id, relation.object_id} <= ids and span_matches(chunk.content, relation.evidence)
    ]
    return ChunkPreview(
        document_id=preview.document_id,
        chunk_id=preview.chunk_id,
        page=chunk.page_number,
        entities=entities,
        relations=relations,
        rejected=preview.rejected,
        extracted_at=preview.extracted_at,
        source_hash=preview.source_hash,
        metadata_candidates=[
            candidate
            for candidate in preview.metadata_candidates
            if candidate.chunk_id == chunk.id
            and candidate.page == chunk.page_number
            and span_matches(chunk.content, candidate.evidence)
        ],
    )


def _visible_previews(previews: list[StoredChunkPreview], chunks: dict[UUID, DocumentChunk]) -> list[ChunkPreview]:
    visible = []
    for preview in previews:
        chunk = chunks.get(preview.chunk_id)
        if chunk is None or not preview_is_current(preview, chunk):
            continue
        visible.append(visible_chunk(preview, chunk))
    return visible


def span_matches(text: str, evidence: EvidenceSpan) -> bool:
    return (
        0 <= evidence.start_char < evidence.end_char <= len(text)
        and text[evidence.start_char : evidence.end_char] == evidence.quote
    )


def stored_previews(row: EnterpriseOntologyDocument) -> list[StoredChunkPreview]:
    return [StoredChunkPreview.model_validate(item) for item in row.chunks]


@dataclass(frozen=True, slots=True)
class DocumentEvidence:
    document: Document
    pipeline_hash: str
    previews: list[tuple[ChunkPreview, DocumentChunk]]


def _preview_batch(
    db: Session, tenant_id: UUID, rows: Sequence[tuple[EnterpriseOntologyDocument, Document]]
) -> Iterator[DocumentEvidence]:
    current = [
        (row, doc, stored_previews(row))
        for row, doc in rows
        if row.document_id == doc.id
        and row.pipeline_hash == (get_selected_pipeline_hash(doc.doc_metadata, None) or "legacy")
    ]
    pipelines = {doc.id: row.pipeline_hash for row, doc, _ in current}
    chunk_ids = [item.chunk_id for _, _, previews in current for item in previews]
    if not chunk_ids:
        return
    chunks = {}
    statement = _current_chunk_statement(tenant_id, pipelines).order_by(None)
    for start in range(0, len(chunk_ids), _DOCUMENT_BATCH_SIZE):
        ids = chunk_ids[start : start + _DOCUMENT_BATCH_SIZE]
        chunks.update((chunk.id, chunk) for chunk in db.scalars(statement.where(DocumentChunk.id.in_(ids))))
    for row, doc, previews in current:
        visible = [
            (visible_chunk(item, chunk), chunk)
            for item in previews
            if item.document_id == doc.id
            and (chunk := chunks.get(item.chunk_id)) is not None
            and preview_is_current(item, chunk)
        ]
        if visible:
            yield DocumentEvidence(doc, row.pipeline_hash, visible)


def current_document_previews(
    db: Session, row: EnterpriseOntologyDocument, document: Document
) -> list[tuple[ChunkPreview, DocumentChunk]]:
    if row.dataset_id != document.dataset_id or row.tenant_id != document.tenant_id:
        return []
    evidence = next(_preview_batch(db, document.tenant_id, [(row, document)]), None)
    return evidence.previews if evidence else []


def _live_documents(tenant_id: UUID, dataset_ids: Collection[UUID]):
    return (
        Document.tenant_id == tenant_id,
        Document.dataset_id.in_(dataset_ids),
        live_document_filter(),
    )


@dataclass(frozen=True, slots=True)
class PolicySource:
    document: Document
    pipeline: str
    chunks: list[DocumentChunk]
    validity: DocumentValidity

    def fingerprint(self) -> str:
        return stable_json_hash(
            (
                self.document.dataset_id,
                self.document.filename,
                self.pipeline,
                self.validity.effective_at,
                self.validity.expires_at,
                self.validity.expiry_required,
                [(chunk.id, chunk_source_hash(chunk)) for chunk in self.chunks],
            ),
            length=64,
        )


def load_policy_sources(
    db: Session,
    *,
    tenant_id: UUID,
    account_id: str,
    dataset_ids: Collection[UUID],
    source_ids: set[UUID],
    version_id: UUID,
    definition: OntologyDefinition,
    observation: PolicyObservation,
) -> dict[UUID, PolicySource]:
    """Read the same first four enabled chunks per policy for generation and replay."""
    if not source_ids:
        return {}
    allowed, _ = get_allowed_document_id_sets(db, tenant_id, account_id, list(source_ids))
    if not allowed:
        return {}
    docs = list(
        db.scalars(
            select(Document)
            .where(*_live_documents(tenant_id, dataset_ids), completed_document_filter(db), Document.id.in_(allowed))
            .execution_options(populate_existing=True)
        )
    )
    if not docs:
        return {}
    reviewed = {}
    if {"effective_at", "expires_at"} & definition.document_metadata.keys():
        # The reviewed dates can be on any page, even beyond the four excerpts included in the prompt.
        for row in iter_authorized_evidence(
            db,
            tenant_id=tenant_id,
            dataset_ids=dataset_ids,
            version_id=version_id,
            allowed_document_ids=[doc.id for doc in docs],
        ):
            reviewed[row.document.id] = read_document_metadata(definition, [preview for preview, _ in row.previews])
    sources = {}
    missing = read_document_metadata(definition, [])
    for doc in docs:
        validity = DocumentValidity.from_metadata(reviewed.get(doc.id, missing), doc.doc_metadata)
        if observation.status(validity) is not None:
            pipeline = get_selected_pipeline_hash(doc.doc_metadata, None) or "legacy"
            sources[doc.id] = PolicySource(doc, pipeline, [], validity)
    if not sources:
        return {}
    pipelines = {key: source.pipeline for key, source in sources.items()}
    rank = (
        func.row_number()
        .over(partition_by=DocumentChunk.document_id, order_by=(DocumentChunk.chunk_index, DocumentChunk.id))
        .label("position")
    )
    ranked = (
        _current_chunk_statement(tenant_id, pipelines)
        .order_by(None)
        .with_only_columns(DocumentChunk.id, rank)
        .subquery()
    )
    statement = (
        select(DocumentChunk)
        .join(ranked, ranked.c.id == DocumentChunk.id)
        .where(ranked.c.position <= 4)
        .order_by(DocumentChunk.document_id, ranked.c.position)
        .execution_options(populate_existing=True)
    )
    for chunk in db.scalars(statement):
        sources[chunk.document_id].chunks.append(chunk)
    return {key: item for key, item in sources.items() if item.chunks}


def _evidence_scope(db: Session, tenant_id: UUID, version_id: UUID, object_type: str | None):
    conditions = [
        EnterpriseOntologyDocument.tenant_id == tenant_id,
        EnterpriseOntologyDocument.dataset_id == Document.dataset_id,
        EnterpriseOntologyDocument.version_id == version_id,
    ]
    if object_type is not None and db.get_bind().dialect.name == "postgresql":
        # A necessary condition only. Manual edits can introduce an entirely new object type.
        chunks = type_coerce(EnterpriseOntologyDocument.chunks, JSONB)
        match = {"entities": [{"object_type": object_type}]}
        conditions.append(or_(chunks.contains([match]), chunks.contains([{"manual_graph": match}])))
    return conditions


def iter_authorized_evidence(
    db: Session,
    *,
    tenant_id: UUID,
    dataset_ids: Collection[UUID],
    version_id: UUID,
    allowed_document_ids: Collection[UUID],
    object_type: str | None = None,
) -> Iterator[DocumentEvidence]:
    """Hydrate an already authorized selection in document order, then stored preview order."""
    if not allowed_document_ids:
        return
    statement = (
        select(EnterpriseOntologyDocument, Document)
        .join(Document, Document.id == EnterpriseOntologyDocument.document_id)
        .where(
            *_live_documents(tenant_id, dataset_ids),
            completed_document_filter(db),
            Document.id.in_(allowed_document_ids),
            *_evidence_scope(db, tenant_id, version_id, object_type),
        )
        .order_by(Document.updated_at.desc(), Document.id)
        .execution_options(populate_existing=True)
    )
    if len(allowed_document_ids) > _EVIDENCE_BATCH_SIZE:
        statement = statement.execution_options(yield_per=_EVIDENCE_BATCH_SIZE)
    with db.execute(statement) as result:
        for batch in result.tuples().partitions(_EVIDENCE_BATCH_SIZE):
            yield from _preview_batch(db, tenant_id, batch)


def _evidence_candidates(
    db: Session,
    tenant_id: UUID,
    dataset_ids: Collection[UUID],
    version_id: UUID,
    object_type: str | None,
    business_key: str | None,
) -> Iterator[Sequence[UUID]]:
    candidates = select(Document.id).where(
        *_live_documents(tenant_id, dataset_ids),
        completed_document_filter(db),
        select(EnterpriseOntologyDocument.document_id)
        .where(
            *_evidence_scope(db, tenant_id, version_id, object_type),
            EnterpriseOntologyDocument.document_id == Document.id,
        )
        .exists(),
    )
    if business_key and db.get_bind().dialect.name == "postgresql":
        # Grounded keys must occur in a current quote. Digits survive Unicode case folding
        # and a run of three can use the existing pg_trgm index on enabled chunks.
        digits = max(re.findall(r"[0-9]{3,}", business_key), key=len, default="")
        if digits:
            matching = select(DocumentChunk.document_id).where(
                DocumentChunk.tenant_id == tenant_id,
                DocumentChunk.disabled_at.is_(None),
                DocumentChunk.content.regexp_match(rf"(^|[^0-9]){digits}([^0-9]|$)"),
            )
            candidates = candidates.where(Document.id.in_(matching))
    candidates = candidates.order_by(Document.updated_at.desc(), Document.id)
    with db.scalars(candidates.execution_options(yield_per=_DOCUMENT_BATCH_SIZE)) as ids:
        yield from ids.partitions()


def iter_readable_evidence(
    db: Session,
    *,
    tenant_id: UUID,
    account_id: str,
    dataset_ids: Collection[UUID],
    version_id: UUID,
    document_ids: Collection[UUID] | None,
    object_type: str | None = None,
    business_key: str | None = None,
) -> Iterator[DocumentEvidence]:
    """Explicit selections fit in one ACL batch. Stream only IDs for unscoped questions."""
    batches = (
        _evidence_candidates(db, tenant_id, dataset_ids, version_id, object_type, business_key)
        if document_ids is None
        else (document_ids,)
    )
    for batch in batches:
        allowed, _ = get_allowed_document_id_sets(db, tenant_id, account_id, list(batch))
        yield from iter_authorized_evidence(
            db,
            tenant_id=tenant_id,
            dataset_ids=dataset_ids,
            version_id=version_id,
            allowed_document_ids=allowed,
            object_type=object_type if document_ids is not None else None,
        )


def read_evidence_row(
    db: Session, document: Document, version_id: UUID, pipeline_hash: str
) -> EnterpriseOntologyDocument:
    row = db.get(EnterpriseOntologyDocument, (version_id, document.id, pipeline_hash), populate_existing=True)
    if row is None or row.tenant_id != document.tenant_id or row.dataset_id != document.dataset_id:
        raise HTTPException(status_code=404, detail="No ontology evidence for the selected document version")
    return row


def load_document_evidence(
    db: Session,
    *,
    tenant_id: UUID,
    account_id: str,
    document_id: UUID,
    version_id: UUID,
    pipeline_hash: str | None = None,
) -> tuple[Document, str, list[ChunkPreview]]:
    document, selected, chunks = load_document_chunks(db, tenant_id, account_id, document_id, pipeline_hash)
    row = read_evidence_row(db, document, version_id, selected)
    return document, selected, _visible_previews(stored_previews(row), {chunk.id: chunk for chunk in chunks})


def save_document_evidence(
    db: Session,
    *,
    tenant_id: UUID,
    document: Document,
    version_id: UUID,
    pipeline_hash: str,
    previews: list[ChunkPreview],
) -> EnterpriseOntologyDocument:
    locked = db.scalar(
        select(Document.id)
        .where(Document.id == document.id, Document.tenant_id == tenant_id, Document.dataset_id == document.dataset_id)
        .with_for_update()
    )
    if locked is None:
        raise HTTPException(status_code=404, detail="Document not found")
    return _save_locked_evidence(db, document, version_id, pipeline_hash, previews)


def _binding_source(
    db: Session,
    *,
    tenant_id: UUID,
    dataset_id: UUID,
    account_id: str,
    document_id: UUID,
    pipeline_hash: str,
    lock: bool,
) -> Document:
    statement = (
        _published_documents(tenant_id, dataset_id)
        .where(Document.id == document_id, completed_document_filter(db))
        .execution_options(populate_existing=True)
    )
    document = db.scalar(statement.with_for_update() if lock else statement)
    if document is None or (get_selected_pipeline_hash(document.doc_metadata, None) or "legacy") != pipeline_hash:
        raise HTTPException(status_code=409, detail="Document or active pipeline changed during ontology binding")
    filter_allowed_document_ids(db, tenant_id, account_id, [document.id])
    return document


def load_binding_chunks(
    db: Session,
    *,
    tenant_id: UUID,
    dataset_id: UUID,
    account_id: str,
    document_id: UUID,
    pipeline_hash: str,
) -> list[DocumentChunk]:
    _binding_source(
        db,
        tenant_id=tenant_id,
        dataset_id=dataset_id,
        account_id=account_id,
        document_id=document_id,
        pipeline_hash=pipeline_hash,
        lock=False,
    )
    chunks = list(db.scalars(_chunk_statement(tenant_id, document_id, pipeline_hash)))
    if not chunks:
        raise HTTPException(status_code=409, detail="No enabled chunks for the selected binding pipeline")
    return chunks


def save_binding_evidence(
    db: Session,
    *,
    tenant_id: UUID,
    dataset_id: UUID,
    account_id: str,
    document_id: UUID,
    version_id: UUID,
    pipeline_hash: str,
    previews: list[ChunkPreview],
) -> EnterpriseOntologyDocument:
    """After model work, lock and recheck the original binding target before persisting."""
    document = _binding_source(
        db,
        tenant_id=tenant_id,
        dataset_id=dataset_id,
        account_id=account_id,
        document_id=document_id,
        pipeline_hash=pipeline_hash,
        lock=True,
    )
    return _save_locked_evidence(db, document, version_id, pipeline_hash, previews)


def _save_locked_evidence(
    db: Session,
    document: Document,
    version_id: UUID,
    pipeline_hash: str,
    previews: list[ChunkPreview],
) -> EnterpriseOntologyDocument:
    tenant_id = document.tenant_id
    chunks = {
        chunk.id: chunk
        for chunk in db.scalars(
            select(DocumentChunk)
            .where(
                DocumentChunk.tenant_id == tenant_id,
                DocumentChunk.document_id == document.id,
                _chunk_pipeline_scope(pipeline_hash),
            )
            .order_by(DocumentChunk.chunk_index, DocumentChunk.id)
            .with_for_update()
            .execution_options(populate_existing=True)
        )
    }
    serialized = [StoredChunkPreview.model_validate(preview.model_dump()) for preview in previews]
    for preview in serialized:
        chunk = chunks.get(preview.chunk_id)
        if chunk is None or preview.document_id != document.id:
            raise HTTPException(status_code=409, detail="Document chunks changed during ontology extraction")
        digest = chunk_source_hash(chunk)
        if preview.source_hash is None and preview.extracted_at is None:
            # Synchronous/manual placeholders take their source and page from this transaction.
            preview.page = chunk.page_number
            preview.source_hash = digest
        elif preview.source_hash != digest or preview.page != chunk.page_number:
            raise HTTPException(status_code=409, detail="Document chunks changed during ontology extraction")
    key = version_id, document.id, pipeline_hash
    row = db.get(EnterpriseOntologyDocument, key, populate_existing=True)
    if row is None:
        row = EnterpriseOntologyDocument(
            version_id=version_id,
            document_id=document.id,
            pipeline_hash=pipeline_hash,
            tenant_id=tenant_id,
            dataset_id=document.dataset_id,
        )
        db.add(row)
    elif row.tenant_id != tenant_id:
        raise HTTPException(status_code=409, detail="Document ownership changed during ontology extraction")
    elif row.dataset_id != document.dataset_id:
        # A document can change datasets without changing its pipeline or chunk IDs.
        row.dataset_id = document.dataset_id
        row.chunks = []
    retained: dict[UUID, StoredChunkPreview] = {}
    if row.chunks:
        stored = {preview.chunk_id: preview for preview in stored_previews(row)}
        retained = {
            chunk_id: preview
            for chunk_id, preview in stored.items()
            if chunk_id in chunks and preview_is_current(preview, chunks[chunk_id])
        }
        reviewable = dict(retained)
        for chunk_id, preview in stored.items():
            chunk = chunks.get(chunk_id)
            if (
                chunk is not None
                and preview.source_hash is None
                and preview.document_id == document.id
                and preview.page == chunk.page_number
                and "_ontology_source_revision" not in (chunk.doc_metadata if chunk.doc_metadata is not None else {})
            ):
                reviewable[chunk_id] = preview
        for preview in serialized:
            if preview.chunk_id not in reviewable:
                continue
            previous = visible_chunk(reviewable[preview.chunk_id], chunks[preview.chunk_id])
            candidates = {candidate.id: candidate for candidate in preview.metadata_candidates}
            candidates.update({candidate.id: candidate for candidate in previous.metadata_candidates})
            preview.metadata_candidates = list(candidates.values())
            manual = stored[preview.chunk_id].manual_graph
            if manual is not None and manual.content_hash == content_hash(chunks[preview.chunk_id].content):
                preview.manual_graph = manual
    retained.update({preview.chunk_id: preview for preview in serialized})
    row.chunks = [retained[chunk_id].model_dump(mode="json") for chunk_id in chunks if chunk_id in retained]
    db.commit()
    db.refresh(row)
    return row


def review_document_metadata(
    db: Session,
    *,
    tenant_id: UUID,
    account_id: str,
    document_id: UUID,
    version_id: UUID,
    definition: OntologyDefinition,
    request: DocumentMetadataReview,
    pipeline_hash: str | None = None,
) -> EnterpriseOntologyDocument:
    document = _read_document(db, tenant_id, account_id, document_id, lock=True)
    selected = get_selected_pipeline_hash(document.doc_metadata, pipeline_hash) or "legacy"
    row = read_evidence_row(db, document, version_id, selected)
    chunks = {chunk.id: chunk for chunk in db.scalars(_chunk_statement(tenant_id, document_id, selected))}
    stored = stored_previews(row)
    visible = _visible_previews(stored, chunks)
    if not visible:
        raise HTTPException(status_code=404, detail="No readable chunks for the selected ontology evidence")
    field = definition.document_metadata.get(request.field)
    if field is None:
        raise ValueError(f"Unknown document metadata field {request.field}")

    by_chunk = {preview.chunk_id: preview for preview in visible}
    stored_by_chunk = {preview.chunk_id: preview for preview in stored}
    candidate_ids = list(request.candidate_ids)
    for manual in request.manual_values:
        preview = by_chunk.get(manual.chunk_id)
        if preview is None:
            raise ValueError("Manual metadata requires a readable chunk from the selected document version")
        chunk = chunks[manual.chunk_id]
        if not manual.start_char < manual.end_char <= len(chunk.content):
            raise ValueError("Manual metadata span is outside the source chunk")
        raw = chunk.content[manual.start_char : manual.end_char]
        candidate = document_metadata_candidate(
            field,
            field=request.field,
            chunk_id=chunk.id,
            page=chunk.page_number,
            raw=raw,
            evidence=EvidenceSpan(raw, manual.start_char, manual.end_char, "quote"),
            origin="manual",
        )
        if all(item.id != candidate.id for item in preview.metadata_candidates):
            preview.metadata_candidates.append(candidate)
            stored_by_chunk[chunk.id].metadata_candidates.append(candidate)
        candidate_ids.append(candidate.id)

    apply_metadata_review(
        definition,
        visible,
        request.model_copy(update={"candidate_ids": candidate_ids}),
        reviewed_by=account_id,
        reviewed_at=datetime.now(UTC),
    )
    selected_ids = set(candidate_ids)
    for preview in stored:
        for candidate in preview.metadata_candidates:
            if candidate.field == request.field and candidate.id not in selected_ids:
                candidate.confirmed_at = None
                candidate.confirmed_by = None
    row.chunks = [preview.model_dump(mode="json") for preview in stored]
    db.commit()
    db.refresh(row)
    return row


def _published_documents(tenant_id: UUID, dataset_id: UUID) -> Select[tuple[Document]]:
    return select(Document).where(*_live_documents(tenant_id, [dataset_id]))


def _published_pipelines(
    db: Session, tenant_id: UUID, dataset_id: UUID, *, lock: bool = False
) -> tuple[dict[UUID, str], dict[UUID, str]]:
    statement = (
        _published_documents(tenant_id, dataset_id)
        .with_only_columns(Document.id, Document.filename, Document.doc_metadata, completed_document_filter(db))
        .order_by(Document.id)
    )
    filenames = {}
    pipelines = {}
    for doc_id, filename, metadata, ready in db.execute(statement.with_for_update() if lock else statement):
        filenames[doc_id] = filename
        if ready:
            pipelines[doc_id] = get_selected_pipeline_hash(metadata, None) or "legacy"
    return filenames, pipelines


@dataclass(frozen=True)
class _DocumentCoverage:
    pipeline_hash: str
    chunk_ids: set[UUID]
    prepared_ids: set[UUID]


def _dataset_coverage(
    db: Session, *, tenant_id: UUID, dataset_id: UUID, version_id: UUID, pipelines: dict[UUID, str]
) -> Iterator[tuple[UUID, _DocumentCoverage]]:
    items = list(pipelines.items())
    # Bound IN lists, SQL expression size, and evidence materialization per read.
    for start in range(0, len(items), _DOCUMENT_BATCH_SIZE):
        batch = dict(items[start : start + _DOCUMENT_BATCH_SIZE])
        coverage = {
            document_id: _DocumentCoverage(pipeline_hash, set(), set()) for document_id, pipeline_hash in batch.items()
        }
        chunks = {
            chunk.id: chunk
            for chunk in db.scalars(
                _current_chunk_statement(tenant_id, batch).execution_options(populate_existing=True)
            )
        }
        for chunk in chunks.values():
            coverage[chunk.document_id].chunk_ids.add(chunk.id)
        rows = db.scalars(
            select(EnterpriseOntologyDocument)
            .where(
                EnterpriseOntologyDocument.tenant_id == tenant_id,
                EnterpriseOntologyDocument.dataset_id == dataset_id,
                EnterpriseOntologyDocument.version_id == version_id,
                tuple_(EnterpriseOntologyDocument.document_id, EnterpriseOntologyDocument.pipeline_hash).in_(
                    list(batch.items())
                ),
            )
            .execution_options(populate_existing=True)
        )
        for row in rows:
            state = coverage[row.document_id]
            if state.chunk_ids:
                state.prepared_ids.update(
                    preview.chunk_id
                    for preview in stored_previews(row)
                    if preview.chunk_id in chunks
                    and preview.document_id == row.document_id
                    and preview_is_current(preview, chunks[preview.chunk_id])
                )
        yield from coverage.items()


def dataset_evidence_coverage(
    db: Session, *, tenant_id: UUID, dataset_id: UUID, version_id: UUID | None
) -> tuple[int, int]:
    documents = _published_documents(tenant_id, dataset_id)
    if version_id is None:
        return db.execute(documents.with_only_columns(func.count(Document.id))).scalar_one(), 0
    filenames, pipelines = _published_pipelines(db, tenant_id, dataset_id)
    prepared = 0
    for _, state in _dataset_coverage(
        db, tenant_id=tenant_id, dataset_id=dataset_id, version_id=version_id, pipelines=pipelines
    ):
        if state.chunk_ids and state.chunk_ids <= state.prepared_ids:
            prepared += 1
    return len(filenames), prepared


@dataclass(frozen=True, slots=True)
class PendingPipeline:
    pipeline_hash: str
    # New documents need all their chunks. Keep IDs only for partially prepared documents.
    missing: frozenset[UUID] | None

    def needs(self, chunk: DocumentChunk) -> bool:
        return self.missing is None or chunk.id in self.missing


def pending_dataset_pipelines(
    db: Session, *, tenant_id: UUID, dataset_id: UUID, version_id: UUID, account_id: str | None = None
) -> tuple[dict[UUID, PendingPipeline], int]:
    _, pipelines = _published_pipelines(db, tenant_id, dataset_id)
    pending_pipelines = {}
    already_prepared = 0
    for document_id, state in _dataset_coverage(
        db, tenant_id=tenant_id, dataset_id=dataset_id, version_id=version_id, pipelines=pipelines
    ):
        if not state.chunk_ids:
            continue
        if state.chunk_ids <= state.prepared_ids:
            already_prepared += 1
        else:
            missing = frozenset(state.chunk_ids - state.prepared_ids) if state.prepared_ids else None
            pending_pipelines[document_id] = PendingPipeline(state.pipeline_hash, missing)
    if account_id is not None:
        # Only pending documents need model access. Strict activation still checks every source.
        ids = list(pending_pipelines)
        for start in range(0, max(1, len(ids)), _DOCUMENT_BATCH_SIZE):
            batch = ids[start : start + _DOCUMENT_BATCH_SIZE]
            allowed, _ = get_allowed_document_id_sets(db, tenant_id, account_id, batch)
            for document_id in batch:
                if document_id not in allowed:
                    del pending_pipelines[document_id]
    return pending_pipelines, already_prepared


def list_unprepared_dataset_documents(
    db: Session, *, tenant_id: UUID, dataset_id: UUID, version_id: UUID, account_id: str | None = None
) -> tuple[list[tuple[Document, str, list[DocumentChunk]]], int]:
    """Return the complete chunk inventory of each incomplete document."""
    pending_pipelines, already_prepared = pending_dataset_pipelines(
        db, tenant_id=tenant_id, dataset_id=dataset_id, version_id=version_id, account_id=account_id
    )
    statement = _published_documents(tenant_id, dataset_id).order_by(Document.id)
    pending = []
    items = list(pending_pipelines.items())
    for start in range(0, len(items), _DOCUMENT_BATCH_SIZE):
        batch = {doc_id: state.pipeline_hash for doc_id, state in items[start : start + _DOCUMENT_BATCH_SIZE]}
        pending_documents = list(db.scalars(statement.where(Document.id.in_(batch))))
        chunks_by_document: dict[UUID, list[DocumentChunk]] = {document_id: [] for document_id in batch}
        for chunk in db.scalars(_current_chunk_statement(tenant_id, batch)):
            chunks_by_document[chunk.document_id].append(chunk)
        for document in pending_documents:
            chunks = chunks_by_document[document.id]
            if chunks:
                pending.append((document, batch[document.id], chunks))
    return pending, already_prepared


def require_dataset_evidence(
    db: Session, *, tenant_id: UUID, dataset_id: UUID, version_id: UUID, account_id: str
) -> None:
    # Evidence preparation and review lock the document before writing.
    filenames, pipelines = _published_pipelines(db, tenant_id, dataset_id, lock=True)

    def unavailable(document_id: UUID, issue: str) -> HTTPException:
        allowed_ids, _ = get_allowed_document_id_sets(db, tenant_id, account_id, [document_id], check_member=False)
        detail = (
            f"Document {filenames[document_id]} ({document_id}) {issue}"
            if document_id in allowed_ids
            else "Document evidence is not ready for this version"
        )
        return HTTPException(status_code=409, detail=detail)

    for document_id in filenames:
        if document_id not in pipelines:
            raise unavailable(document_id, "has no completed pipeline")
    for document_id, state in _dataset_coverage(
        db, tenant_id=tenant_id, dataset_id=dataset_id, version_id=version_id, pipelines=pipelines
    ):
        if not state.chunk_ids:
            issue = "has no enabled chunks in its current pipeline"
        else:
            missing_ids = sorted(str(chunk_id) for chunk_id in state.chunk_ids - state.prepared_ids)
            if not missing_ids:
                continue
            issue = f"is missing prepared evidence for chunks {', '.join(missing_ids)}"
        raise unavailable(document_id, issue)
