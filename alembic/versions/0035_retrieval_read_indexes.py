"""Index metadata-anchor text and exact chunk-position reads."""

from sqlalchemy import text

from alembic import op

revision = "0035_retrieval_read_indexes"
down_revision = "0034_ontology_action_workflows"
branch_labels = None
depends_on = None

INDEXES = {
    "ix_document_chunks_tenant_document_chunk_index": "(tenant_id, document_id, chunk_index)",
    "ix_document_chunks_metadata_text_trgm_active": (
        "USING GIN (((metadata::text)) gin_trgm_ops) WHERE disabled_at IS NULL"
    ),
}


def upgrade() -> None:
    if op.get_bind().dialect.name != "postgresql":
        return
    with op.get_context().autocommit_block():
        for name, columns in INDEXES.items():
            valid = op.get_bind().scalar(
                text("SELECT indisvalid FROM pg_index WHERE indexrelid = to_regclass(:name)"), {"name": name}
            )
            if valid is False:
                op.drop_index(name, table_name="document_chunks", postgresql_concurrently=True)
            op.execute(f"CREATE INDEX CONCURRENTLY IF NOT EXISTS {name} ON document_chunks {columns}")


def downgrade() -> None:
    if op.get_bind().dialect.name != "postgresql":
        return
    with op.get_context().autocommit_block():
        for name in reversed(INDEXES):
            op.drop_index(name, table_name="document_chunks", if_exists=True, postgresql_concurrently=True)
