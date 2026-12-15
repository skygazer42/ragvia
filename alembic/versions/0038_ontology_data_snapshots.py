"""Index immutable table snapshots by ontology version and observation time."""

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects.postgresql import JSONB

revision = "0038_ontology_data_snapshots"
down_revision = "0037_ontology_binding_jobs"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "enterprise_ontology_data_snapshots",
        sa.Column("id", sa.Uuid(), primary_key=True),
        sa.Column("tenant_id", sa.Uuid(), sa.ForeignKey("tenants.id", ondelete="CASCADE"), nullable=False),
        sa.Column("version_id", sa.Uuid(), sa.ForeignKey("enterprise_ontology_versions.id", ondelete="CASCADE"), nullable=False),
        sa.Column("request_id", sa.Uuid(), nullable=False),
        sa.Column("observed_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("captured_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("created_by", sa.String(255), nullable=False),
        sa.Column("label", sa.String(120), nullable=False),
        sa.Column("table_count", sa.Integer(), nullable=False),
        sa.Column("manifest", sa.JSON().with_variant(JSONB(), "postgresql"), nullable=False),
        sa.UniqueConstraint("version_id", "request_id", name="uq_ontology_snapshot_request"),
        sa.UniqueConstraint("version_id", "observed_at", name="uq_ontology_snapshot_observation"),
    )


def downgrade() -> None:
    op.drop_table("enterprise_ontology_data_snapshots")
