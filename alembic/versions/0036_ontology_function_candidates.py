"""Persist generated ontology function proposals, tests and explicit reviews."""

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects.postgresql import JSONB

revision = "0036_ontology_func_candidates"
down_revision = "0035_retrieval_read_indexes"
branch_labels = None
depends_on = None


def upgrade() -> None:
    payload = sa.JSON().with_variant(JSONB(), "postgresql")
    op.create_table(
        "enterprise_ontology_function_candidates",
        sa.Column("id", sa.Uuid(), primary_key=True),
        sa.Column("tenant_id", sa.Uuid(), sa.ForeignKey("tenants.id", ondelete="CASCADE"), nullable=False),
        sa.Column("ontology_id", sa.Uuid(), sa.ForeignKey("enterprise_ontologies.id", ondelete="CASCADE"), nullable=False),
        sa.Column("draft_revision", sa.Integer(), nullable=False),
        sa.Column("candidate_revision", sa.Integer(), nullable=False),
        sa.Column("function_id", sa.String(64), nullable=False),
        sa.Column("proposal", payload, nullable=False),
        sa.Column("requirement", sa.String(4000), nullable=False),
        sa.Column("definition_digest", sa.String(64), nullable=False),
        sa.Column("test_run", payload),
        sa.Column("reviewed_by", sa.String(255)),
        sa.Column("reviewed_at", sa.DateTime(timezone=True)),
        sa.Column("applied_revision", sa.Integer()),
        sa.Column("created_by", sa.String(255), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
    )
    op.create_index("ix_ontology_function_candidates_workspace", "enterprise_ontology_function_candidates", ["tenant_id", "ontology_id"])


def downgrade() -> None:
    op.drop_table("enterprise_ontology_function_candidates")
