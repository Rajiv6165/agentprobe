"""Add run_diffs and comparisons tables for behavior diffing and multi-run cohorts.

Revision ID: 004_run_diffs_and_comparisons
Revises: 003_suite_runs_and_test_results
Create Date: 2026-12-09 00:00:00.000000

"""

from collections.abc import Sequence

import sqlalchemy as sa
from sqlalchemy.dialects import postgresql

from alembic import op

revision: str = "004_run_diffs_and_comparisons"
down_revision: str | None = "003_suite_runs_and_test_results"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.create_table(
        "run_diffs",
        sa.Column("id", postgresql.UUID(as_uuid=True), primary_key=True),
        sa.Column(
            "project_id",
            postgresql.UUID(as_uuid=True),
            sa.ForeignKey("projects.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column(
            "run_a_id",
            postgresql.UUID(as_uuid=True),
            sa.ForeignKey("runs.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column(
            "run_b_id",
            postgresql.UUID(as_uuid=True),
            sa.ForeignKey("runs.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column("policy", postgresql.JSONB(), server_default="{}", nullable=False),
        sa.Column("policy_hash", sa.String(length=64), nullable=False),
        sa.Column("classification", sa.String(length=32), nullable=False),
        sa.Column("summary", postgresql.JSONB(), server_default="{}", nullable=False),
        sa.Column("result", postgresql.JSONB(), server_default="{}", nullable=False),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.UniqueConstraint("run_a_id", "run_b_id", "policy_hash", name="uq_run_diffs_pair_policy"),
    )
    op.create_index("ix_run_diffs_project_created", "run_diffs", ["project_id", "created_at"])
    op.create_index("ix_run_diffs_run_a", "run_diffs", ["run_a_id"])
    op.create_index("ix_run_diffs_run_b", "run_diffs", ["run_b_id"])
    op.create_index("ix_run_diffs_classification", "run_diffs", ["classification"])

    op.create_table(
        "comparisons",
        sa.Column("id", postgresql.UUID(as_uuid=True), primary_key=True),
        sa.Column(
            "project_id",
            postgresql.UUID(as_uuid=True),
            sa.ForeignKey("projects.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column("name", sa.String(length=255), nullable=False),
        sa.Column(
            "group_a_run_ids",
            postgresql.ARRAY(postgresql.UUID(as_uuid=True)),
            nullable=False,
        ),
        sa.Column(
            "group_b_run_ids",
            postgresql.ARRAY(postgresql.UUID(as_uuid=True)),
            nullable=False,
        ),
        sa.Column("policy", postgresql.JSONB(), server_default="{}", nullable=False),
        sa.Column("policy_hash", sa.String(length=64), nullable=False),
        sa.Column("verdict", sa.String(length=32), nullable=False),
        sa.Column("result", postgresql.JSONB(), server_default="{}", nullable=False),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
    )
    op.create_index("ix_comparisons_project_created", "comparisons", ["project_id", "created_at"])
    op.create_index("ix_comparisons_verdict", "comparisons", ["verdict"])


def downgrade() -> None:
    op.drop_index("ix_comparisons_verdict", table_name="comparisons")
    op.drop_index("ix_comparisons_project_created", table_name="comparisons")
    op.drop_table("comparisons")

    op.drop_index("ix_run_diffs_classification", table_name="run_diffs")
    op.drop_index("ix_run_diffs_run_b", table_name="run_diffs")
    op.drop_index("ix_run_diffs_run_a", table_name="run_diffs")
    op.drop_index("ix_run_diffs_project_created", table_name="run_diffs")
    op.drop_table("run_diffs")
