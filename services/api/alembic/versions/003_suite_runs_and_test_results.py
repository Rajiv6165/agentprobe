"""Add suite_runs and test_results tables for behavioral test reporting.

Revision ID: 003_suite_runs_and_test_results
Revises: 002_cassettes_and_replay_columns
Create Date: 2026-12-08 00:00:00.000000

"""

from collections.abc import Sequence

import sqlalchemy as sa
from sqlalchemy.dialects import postgresql

from alembic import op

revision: str = "003_suite_runs_and_test_results"
down_revision: str | None = "002_cassettes_and_replay_columns"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.create_table(
        "suite_runs",
        sa.Column("id", postgresql.UUID(as_uuid=True), primary_key=True),
        sa.Column(
            "project_id",
            postgresql.UUID(as_uuid=True),
            sa.ForeignKey("projects.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column("name", sa.String(length=255), nullable=False),
        sa.Column("git_sha", sa.String(length=64), nullable=True),
        sa.Column("branch", sa.String(length=255), nullable=True),
        sa.Column("ci_url", sa.String(length=1024), nullable=True),
        sa.Column("mode", sa.String(length=32), server_default="replay", nullable=False),
        sa.Column(
            "started_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.Column("ended_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("status", sa.String(length=32), server_default="running", nullable=False),
        sa.Column("total_tests", sa.Integer(), server_default="0", nullable=False),
        sa.Column("passed", sa.Integer(), server_default="0", nullable=False),
        sa.Column("failed", sa.Integer(), server_default="0", nullable=False),
        sa.Column("skipped", sa.Integer(), server_default="0", nullable=False),
        sa.Column("total_cost", sa.Float(), server_default="0.0", nullable=False),
        sa.Column("total_tokens", sa.Integer(), server_default="0", nullable=False),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
    )
    op.create_index("ix_suite_runs_project_started", "suite_runs", ["project_id", "started_at"])
    op.create_index("ix_suite_runs_branch", "suite_runs", ["branch"])
    op.create_index("ix_suite_runs_status", "suite_runs", ["status"])

    op.create_table(
        "test_results",
        sa.Column("id", postgresql.UUID(as_uuid=True), primary_key=True),
        sa.Column(
            "suite_run_id",
            postgresql.UUID(as_uuid=True),
            sa.ForeignKey("suite_runs.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column(
            "run_id",
            postgresql.UUID(as_uuid=True),
            sa.ForeignKey("runs.id", ondelete="SET NULL"),
            nullable=True,
        ),
        sa.Column("test_name", sa.String(length=255), nullable=False),
        sa.Column("node_id", sa.String(length=512), nullable=False),
        sa.Column("status", sa.String(length=32), nullable=False),
        sa.Column("duration_ms", sa.Float(), server_default="0.0", nullable=False),
        sa.Column(
            "assertions",
            postgresql.JSONB(astext_type=sa.Text()),
            server_default="[]",
            nullable=False,
        ),
        sa.Column(
            "divergences",
            postgresql.JSONB(astext_type=sa.Text()),
            server_default="[]",
            nullable=False,
        ),
        sa.Column("failure_message", sa.Text(), nullable=True),
        sa.Column(
            "cassette_id",
            postgresql.UUID(as_uuid=True),
            sa.ForeignKey("cassettes.id", ondelete="SET NULL"),
            nullable=True,
        ),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.UniqueConstraint("suite_run_id", "node_id", name="uq_test_results_suite_node"),
    )
    op.create_index("ix_test_results_suite_run_id", "test_results", ["suite_run_id"])
    op.create_index("ix_test_results_test_name", "test_results", ["test_name"])


def downgrade() -> None:
    op.drop_index("ix_test_results_test_name", table_name="test_results")
    op.drop_index("ix_test_results_suite_run_id", table_name="test_results")
    op.drop_table("test_results")

    op.drop_index("ix_suite_runs_status", table_name="suite_runs")
    op.drop_index("ix_suite_runs_branch", table_name="suite_runs")
    op.drop_index("ix_suite_runs_project_started", table_name="suite_runs")
    op.drop_table("suite_runs")
