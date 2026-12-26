"""Record which rag-chat user owns each voice clone. Clones made before this have no row: only admins reach them.

Revision ID: 0004
Revises: 0003
Create Date: 2026-12-26
"""

from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa

revision: str = "0004"
down_revision: Union[str, None] = "0003"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.create_table(
        "voice_clone_owners",
        sa.Column("engine", sa.String(), primary_key=True),
        sa.Column("companion_id", sa.String(), primary_key=True),
        sa.Column("user_id", sa.String(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
    )
    op.create_index("ix_voice_clone_owners_user_id", "voice_clone_owners", ["user_id"])


def downgrade() -> None:
    op.drop_index("ix_voice_clone_owners_user_id", table_name="voice_clone_owners")
    op.drop_table("voice_clone_owners")
