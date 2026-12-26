"""Record until when a voice clone's create may still finish on the engine, so nobody else can take its id.

Revision ID: 0005
Revises: 0004
Create Date: 2026-12-26
"""

from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa

revision: str = "0005"
down_revision: Union[str, None] = "0004"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.add_column("voice_clone_owners", sa.Column("pending_until", sa.DateTime(timezone=True), nullable=True))


def downgrade() -> None:
    op.drop_column("voice_clone_owners", "pending_until")
