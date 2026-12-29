"""One provider_configs row per (user_id, provider_name).

Two concurrent configure requests could each insert a row, and every later lookup for that pair then failed.
Of such duplicates the most recently updated row is kept and the others are deleted.

Revision ID: 0006
Revises: 0005
Create Date: 2026-12-28
"""

from typing import Sequence, Union

from alembic import op

revision: str = "0006"
down_revision: Union[str, None] = "0005"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None

_INDEX = "uq_provider_configs_user_provider"


def upgrade() -> None:
    op.execute(
        """
        DELETE FROM provider_configs WHERE id IN (
            SELECT id FROM (
                SELECT id, ROW_NUMBER() OVER (
                    PARTITION BY user_id, provider_name ORDER BY updated_at DESC NULLS LAST, id DESC
                ) AS position
                FROM provider_configs
            ) AS ranked
            WHERE position > 1
        )
        """
    )
    op.create_index(_INDEX, "provider_configs", ["user_id", "provider_name"], unique=True)


def downgrade() -> None:
    op.drop_index(_INDEX, table_name="provider_configs")
