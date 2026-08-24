"""update api key schema

Revision ID: a1ed3f9f5f9b
Revises: 9ed64b9eb1bf
Create Date: 2026-08-24 23:42:46.755674

"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa
import sqlmodel


# revision identifiers, used by Alembic.
revision: str = 'a1ed3f9f5f9b'
down_revision: Union[str, Sequence[str], None] = '9ed64b9eb1bf'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
       """Upgrade schema."""
       op.execute("CREATE EXTENSION IF NOT EXISTS pgcrypto")

       with op.batch_alter_table("apikey", schema=None) as batch_op:
              batch_op.add_column(
                     sa.Column(
                            "active",
                            sa.Boolean(),
                            nullable=False,
                            server_default=sa.true(),
                     )
              )
              batch_op.alter_column("id", server_default=None)
              batch_op.alter_column(
                     "id",
                     existing_type=sa.INTEGER(),
                     type_=sa.Uuid(),
                     existing_nullable=False,
                     postgresql_using="gen_random_uuid()",
              )
              batch_op.alter_column("active", server_default=None)
              batch_op.alter_column(
                     "user_id",
                     existing_type=sa.INTEGER(),
                     nullable=False,
              )
              batch_op.create_index(
                     "ix_apikey_api_key_hash",
                     ["api_key_hash"],
                     unique=False,
              )


def downgrade() -> None:
       """Downgrade schema."""
       raise NotImplementedError("Downgrading UUID API-key IDs to integers is not supported")
