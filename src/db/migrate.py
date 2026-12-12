"""Apply migrations after the application's base schema has been provisioned."""

from pathlib import Path

from alembic import command
from alembic.config import Config
from sqlalchemy import create_engine, text
from sqlalchemy.pool import NullPool

from src.db.connection import get_conn


def upgrade_database() -> None:
    engine = create_engine(
        "postgresql+psycopg2://",
        creator=lambda: get_conn(register_pgvector=False),
        poolclass=NullPool,
    )
    try:
        with engine.begin() as conn:
            conn.execute(text("SELECT pg_advisory_xact_lock(74206901)"))
            config = Config()
            config.set_main_option("script_location", str(Path(__file__).with_name("migrations")))
            config.attributes["connection"] = conn
            command.upgrade(config, "head")
    finally:
        engine.dispose()


if __name__ == "__main__":
    upgrade_database()
