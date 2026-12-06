import logging
import os
import time
from pathlib import Path
from contextlib import contextmanager
import psycopg
from psycopg.rows import dict_row

DATABASE_URL = os.environ.get("DATABASE_URL", "postgresql://swimmable:swimmable@localhost:5432/swimmable")
logger = logging.getLogger(__name__)


@contextmanager
def connection():
    with psycopg.connect(DATABASE_URL, row_factory=dict_row) as db:
        yield db


def wait_for_db(timeout: float = 30.0, interval: float = 1.0):
    """Wait for Postgres to accept connections during simultaneous container boot."""
    deadline = time.monotonic() + timeout
    while True:
        try:
            with connection() as db:
                db.execute("SELECT 1")
            return
        except psycopg.OperationalError as exc:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise
            delay = min(interval, remaining)
            logger.warning("Database not ready (%s); retrying in %.1fs", exc, delay)
            time.sleep(delay)


def migrate():
    with connection() as db:
        db.execute("SELECT pg_advisory_xact_lock(71820454)")
        db.execute("CREATE TABLE IF NOT EXISTS schema_migrations (version text PRIMARY KEY, applied_at timestamptz NOT NULL DEFAULT now())")
        for path in sorted((Path(__file__).parent / "migrations").glob("*.sql")):
            version = path.stem
            if db.execute("SELECT 1 FROM schema_migrations WHERE version=%s", (version,)).fetchone():
                continue
            db.execute(path.read_text())
            db.execute("INSERT INTO schema_migrations(version) VALUES (%s)", (version,))
