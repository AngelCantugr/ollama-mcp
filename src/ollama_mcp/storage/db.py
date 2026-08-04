"""SQLite connection and migration utilities."""

from __future__ import annotations

import os
import re
import sqlite3
from dataclasses import dataclass
from importlib import resources
from typing import NamedTuple

from ollama_mcp.logging import get_logger
from ollama_mcp.paths import create_data_file
from ollama_mcp.storage.evals_repo import EvalsRepo

_MIGRATIONS_PACKAGE = "ollama_mcp.storage.migrations"
_MIGRATION_PATTERN = re.compile(r"^(?P<version>[0-9]+)_.+\.sql$")

_log = get_logger("ollama_mcp.storage.db")


@dataclass(frozen=True)
class _Migration:
    version: int
    name: str
    sql: str


def _discover_migrations() -> list[_Migration]:
    migrations: list[_Migration] = []
    seen_versions: set[int] = set()

    for resource in resources.files(_MIGRATIONS_PACKAGE).iterdir():
        if not resource.is_file() or not resource.name.endswith(".sql"):
            continue

        match = _MIGRATION_PATTERN.match(resource.name)
        if match is None:
            raise ValueError(f"Malformed migration filename: {resource.name}")

        version = int(match.group("version"))
        if version in seen_versions:
            raise ValueError(f"Duplicate migration version: {version}")
        seen_versions.add(version)

        migrations.append(
            _Migration(
                version=version,
                name=resource.name,
                sql=resource.read_text(encoding="utf-8"),
            )
        )

    return sorted(migrations, key=lambda migration: migration.version)


def _resolve_db_path() -> str:
    """Resolve (and create if absent) the DB file under DATA_DIR."""
    db_filename = os.environ.get("DB_PATH", "evals.db")
    return str(create_data_file(db_filename))


def get_connection() -> sqlite3.Connection:
    """Open a hardened SQLite connection for eval storage."""
    return _open_connection(_resolve_db_path())


def _open_connection(db_path: str) -> sqlite3.Connection:
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    # WAL lets a reader proceed while a writer holds the lock; busy_timeout
    # turns transient lock contention into a bounded wait instead of an
    # immediate "database is locked" error.
    conn.execute("PRAGMA journal_mode = WAL")
    conn.execute("PRAGMA busy_timeout = 5000")
    return conn


def migrate(conn: sqlite3.Connection) -> None:
    """Apply all pending migrations in version order."""
    with conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS schema_version (
              version INTEGER PRIMARY KEY,
              applied_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
            """
        )

    row = conn.execute("SELECT COALESCE(MAX(version), 0) AS version FROM schema_version").fetchone()
    current_version = int(row["version"]) if row is not None else 0

    for migration in _discover_migrations():
        if migration.version <= current_version:
            continue

        with conn:
            conn.executescript(migration.sql)
            conn.execute(
                "INSERT INTO schema_version (version) VALUES (?)",
                (migration.version,),
            )

        _log.info("Applied migration %s (version=%s)", migration.name, migration.version)
        current_version = migration.version


# One live connection per resolved DB file, reused across tool calls. Tool
# handlers all run on the event-loop thread, so sequential sharing is safe;
# opening (and never closing) a connection per call leaked descriptors and
# re-ran migration discovery on every invocation. The cache key includes the
# file identity (dev, inode), not just the path: an externally deleted or
# replaced evals.db must trigger a reopen, not silent writes to a ghost inode.
class _CachedConn(NamedTuple):
    path: str
    identity: tuple[int, int]
    conn: sqlite3.Connection


_CACHED_CONN: _CachedConn | None = None


def _file_identity(db_path: str) -> tuple[int, int]:
    stat = os.stat(db_path)
    return (stat.st_dev, stat.st_ino)


def get_repo() -> EvalsRepo:
    """Return an EvalsRepo backed by the cached, migrated connection.

    The cache is keyed by resolved DB path + file identity, so a
    DATA_DIR/DB_PATH change (tests point each case at a fresh temp dir) or an
    external delete/replace of the DB file transparently closes the old
    connection and opens a fresh one. Migrations run once per opened
    connection, not once per tool call.
    """
    global _CACHED_CONN
    # create_data_file recreates a deleted DB file, so the stat below normally
    # has a file to see — a fresh (empty) file gets a new inode and therefore
    # misses the cache and re-migrates. External deletion can still race the
    # create/stat window, so one recreate retry closes the TOCTOU gap.
    db_path = _resolve_db_path()
    try:
        identity = _file_identity(db_path)
    except FileNotFoundError:
        db_path = _resolve_db_path()
        identity = _file_identity(db_path)

    if (
        _CACHED_CONN is not None
        and _CACHED_CONN.path == db_path
        and _CACHED_CONN.identity == identity
    ):
        # Liveness probe: a dead handle (stray close, interpreter-level
        # invalidation) must be evicted and reopened, not served forever as
        # retryable DB_ERRORs. Note SELECT 1 touches no b-tree pages, so
        # in-place FILE corruption is NOT detected here — that still
        # surfaces as per-query DB_ERRORs until restart.
        try:
            _CACHED_CONN.conn.execute("SELECT 1")
            return EvalsRepo(_CACHED_CONN.conn)
        except sqlite3.Error:
            _log.warning("cached DB connection failed liveness probe; reopening")

    close_cached_connection()
    conn = _open_connection(db_path)
    try:
        migrate(conn)
    except Exception:
        conn.close()
        raise
    _CACHED_CONN = _CachedConn(path=db_path, identity=identity, conn=conn)
    return EvalsRepo(conn)


def close_cached_connection() -> None:
    """Close and drop the cached connection (tests, shutdown).

    The cache slot is cleared even if close() raises — a half-closed
    connection must never be served to the next get_repo() call.
    """
    global _CACHED_CONN
    if _CACHED_CONN is not None:
        try:
            _CACHED_CONN.conn.close()
        finally:
            _CACHED_CONN = None
