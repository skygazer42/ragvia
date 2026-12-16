"""Transactional proofs for a managed, single-sheet identity check.

A proof describes one exact projection and row scope. It never contains rows,
permission decisions or query results. Any row mutation invalidates it in the same
SQLite transaction. A schema change also invalidates it, including table replacement.
"""

import hashlib
import json
import sqlite3

from app.services.tables.store_paths import quote_sqlite_ident, sql_table_name_for_sheet

_CHECKS = "ragvia_identity_v1"


def _fingerprint(check: tuple[str, tuple]) -> str:
    return hashlib.sha256(json.dumps(check, ensure_ascii=True, separators=(",", ":")).encode()).hexdigest()


def is_verified(connection: sqlite3.Connection, sheet_index: int, check: tuple[str, tuple]) -> bool:
    """The caller keeps the read transaction open through the final aggregate."""
    if not connection.in_transaction:
        raise RuntimeError("Identity verification requires a pinned transaction")
    if not connection.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", (_CHECKS,)).fetchone():
        return False
    row = connection.execute(f"SELECT digest, schema_version FROM {_CHECKS} WHERE sheet=?", (sheet_index,)).fetchone()
    return bool(
        row and row[0] == _fingerprint(check) and row[1] == connection.execute("PRAGMA schema_version").fetchone()[0]
    )


def verify_in_write_transaction(connection: sqlite3.Connection, sheet_index: int, check: tuple[str, tuple]) -> bool:
    """Certify at most one scope per sheet while preflight holds the writer lock."""
    if is_verified(connection, sheet_index, check):
        return True
    # The preview's earlier read transaction cannot establish what is in this transaction.
    if connection.execute(*check).fetchone() is not None:
        return False
    connection.execute(
        f"CREATE TABLE IF NOT EXISTS {_CHECKS} "
        "(sheet INTEGER PRIMARY KEY, digest TEXT NOT NULL, schema_version INTEGER NOT NULL)"
    )
    sheet = sql_table_name_for_sheet(sheet_index)
    table = quote_sqlite_ident(sheet)
    triggers = []
    for operation in ("INSERT", "UPDATE", "DELETE"):
        triggers.append(f"{_CHECKS}_{sheet_index}_{operation}")
        name = quote_sqlite_ident(triggers[-1])
        connection.execute(
            f"CREATE TRIGGER IF NOT EXISTS {name} AFTER {operation} ON {table} "
            f"BEGIN DELETE FROM {_CHECKS} WHERE sheet={sheet_index}; END"
        )
    # SQLite retains the old index and trigger names after a table rename. A name
    # collision must never let the replacement table use the old table's proof.
    bound = connection.execute(
        "SELECT COUNT(*) FROM sqlite_master WHERE type='trigger' AND tbl_name=? AND name IN (?,?,?)",
        (sheet, *triggers),
    ).fetchone()[0]
    if bound != len(triggers):
        return True  # The scan passed, but subsequent reads still need their own check.
    version = connection.execute("PRAGMA schema_version").fetchone()[0]
    connection.execute(
        f"INSERT OR REPLACE INTO {_CHECKS} (sheet, digest, schema_version) VALUES (?, ?, ?)",
        (sheet_index, _fingerprint(check), version),
    )
    return True
