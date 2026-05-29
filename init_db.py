"""
Create data/telecom_ops.db from the provided SQL scripts.

Usage (from project root):
    python scripts/init_db.py
"""

from __future__ import annotations

import sqlite3
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DB_PATH = PROJECT_ROOT / "data" / "telecom_ops.db"
SQL_DIR = PROJECT_ROOT / "sql"

SCRIPTS = ("01_schema.sql", "02_seed_data.sql")

EXPECTED_COUNTS = {
    "network_towers": 10,
    "billing_charges": 6,
}


def run_script(conn: sqlite3.Connection, path: Path) -> None:
    sql = path.read_text(encoding="utf-8")
    conn.executescript(sql)
    print(f"  OK  {path.name}")


def verify(conn: sqlite3.Connection) -> None:
    for table, expected_min in EXPECTED_COUNTS.items():
        row = conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()
        count = row[0] if row else 0
        status = "OK" if count >= expected_min else "WARN"
        print(f"  {status}  {table}: {count} rows (expected >= {expected_min})")

    dup = conn.execute(
        """
        SELECT COUNT(*) FROM billing_charges
        WHERE customer_id = 'CUST-10002' AND is_duplicate_flag = 1
        """
    ).fetchone()[0]
    print(f"  {'OK' if dup >= 1 else 'WARN'}  CUST-10002 duplicate charge row: {dup}")


def main() -> int:
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)

    if DB_PATH.exists():
        print(f"Removing existing database: {DB_PATH}")
        DB_PATH.unlink()

    print(f"Creating database: {DB_PATH}")
    conn = sqlite3.connect(DB_PATH)

    try:
        for name in SCRIPTS:
            path = SQL_DIR / name
            if not path.is_file():
                print(f"ERROR: missing {path}", file=sys.stderr)
                return 1
            run_script(conn, path)
        conn.commit()
        print("\nVerification:")
        verify(conn)
    finally:
        conn.close()

    print(f"\nDone. Database ready at: {DB_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
