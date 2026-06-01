"""
Create data/telecom_ops.db from the provided SQL scripts.

Usage:
    python init_db.py
"""

from __future__ import annotations

import sqlite3
import sys
from pathlib import Path

# Project root = folder containing init_db.py
PROJECT_ROOT = Path(__file__).resolve().parent

DB_PATH = PROJECT_ROOT / "data" / "telecom_ops.db"
SQL_DIR = PROJECT_ROOT / "sql"

SCRIPTS = (
    "01_schema.sql",
    "02_seed_data.sql",
)

EXPECTED_COUNTS = {
    "network_towers": 10,
    "billing_charges": 6,
}


def run_script(conn: sqlite3.Connection, path: Path) -> None:
    sql = path.read_text(encoding="utf-8")
    conn.executescript(sql)
    print(f"  OK  {path.name}")


def verify(conn: sqlite3.Connection) -> None:
    print("\nVerification:")

    for table, expected_min in EXPECTED_COUNTS.items():
        try:
            row = conn.execute(
                f"SELECT COUNT(*) FROM {table}"
            ).fetchone()

            count = row[0] if row else 0

            status = "OK" if count >= expected_min else "WARN"

            print(
                f"  {status}  {table}: "
                f"{count} rows "
                f"(expected >= {expected_min})"
            )

        except sqlite3.Error as e:
            print(f"  ERROR checking {table}: {e}")

    try:
        dup = conn.execute(
            """
            SELECT COUNT(*)
            FROM billing_charges
            WHERE customer_id = 'CUST-10002'
              AND is_duplicate_flag = 1
            """
        ).fetchone()[0]

        print(
            f"  {'OK' if dup >= 1 else 'WARN'} "
            f"CUST-10002 duplicate charge row: {dup}"
        )

    except sqlite3.Error as e:
        print(f"  ERROR checking duplicate charges: {e}")


def main() -> int:

    print("\n===== PATH DEBUG =====")
    print("PROJECT_ROOT :", PROJECT_ROOT)
    print("SQL_DIR      :", SQL_DIR)
    print("DB_PATH      :", DB_PATH)
    print("======================\n")

    # Check SQL folder exists
    if not SQL_DIR.exists():
        print(f"ERROR: SQL directory not found: {SQL_DIR}")
        return 1

    DB_PATH.parent.mkdir(parents=True, exist_ok=True)

    if DB_PATH.exists():
        print(f"Removing existing database: {DB_PATH}")
        DB_PATH.unlink()

    print(f"Creating database: {DB_PATH}")

    conn = sqlite3.connect(DB_PATH)

    try:

        for script_name in SCRIPTS:

            script_path = SQL_DIR / script_name

            if not script_path.exists():
                print(
                    f"ERROR: Missing SQL file:\n{script_path}",
                    file=sys.stderr,
                )
                return 1

            run_script(conn, script_path)

        conn.commit()

        verify(conn)

    except Exception as e:
        print(f"\nERROR: {e}")
        return 1

    finally:
        conn.close()

    print(f"\nDone. Database ready at:\n{DB_PATH}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())