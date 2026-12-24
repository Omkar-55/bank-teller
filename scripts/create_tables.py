"""Create the database tables from bank_teller/schema.sql.

Run: uv run --env-file .env python scripts/create_tables.py
DATABASE_URL decides which database branch is changed.
"""

import os
from pathlib import Path

import psycopg

SCHEMA = Path(__file__).resolve().parent.parent / "bank_teller" / "schema.sql"


def main() -> None:
    # One transaction: if any statement fails, nothing is created.
    with psycopg.connect(os.environ["DATABASE_URL"], connect_timeout=30) as conn:
        conn.execute(SCHEMA.read_text())
        branch = conn.execute("select current_setting('neon.branch_id', true)").fetchone()[0]
        tables = conn.execute(
            "select table_name from information_schema.tables "
            "where table_schema = 'public' order by table_name"
        ).fetchall()
    print("branch:", branch)
    print("tables:", ", ".join(t[0] for t in tables))


if __name__ == "__main__":
    main()
