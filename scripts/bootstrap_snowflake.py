"""Build the whole warehouse from scratch in a fresh Snowflake account.

Runs sql/01-05 in order, uploads data/ipl_matches.ndjson to the stage in between,
fills in the agent's public key, and checks the result against known numbers.

It connects as a temporary admin service user (key-pair auth). Create that user
once in a Snowsight worksheet:

    CREATE USER IPL_ADMIN TYPE = SERVICE DEFAULT_ROLE = ACCOUNTADMIN
      RSA_PUBLIC_KEY = '<body of keys/admin_key.pub>';
    GRANT ROLE ACCOUNTADMIN TO USER IPL_ADMIN;

Usage:
    python scripts/bootstrap_snowflake.py --account ORG-ACCOUNT
    python scripts/bootstrap_snowflake.py --account ORG-ACCOUNT --drop-admin   # remove IPL_ADMIN afterwards
"""
from __future__ import annotations

import argparse
from pathlib import Path

import snowflake.connector

ROOT = Path(__file__).resolve().parent.parent
SQL = ROOT / "sql"


def run_file(conn: snowflake.connector.SnowflakeConnection, path: Path, replace: dict[str, str] | None = None) -> None:
    text = path.read_text()
    for old, new in (replace or {}).items():
        text = text.replace(old, new)
    print(f"-> {path.name}")
    for cur in conn.execute_string(text, remove_comments=True):
        cur.close()


def scalar(conn: snowflake.connector.SnowflakeConnection, sql: str) -> object:
    cur = conn.cursor()
    try:
        row = cur.execute(sql).fetchone()
        return row[0] if row else None
    finally:
        cur.close()


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--account", required=True)
    p.add_argument("--user", default="IPL_ADMIN")
    p.add_argument("--key", default=str(ROOT / "keys/admin_key.p8"))
    p.add_argument("--data", default=str(ROOT / "data/ipl_matches.ndjson"))
    p.add_argument("--drop-admin", action="store_true", help="drop the admin user when finished")
    args = p.parse_args()

    agent_pub = (ROOT / "keys/rsa_key.pub").read_text()
    agent_pub = "".join(line for line in agent_pub.splitlines() if "-----" not in line)

    conn = snowflake.connector.connect(
        account=args.account, user=args.user, private_key_file=args.key, role="ACCOUNTADMIN"
    )
    try:
        run_file(conn, SQL / "01_setup.sql")

        print(f"-> PUT {Path(args.data).name} to @ipl.raw.cricsheet_stage")
        cur = conn.cursor()
        cur.execute(f"PUT 'file://{Path(args.data).resolve()}' @ipl.raw.cricsheet_stage AUTO_COMPRESS = TRUE OVERWRITE = TRUE")
        cur.close()

        run_file(conn, SQL / "02_load_raw.sql")
        run_file(conn, SQL / "03_staging_deliveries.sql")
        run_file(conn, SQL / "04_marts.sql")
        run_file(conn, SQL / "05_agent_setup.sql", {"PASTE_PUBLIC_KEY_HERE": agent_pub})

        checks = {
            "matches loaded (expect 1243)": "SELECT COUNT(*) FROM ipl.raw.matches",
            "deliveries (expect 295557)": "SELECT COUNT(*) FROM ipl.staging.deliveries",
            "Kohli 2016 runs (expect 973)": "SELECT SUM(batter_runs) FROM ipl.staging.deliveries WHERE batter = 'V Kohli' AND season = 2016",
            "player_seasons rows (expect 3357)": "SELECT COUNT(*) FROM ipl.marts.player_seasons",
        }
        print()
        for label, sql in checks.items():
            print(f"{label}: {scalar(conn, sql)}")

        if args.drop_admin:
            cur = conn.cursor()
            cur.execute(f"DROP USER IF EXISTS {args.user}")
            cur.close()
            print(f"\nDropped {args.user}. The agent now has only its read-only user.")
    finally:
        conn.close()


if __name__ == "__main__":
    main()
