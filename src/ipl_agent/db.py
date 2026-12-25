"""Database backends: Snowflake for real use, DuckDB over the mart CSVs for local dev and tests.

Both expose the same tables under a MARTS schema, so the same SQL runs on either
for the simple analytical queries the agent writes.
"""
from __future__ import annotations

import datetime as dt
import decimal
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

from .config import Settings
from .sql_guard import check_read_only

Row = tuple[Any, ...]


@dataclass
class QueryResult:
    columns: list[str]
    rows: list[Row]
    truncated: bool = False

    def as_text(self, max_rows: int = 50) -> str:
        """Render as a compact pipe table for prompts and the CLI."""
        if not self.rows:
            return "(0 rows)"
        lines = [" | ".join(self.columns)]
        for row in self.rows[:max_rows]:
            lines.append(" | ".join(_fmt(v) for v in row))
        shown = min(len(self.rows), max_rows)
        if len(self.rows) > max_rows or self.truncated:
            lines.append(f"... ({shown} rows shown{', more not fetched' if self.truncated else ''})")
        return "\n".join(lines)

    def as_dicts(self) -> list[dict[str, Any]]:
        return [dict(zip(self.columns, (_jsonable(v) for v in row))) for row in self.rows]


def _fmt(v: Any) -> str:
    if isinstance(v, float):
        return f"{v:.2f}"
    return str(v)


def _jsonable(v: Any) -> Any:
    if isinstance(v, decimal.Decimal):
        return float(v)
    if isinstance(v, (dt.date, dt.datetime)):
        return v.isoformat()
    return v


class Backend(Protocol):
    name: str

    def run(self, sql: str, max_rows: int | None = None) -> QueryResult: ...


class SnowflakeBackend:
    """Connects as the read-only IPL_AGENT user with key-pair auth."""

    name = "snowflake"

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self._conn: Any = None

    def _connect(self) -> Any:
        if self._conn is None:
            import snowflake.connector  # imported lazily so tests don't need credentials

            s = self.settings
            if not s.sf_account:
                raise RuntimeError("SNOWFLAKE_ACCOUNT is not set. See .env.example.")
            kwargs: dict[str, Any] = dict(
                account=s.sf_account,
                user=s.sf_user,
                private_key_file=s.sf_private_key_path,
                role=s.sf_role,
                warehouse=s.sf_warehouse,
                database=s.sf_database,
                schema="MARTS",
                session_parameters={
                    "QUERY_TAG": "ipl-agent",
                    "STATEMENT_TIMEOUT_IN_SECONDS": 30,
                },
            )
            if s.sf_private_key_passphrase:
                kwargs["private_key_file_pwd"] = s.sf_private_key_passphrase
            self._conn = snowflake.connector.connect(**kwargs)
        return self._conn

    def run(self, sql: str, max_rows: int | None = None) -> QueryResult:
        sql = check_read_only(sql)
        cur = self._connect().cursor()
        try:
            cur.execute(sql)
            columns = [d[0] for d in cur.description]
            limit = max_rows or self.settings.row_limit
            rows = [tuple(r) for r in cur.fetchmany(limit + 1)]
            return QueryResult(columns, rows[:limit], truncated=len(rows) > limit)
        finally:
            cur.close()


class DuckDBBackend:
    """Loads every CSV in the marts folder as MARTS.<FILE NAME>."""

    name = "duckdb"

    def __init__(self, marts_dir: str | Path = "data/marts", row_limit: int = 200) -> None:
        import duckdb

        self.row_limit = row_limit
        self.conn = duckdb.connect()
        self.conn.execute("CREATE SCHEMA marts")
        csvs = sorted(Path(marts_dir).glob("*.csv"))
        if not csvs:
            raise FileNotFoundError(f"No CSV files found in {marts_dir}")
        for csv in csvs:
            self.conn.execute(
                f"CREATE TABLE marts.{csv.stem} AS SELECT * FROM read_csv_auto(?)", [str(csv)]
            )

    @classmethod
    def from_tables(cls, tables: dict[str, tuple[list[str], list[Row]]]) -> "DuckDBBackend":
        """Build a tiny in-memory backend from Python data (used by tests)."""
        import duckdb

        self = cls.__new__(cls)
        self.row_limit = 200
        self.conn = duckdb.connect()
        self.conn.execute("CREATE SCHEMA marts")
        for name, (columns, rows) in tables.items():
            sample = rows[0]
            types = [_duck_type(v) for v in sample]
            cols = ", ".join(f"{c} {t}" for c, t in zip(columns, types))
            self.conn.execute(f"CREATE TABLE marts.{name} ({cols})")
            self.conn.executemany(
                f"INSERT INTO marts.{name} VALUES ({', '.join('?' * len(columns))})", rows
            )
        return self

    def run(self, sql: str, max_rows: int | None = None) -> QueryResult:
        sql = check_read_only(sql)
        limit = max_rows or self.row_limit
        cur = self.conn.execute(sql)
        columns = [d[0].upper() for d in cur.description]
        rows = [tuple(r) for r in cur.fetchmany(limit + 1)]
        return QueryResult(columns, rows[:limit], truncated=len(rows) > limit)


def _duck_type(v: Any) -> str:
    if isinstance(v, bool) or not isinstance(v, (int, float, dt.date)):
        return "VARCHAR"
    if isinstance(v, int):
        return "BIGINT"
    if isinstance(v, float):
        return "DOUBLE"
    return "DATE"


def make_backend(settings: Settings) -> Backend:
    if settings.backend == "duckdb":
        return DuckDBBackend(settings.duckdb_marts_dir, settings.row_limit)
    if settings.backend == "snowflake":
        return SnowflakeBackend(settings)
    raise ValueError(f"Unknown IPL_BACKEND: {settings.backend!r} (use 'snowflake' or 'duckdb')")
