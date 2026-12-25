"""Reject anything that isn't a single read-only query.

This is the first line of defense. The second (and the one that actually
matters) is that the agent connects as a Snowflake role that only has SELECT
on the marts schema, so even a query that slipped past this check could not
change data.
"""
from __future__ import annotations

import re


class UnsafeSQLError(ValueError):
    """Raised when generated SQL is not a single read-only statement."""


_FORBIDDEN = re.compile(
    r"\b(INSERT|UPDATE|DELETE|MERGE|CREATE|DROP|ALTER|TRUNCATE|GRANT|REVOKE|"
    r"CALL|EXECUTE|COPY|PUT|GET|REMOVE|UNDROP|USE|SET|UNSET|BEGIN|COMMIT|ROLLBACK)\b",
    re.IGNORECASE,
)


def _strip_comments_and_strings(sql: str) -> str:
    """Remove comments and string literals so keyword checks don't misfire.

    Without this, a player named in a string ('... Delete ...') or a comment
    would trip the forbidden-keyword check.
    """
    sql = re.sub(r"--[^\n]*", " ", sql)
    sql = re.sub(r"/\*.*?\*/", " ", sql, flags=re.DOTALL)
    sql = re.sub(r"'(?:[^']|'')*'", "''", sql)
    return sql


def clean_sql(sql: str) -> str:
    """Trim whitespace, markdown fences, and a single trailing semicolon."""
    sql = sql.strip()
    sql = re.sub(r"^```(?:sql)?\s*|\s*```$", "", sql, flags=re.IGNORECASE).strip()
    return sql.rstrip(";").strip()


def check_read_only(sql: str) -> str:
    """Return cleaned SQL if it is one SELECT/WITH statement, else raise."""
    cleaned = clean_sql(sql)
    if not cleaned:
        raise UnsafeSQLError("Empty query.")
    bare = _strip_comments_and_strings(cleaned)
    if ";" in bare:
        raise UnsafeSQLError("Only one statement is allowed.")
    if not re.match(r"^\s*(SELECT|WITH)\b", bare, re.IGNORECASE):
        raise UnsafeSQLError("Only SELECT or WITH queries are allowed.")
    match = _FORBIDDEN.search(bare)
    if match:
        raise UnsafeSQLError(f"Keyword not allowed in a read-only query: {match.group(1).upper()}")
    return cleaned
