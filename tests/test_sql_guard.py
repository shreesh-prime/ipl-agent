import pytest

from ipl_agent.sql_guard import UnsafeSQLError, check_read_only


@pytest.mark.parametrize(
    "sql",
    [
        "SELECT 1",
        "select * from marts.batter_phase_stats;",
        "WITH t AS (SELECT 1 AS x) SELECT x FROM t",
        "```sql\nSELECT 1\n```",
        "SELECT * FROM t WHERE BATTER = 'Delete Me'",  # keyword inside a string is fine
        "-- drop table\nSELECT 1",  # keyword inside a comment is fine
    ],
)
def test_allows_read_only(sql: str) -> None:
    cleaned = check_read_only(sql)
    assert "SELECT" in cleaned.upper()
    assert not cleaned.endswith(";") and "```" not in cleaned


@pytest.mark.parametrize(
    "sql",
    [
        "",
        "DROP TABLE marts.batter_phase_stats",
        "SELECT 1; DROP TABLE x",
        "DELETE FROM marts.batter_phase_stats",
        "WITH t AS (SELECT 1) INSERT INTO x SELECT * FROM t",
        "CREATE TABLE x AS SELECT 1",
        "USE ROLE ACCOUNTADMIN",
        "GRANT ALL ON DATABASE ipl TO ROLE public",
    ],
)
def test_rejects_writes_and_multiple_statements(sql: str) -> None:
    with pytest.raises(UnsafeSQLError):
        check_read_only(sql)
