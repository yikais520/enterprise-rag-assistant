"""Unit and optional Postgres integration tests for the Week 11 read-only SQL engine."""

from __future__ import annotations

import os
import sqlite3

import pytest

from enterprise_rag_assistant.sql_engine import (
    PostgresWarehouseExecutor,
    SQLiteWarehouseExecutor,
    SqlSafetyError,
    validate_read_only_sql,
)


def test_validate_read_only_sql_allows_select_cte_join_and_clamps_limit() -> None:
    res = validate_read_only_sql(
        """
        WITH latest AS (SELECT MAX(run_id) AS run_id FROM churn_runs)
        SELECT a.account_id, a.plan_tier, a.annual_rev_at_risk
        FROM scored_accounts a
        JOIN latest l ON a.run_id = l.run_id
        WHERE a.region = 'West'
        ORDER BY a.annual_rev_at_risk DESC
        """,
        max_rows=25,
    )
    assert res.limit_applied == 25
    assert "LIMIT 25" in res.sanitized_sql.upper()
    assert set(res.referenced_tables) == {"churn_runs", "scored_accounts"}

    # Excessive LIMIT gets clamped down to max_rows
    clamped = validate_read_only_sql(
        "SELECT account_id FROM scored_accounts LIMIT 9999",
        max_rows=20,
    )
    assert clamped.limit_applied == 20
    assert "LIMIT 20" in clamped.sanitized_sql.upper()

    # Smaller LIMIT is preserved
    small = validate_read_only_sql(
        "SELECT account_id FROM scored_accounts LIMIT 5",
        max_rows=20,
    )
    assert small.limit_applied == 5
    assert "LIMIT 5" in small.sanitized_sql.upper()


@pytest.mark.parametrize(
    "malicious_sql",
    [
        "DROP TABLE scored_accounts",
        "DELETE FROM scored_accounts WHERE account_id = 'ACCT-1001'",
        "UPDATE scored_accounts SET risk_tier = 'LOW'",
        (
            "INSERT INTO churn_runs VALUES "
            "(999, 'inline_batch', '2026-12-19', 1, 0, 0, 0, 0)"
        ),
        "TRUNCATE TABLE dead_letter_records",
        "ALTER TABLE scored_accounts ADD COLUMN hacked TEXT",
        "SELECT * FROM scored_accounts; DROP TABLE churn_runs",
        "WITH d AS (DELETE FROM scored_accounts RETURNING *) SELECT * FROM d",
        "SELECT * INTO hacked_table FROM scored_accounts",
        "SELECT * FROM document_chunks",
        "SELECT * FROM pg_catalog.pg_tables",
        "SELECT * FROM information_schema.columns",
        "SELECT * FROM sqlite_master",
        "SELECT pg_sleep(5) FROM churn_runs",
        "SELECT pg_read_file('/etc/passwd')",
        "SELECT dblink('host=evil', 'SELECT 1')",
        "   ",
    ],
)
def test_validate_read_only_sql_blocks_writes_injections_and_disallowed_tables(
    malicious_sql: str,
) -> None:
    with pytest.raises(SqlSafetyError):
        validate_read_only_sql(malicious_sql)


def test_sqlite_warehouse_executor_queries_seeded_data_and_locks_read_only() -> None:
    wh = SQLiteWarehouseExecutor(max_rows=20)
    try:
        schema = wh.describe_schema()
        assert set(schema["tables"]) == {
            "churn_runs",
            "scored_accounts",
            "dead_letter_records",
        }

        res = wh.execute_read_only(
            """
            SELECT account_id, plan_tier, last_credit_days_ago
            FROM scored_accounts
            WHERE run_id = (SELECT MAX(run_id) FROM churn_runs)
              AND region = 'West'
            ORDER BY churn_probability DESC
            """
        )
        assert res.row_count == 3
        assert [r["account_id"] for r in res.rows] == [
            "ACCT-1001",
            "ACCT-1002",
            "ACCT-1003",
        ]
        # ACCT-1002 has a 45-day prior credit (90-day policy exception test case)
        assert res.rows[1]["last_credit_days_ago"] == 45

        # Verify SQLite engine itself enforces PRAGMA query_only = ON
        with pytest.raises(sqlite3.OperationalError):
            wh._conn.execute("DELETE FROM scored_accounts")
    finally:
        wh.close()


@pytest.mark.integration
def test_postgres_warehouse_executor_read_only_roundtrip() -> None:
    db_url = os.getenv("RAG_DATABASE_URL")
    if not db_url:
        pytest.skip(
            "Set RAG_DATABASE_URL to run PostgreSQL warehouse integration test."
        )

    with PostgresWarehouseExecutor(db_url, max_rows=20) as wh:
        wh.initialize_and_seed()
        res = wh.execute_read_only(
            """
            SELECT region, COUNT(*) AS acct_cnt
            FROM scored_accounts
            WHERE run_id = (SELECT MAX(run_id) FROM churn_runs)
            GROUP BY region
            ORDER BY region ASC
            """
        )
        assert res.row_count == 4
        assert sum(int(r["acct_cnt"]) for r in res.rows) == 10
