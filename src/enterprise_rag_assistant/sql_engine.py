"""Defense-in-depth read-only SQL validator & analytical warehouse executors.

Security boundaries enforced BEFORE any query touches the database:
1. AST parsing via `sqlglot` (never brittle regexes alone):
   - Single statement only (blocks `; DROP TABLE ...` stacking).
   - Root must be a read-only `Query` (`SELECT` / `UNION` / `CTE` -> `SELECT`).
   - Entire AST is walked to reject DML/DDL/admin nodes even inside CTEs.
   - Strict table allowlist (`churn_runs`, `scored_accounts`, `dead_letter_records`)
     blocking `pg_catalog`, `information_schema`, `document_chunks`, etc.
   - Dangerous function denylist (`pg_sleep`, `pg_read_file`, `dblink`, etc.).
   - Automatic `LIMIT` injection or clamping (`<= max_rows`) to protect LLM context.
2. Database-engine enforcement:
   - `SQLiteWarehouseExecutor`: locks connection with `PRAGMA query_only = ON`.
   - `PostgresWarehouseExecutor`: runs inside `SET TRANSACTION READ ONLY` and
     `SET LOCAL statement_timeout` so the DB engine blocks writes & runaway scans.
"""

from __future__ import annotations

import logging
import sqlite3
import threading
import time
from importlib.resources import files
from typing import Any, Protocol

import sqlglot
from psycopg.rows import dict_row
from psycopg_pool import ConnectionPool
from sqlglot import exp
from sqlglot.errors import ParseError

from enterprise_rag_assistant.models import SqlQueryResult, SqlValidationResult

logger = logging.getLogger(__name__)

DEFAULT_ALLOWED_TABLES: frozenset[str] = frozenset(
    {"churn_runs", "scored_accounts", "dead_letter_records"}
)

_FORBIDDEN_AST_TYPES: tuple[type[exp.Expression], ...] = tuple(
    cls
    for name in (
        "Insert",
        "Update",
        "Delete",
        "Drop",
        "Create",
        "Alter",
        "Command",
        "Copy",
        "Grant",
        "Revoke",
        "TruncateTable",
        "Merge",
        "Set",
        "Transaction",
        "Commit",
        "Rollback",
        "LoadData",
        "Use",
        "Pragma",
        "Attach",
        "Detach",
        "Into",
    )
    if (cls := getattr(exp, name, None)) is not None
)

_FORBIDDEN_FUNCTIONS: frozenset[str] = frozenset(
    {
        "pg_sleep",
        "pg_read_file",
        "pg_read_binary_file",
        "pg_ls_dir",
        "pg_stat_file",
        "pg_terminate_backend",
        "pg_cancel_backend",
        "lo_import",
        "lo_export",
        "dblink",
        "dblink_exec",
        "dblink_connect",
        "load_extension",
        "randomblob",
    }
)

_FORBIDDEN_SCHEMAS: frozenset[str] = frozenset(
    {"pg_catalog", "information_schema", "pg_toast", "pg_temp"}
)

WAREHOUSE_SCHEMA_CATALOG: dict[str, dict[str, Any]] = {
    "churn_runs": {
        "description": "Nightly subscriber churn ingestion batch summaries.",
        "columns": {
            "run_id": "BIGINT PRIMARY KEY (highest run_id is the latest nightly batch)",
            "source": "TEXT ('inline_batch' | 'local_json' | 'upstream_api')",
            "generated_at": "TIMESTAMPTZ (ISO-8601 UTC timestamp)",
            "total_processed": "INTEGER (accounts scored in run)",
            "flagged_count": "INTEGER (high-risk accounts flagged)",
            "parse_errors": "INTEGER",
            "dead_letter_count": "INTEGER (malformed records quarantined)",
            "total_annual_rev_at_risk": "DOUBLE PRECISION (USD)",
        },
    },
    "scored_accounts": {
        "description": (
            "PII-free subscriber risk & retention eligibility snapshot per churn run."
        ),
        "columns": {
            "id": "BIGINT PRIMARY KEY",
            "run_id": "BIGINT FK -> churn_runs.run_id",
            "account_id": "TEXT (opaque non-PII ID, e.g. 'ACCT-1001')",
            "plan_tier": (
                "TEXT ('Platinum' | 'Gold' | 'Silver' | 'Bronze' | "
                "'Prepaid' | 'SMB-Flex')"
            ),
            "region": "TEXT ('West' | 'South' | 'North' | 'East')",
            "tenure_months": "INTEGER (active consecutive months)",
            "monthly_arpu": "DOUBLE PRECISION (USD monthly revenue)",
            "churn_probability": "DOUBLE PRECISION (0.0-1.0; >=0.80 is Critical band)",
            "risk_score": "INTEGER (0-100)",
            "risk_tier": "TEXT ('HIGH' | 'MEDIUM' | 'LOW')",
            "annual_rev_at_risk": "DOUBLE PRECISION (USD)",
            "last_credit_days_ago": (
                "INTEGER NULL (days since prior retention credit; <90 is ineligible)"
            ),
            "eip_days_past_due": (
                "INTEGER (>45 requires Financial Care before any retention promo)"
            ),
        },
    },
    "dead_letter_records": {
        "description": (
            "PII-scrubbed malformed subscriber payloads quarantined during ingestion."
        ),
        "columns": {
            "dlq_id": "BIGINT PRIMARY KEY",
            "run_id": "BIGINT FK -> churn_runs.run_id",
            "source": "TEXT",
            "request_id": "TEXT (X-Request-ID correlation token)",
            "account_id": "TEXT NULL",
            "error_summary": "TEXT",
            "status": "TEXT ('pending' | 'replayed' | 'discarded')",
            "occurred_at": "TIMESTAMPTZ",
        },
    },
}


class SqlSafetyError(ValueError):
    """Raised when a SQL statement fails AST read-only or allowlist checks."""


class WarehouseExecutor(Protocol):
    """Common read-only analytical warehouse interface (SQLite or PostgreSQL)."""

    backend_name: str

    def describe_schema(self) -> dict[str, Any]:
        """Return allowlisted table & column metadata for the SQL agent."""
        ...

    def execute_read_only(self, sql: str) -> SqlQueryResult:
        """Validate and execute a single read-only SQL query safely."""
        ...


def _extract_limit_value(limit_node: exp.Limit | None) -> int | None:
    if limit_node is None:
        return None
    expr = limit_node.expression
    if isinstance(expr, exp.Literal) and expr.is_int:
        try:
            return int(expr.this)
        except (TypeError, ValueError):
            return None
    return None


def validate_read_only_sql(
    sql: str,
    *,
    allowed_tables: frozenset[str] = DEFAULT_ALLOWED_TABLES,
    max_rows: int = 50,
    read_dialect: str = "postgres",
    target_dialect: str = "postgres",
) -> SqlValidationResult:
    """Parse and sanitize a SQL query via `sqlglot` AST inspection.

    Guarantees:
    - Single statement only.
    - Pure read-only query (`SELECT` / set operations / read-only CTEs).
    - Every referenced table is in `allowed_tables`.
    - No forbidden system schemas or dangerous database functions.
    - Enforced `LIMIT <= max_rows`.
    """
    if max_rows < 1:
        raise ValueError("max_rows must be >= 1.")

    cleaned = sql.strip()
    if not cleaned:
        raise SqlSafetyError("SQL query cannot be empty.")

    try:
        parsed = sqlglot.parse(cleaned, read=read_dialect)
    except ParseError as exc:
        raise SqlSafetyError(f"Invalid SQL syntax: {exc}") from exc

    statements = [stmt for stmt in parsed if stmt is not None]
    if len(statements) != 1:
        raise SqlSafetyError(
            "Only a single SQL statement is permitted (multi-statement SQL blocked)."
        )

    stmt = statements[0]
    if not isinstance(stmt, exp.Query):
        raise SqlSafetyError(
            f"Only read-only SELECT queries are permitted; got {type(stmt).__name__}."
        )

    # Walk full AST to catch writes/DDL even inside CTEs or subqueries
    for node in stmt.walk():
        if isinstance(node, _FORBIDDEN_AST_TYPES):
            raise SqlSafetyError(
                f"Forbidden SQL operation detected: {type(node).__name__}."
            )

        if isinstance(node, exp.Anonymous):
            fn_name = str(node.this).lower()
            if fn_name in _FORBIDDEN_FUNCTIONS:
                raise SqlSafetyError(f"Forbidden SQL function detected: {fn_name}.")
        elif isinstance(node, exp.Func):
            fn_name = node.sql_name().lower()
            if fn_name in _FORBIDDEN_FUNCTIONS:
                raise SqlSafetyError(f"Forbidden SQL function detected: {fn_name}.")

    # Collect locally defined CTE aliases so references to them pass table allowlist
    cte_names: set[str] = {
        cte.alias_or_name.lower()
        for cte in stmt.find_all(exp.CTE)
        if cte.alias_or_name
    }

    referenced_tables: list[str] = []
    for table in stmt.find_all(exp.Table):
        schema_name = (table.db or "").lower()
        if schema_name in _FORBIDDEN_SCHEMAS:
            raise SqlSafetyError(
                f"Access to system schema '{schema_name}' is forbidden."
            )
        if schema_name and schema_name != "public":
            raise SqlSafetyError(
                f"Cross-schema access to '{schema_name}' is forbidden."
            )

        table_name = table.name.lower()
        if not table_name:
            continue
        if table_name in cte_names:
            continue
        if table_name not in allowed_tables:
            allowed_list = ", ".join(sorted(allowed_tables))
            raise SqlSafetyError(
                f"Table '{table_name}' is not allowlisted. "
                f"Allowed tables: {allowed_list}."
            )
        if table_name not in referenced_tables:
            referenced_tables.append(table_name)

    # Enforce/clamp LIMIT so queries cannot dump huge tables into LLM context
    existing_limit = stmt.args.get("limit")
    requested_limit = _extract_limit_value(
        existing_limit if isinstance(existing_limit, exp.Limit) else None
    )
    if requested_limit is None or requested_limit > max_rows or requested_limit < 1:
        stmt = stmt.limit(max_rows)
        applied_limit = max_rows
    else:
        applied_limit = requested_limit

    sanitized_sql = stmt.sql(dialect=target_dialect)
    return SqlValidationResult(
        original_sql=cleaned,
        sanitized_sql=sanitized_sql,
        referenced_tables=tuple(referenced_tables),
        limit_applied=applied_limit,
    )


def _seed_churn_runs() -> list[tuple[Any, ...]]:
    return [
        (101, "upstream_api", "2026-12-17T06:00:00Z", 10, 5, 1, 1, 10840.0),
        (102, "upstream_api", "2026-12-18T06:00:00Z", 10, 6, 2, 2, 13412.0),
    ]


def _seed_scored_accounts() -> list[tuple[Any, ...]]:
    """Deterministic telecom subscriber dataset matching Q4 Retention Policy rules."""
    return [
        # --- Latest Run (run_id = 102) ---
        (
            1,
            102,
            "ACCT-1001",
            "Platinum",
            "West",
            36,
            165.0,
            0.88,
            88,
            "HIGH",
            1980.0,
            180,
            0,
        ),
        (
            2,
            102,
            "ACCT-1002",
            "Platinum",
            "West",
            28,
            148.0,
            0.84,
            84,
            "HIGH",
            1776.0,
            45,  # Ineligible: credit within last 90 calendar days!
            0,
        ),
        (
            3,
            102,
            "ACCT-1003",
            "Gold",
            "West",
            30,
            130.0,
            0.82,
            82,
            "HIGH",
            1560.0,
            None,  # Eligible, but >$100 in West during Dec -> Director override!
            0,
        ),
        (
            4,
            102,
            "ACCT-1004",
            "Gold",
            "North",
            22,
            105.0,
            0.72,
            72,
            "HIGH",
            1260.0,
            None,
            60,  # Ineligible: EIP > 45 days past due -> Financial Care first!
        ),
        (
            5,
            102,
            "ACCT-1005",
            "Silver",
            "East",
            15,
            82.0,
            0.68,
            68,
            "MEDIUM",
            984.0,
            None,
            0,
        ),
        (
            6,
            102,
            "ACCT-1006",
            "SMB-Flex",
            "South",
            40,
            320.0,
            0.91,
            91,
            "HIGH",
            3840.0,
            210,
            0,
        ),
        (
            7,
            102,
            "ACCT-1007",
            "Bronze",
            "South",
            14,
            64.0,
            0.81,
            81,
            "HIGH",
            768.0,
            None,
            0,
        ),
        (
            8,
            102,
            "ACCT-1008",
            "Prepaid",
            "North",
            14,
            45.0,
            0.83,
            83,
            "HIGH",
            540.0,
            120,
            0,
        ),
        (
            9,
            102,
            "ACCT-1009",
            "Platinum",
            "East",
            20,
            155.0,
            0.48,
            48,
            "MEDIUM",
            420.0,
            None,
            0,
        ),
        (
            10,
            102,
            "ACCT-1010",
            "Gold",
            "East",
            8,
            95.0,
            0.25,
            25,
            "LOW",
            284.0,
            None,
            0,
        ),
        # --- Prior Run (run_id = 101) for trend comparisons ---
        (
            11,
            101,
            "ACCT-1001",
            "Platinum",
            "West",
            35,
            165.0,
            0.79,
            79,
            "HIGH",
            1980.0,
            179,
            0,
        ),
        (
            12,
            101,
            "ACCT-1006",
            "SMB-Flex",
            "South",
            39,
            320.0,
            0.86,
            86,
            "HIGH",
            3840.0,
            209,
            0,
        ),
    ]


def _seed_dead_letter_records() -> list[tuple[Any, ...]]:
    return [
        (
            1,
            101,
            "upstream_api",
            "req-20261217-a1b2",
            "ACCT-9001",
            "Missing region code in upstream subscriber payload",
            "replayed",
            "2026-12-17T06:01:12Z",
        ),
        (
            2,
            102,
            "upstream_api",
            "req-20261218-c3d4",
            "ACCT-9042",
            "Unparseable monthly_arpu value ('N/A')",
            "pending",
            "2026-12-18T06:01:05Z",
        ),
        (
            3,
            102,
            "upstream_api",
            "req-20261218-c3d4",
            None,
            "Missing required account_id field",
            "pending",
            "2026-12-18T06:01:06Z",
        ),
    ]


class SQLiteWarehouseExecutor:
    """In-memory seeded analytical warehouse with SQLite `PRAGMA query_only = ON`.

    Used for fast, zero-infra unit tests, offline demos, and GitHub Actions CI.
    Accepts PostgreSQL-dialect SQL from the LLM and transpiles safely via `sqlglot`.
    """

    backend_name: str = "SQLiteWarehouseExecutor"

    def __init__(
        self,
        *,
        allowed_tables: frozenset[str] = DEFAULT_ALLOWED_TABLES,
        max_rows: int = 50,
    ) -> None:
        self._allowed_tables = allowed_tables
        self._max_rows = max_rows
        # MCP/async runtimes dispatch sync tools on worker threads; guard with a lock.
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(":memory:", check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._seed()
        # Engine-level read-only lock: even a bug in validation cannot mutate rows
        self._conn.execute("PRAGMA query_only = ON")

    def _seed(self) -> None:
        cur = self._conn.cursor()
        cur.executescript(
            """
            CREATE TABLE churn_runs (
                run_id INTEGER PRIMARY KEY,
                source TEXT NOT NULL,
                generated_at TEXT NOT NULL,
                total_processed INTEGER NOT NULL,
                flagged_count INTEGER NOT NULL,
                parse_errors INTEGER NOT NULL,
                dead_letter_count INTEGER NOT NULL,
                total_annual_rev_at_risk REAL NOT NULL
            );

            CREATE TABLE scored_accounts (
                id INTEGER PRIMARY KEY,
                run_id INTEGER NOT NULL,
                account_id TEXT NOT NULL,
                plan_tier TEXT NOT NULL,
                region TEXT NOT NULL,
                tenure_months INTEGER NOT NULL,
                monthly_arpu REAL NOT NULL,
                churn_probability REAL NOT NULL,
                risk_score INTEGER NOT NULL,
                risk_tier TEXT NOT NULL,
                annual_rev_at_risk REAL NOT NULL,
                last_credit_days_ago INTEGER,
                eip_days_past_due INTEGER NOT NULL
            );

            CREATE TABLE dead_letter_records (
                dlq_id INTEGER PRIMARY KEY,
                run_id INTEGER,
                source TEXT NOT NULL,
                request_id TEXT,
                account_id TEXT,
                error_summary TEXT NOT NULL,
                status TEXT NOT NULL,
                occurred_at TEXT NOT NULL
            );
            """
        )
        cur.executemany(
            "INSERT INTO churn_runs VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            _seed_churn_runs(),
        )
        cur.executemany(
            "INSERT INTO scored_accounts VALUES "
            "(?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            _seed_scored_accounts(),
        )
        cur.executemany(
            "INSERT INTO dead_letter_records VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            _seed_dead_letter_records(),
        )
        self._conn.commit()

    def describe_schema(self) -> dict[str, Any]:
        return {
            "dialect": "postgresql",
            "max_rows": self._max_rows,
            "tables": {
                name: info
                for name, info in WAREHOUSE_SCHEMA_CATALOG.items()
                if name in self._allowed_tables
            },
        }

    def execute_read_only(self, sql: str) -> SqlQueryResult:
        started = time.perf_counter()
        validation = validate_read_only_sql(
            sql,
            allowed_tables=self._allowed_tables,
            max_rows=self._max_rows,
            read_dialect="postgres",
            target_dialect="sqlite",
        )
        with self._lock:
            cur = self._conn.execute(validation.sanitized_sql)
            columns = tuple(desc[0] for desc in (cur.description or ()))
            raw_rows = cur.fetchmany(self._max_rows + 1)
        truncated = len(raw_rows) > self._max_rows
        rows = tuple(dict(r) for r in raw_rows[: self._max_rows])
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        return SqlQueryResult(
            executed_sql=validation.sanitized_sql,
            columns=columns,
            rows=rows,
            row_count=len(rows),
            truncated=truncated,
            latency_ms=round(elapsed_ms, 3),
        )

    def close(self) -> None:
        self._conn.close()


class PostgresWarehouseExecutor:
    """Live PostgreSQL read-only executor with transaction-level safety locks."""

    backend_name: str = "PostgresWarehouseExecutor"

    def __init__(
        self,
        database_url: str,
        *,
        allowed_tables: frozenset[str] = DEFAULT_ALLOWED_TABLES,
        max_rows: int = 50,
        statement_timeout_ms: int = 3000,
        min_size: int = 1,
        max_size: int = 5,
    ) -> None:
        if not database_url.strip():
            raise ValueError("database_url cannot be blank.")
        self._allowed_tables = allowed_tables
        self._max_rows = max_rows
        self._statement_timeout_ms = statement_timeout_ms
        self._pool: ConnectionPool[Any] = ConnectionPool(
            conninfo=database_url,
            min_size=min_size,
            max_size=max_size,
            kwargs={"row_factory": dict_row},
            open=True,
        )

    def close(self) -> None:
        self._pool.close()

    def __enter__(self) -> PostgresWarehouseExecutor:
        return self

    def __exit__(self, *args: object) -> None:
        self.close()

    def initialize_and_seed(self) -> None:
        """Create warehouse tables idempotently and seed sample rows if empty."""
        ddl_sql = (
            files("enterprise_rag_assistant.sql")
            .joinpath("002_init_warehouse_tables.sql")
            .read_text(encoding="utf-8")
        )
        with self._pool.connection() as conn:
            with conn.cursor() as cur:
                cur.execute(ddl_sql)
                cur.execute("SELECT COUNT(*) AS cnt FROM churn_runs")
                row = cur.fetchone()
                if row is not None and int(row["cnt"]) == 0:
                    cur.executemany(
                        """
                        INSERT INTO churn_runs (
                            run_id, source, generated_at, total_processed,
                            flagged_count, parse_errors, dead_letter_count,
                            total_annual_rev_at_risk
                        ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
                        ON CONFLICT (run_id) DO NOTHING
                        """,
                        _seed_churn_runs(),
                    )
                    cur.executemany(
                        """
                        INSERT INTO scored_accounts (
                            id, run_id, account_id, plan_tier, region,
                            tenure_months, monthly_arpu, churn_probability,
                            risk_score, risk_tier, annual_rev_at_risk,
                            last_credit_days_ago, eip_days_past_due
                        ) VALUES (
                            %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s
                        )
                        ON CONFLICT (id) DO NOTHING
                        """,
                        _seed_scored_accounts(),
                    )
                    cur.executemany(
                        """
                        INSERT INTO dead_letter_records (
                            dlq_id, run_id, source, request_id,
                            account_id, error_summary, status, occurred_at
                        ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
                        ON CONFLICT (dlq_id) DO NOTHING
                        """,
                        _seed_dead_letter_records(),
                    )
            conn.commit()

    def describe_schema(self) -> dict[str, Any]:
        return {
            "dialect": "postgresql",
            "max_rows": self._max_rows,
            "tables": {
                name: info
                for name, info in WAREHOUSE_SCHEMA_CATALOG.items()
                if name in self._allowed_tables
            },
        }

    def execute_read_only(self, sql: str) -> SqlQueryResult:
        started = time.perf_counter()
        validation = validate_read_only_sql(
            sql,
            allowed_tables=self._allowed_tables,
            max_rows=self._max_rows,
            read_dialect="postgres",
            target_dialect="postgres",
        )
        with self._pool.connection() as conn:
            with conn.cursor() as cur:
                # Database-level read-only + timeout guardrails inside transaction
                cur.execute("SET TRANSACTION READ ONLY")
                cur.execute(
                    "SELECT set_config('statement_timeout', %s, true)",
                    (f"{self._statement_timeout_ms}ms",),
                )
                cur.execute(validation.sanitized_sql)
                columns = tuple(desc.name for desc in (cur.description or ()))
                raw_rows = cur.fetchmany(self._max_rows + 1)
            conn.rollback()

        truncated = len(raw_rows) > self._max_rows
        rows = tuple(dict(r) for r in raw_rows[: self._max_rows])
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        return SqlQueryResult(
            executed_sql=validation.sanitized_sql,
            columns=columns,
            rows=rows,
            row_count=len(rows),
            truncated=truncated,
            latency_ms=round(elapsed_ms, 3),
        )
