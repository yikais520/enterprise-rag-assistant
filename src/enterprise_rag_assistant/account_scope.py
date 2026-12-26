"""Match named-account agent lookups to the question, independently of RBAC."""

import re
from collections.abc import Mapping, Sequence
from typing import Any

import sqlglot
from sqlglot import exp
from sqlglot.errors import SqlglotError

ACCOUNT_ID = re.compile(r"\bACCT-[0-9]+\b", re.IGNORECASE | re.ASCII)
_ACCOUNT_TABLES = {"scored_accounts", "dead_letter_records"}


def requested_accounts(question: str) -> frozenset[str]:
    return frozenset(match.upper() for match in ACCOUNT_ID.findall(question))


def _ids_in_filter(predicate: exp.Expression) -> frozenset[str] | None:
    """Accept only positive, literal account_id equality or an explicit IN list."""
    if isinstance(predicate, exp.EQ):
        values = [predicate.expression]
    elif isinstance(predicate, exp.In) and not predicate.args.get("query"):
        values = predicate.expressions
    else:
        return None
    column = predicate.this
    if not isinstance(column, exp.Column) or column.name.lower() != "account_id":
        return None
    if not values or not all(
        isinstance(v, exp.Literal) and v.is_string for v in values
    ):
        return None
    return frozenset(v.name for v in values)


def matches_account_scope(sql: str, expected: frozenset[str]) -> bool:
    """Require a mandatory filter on the only account source, never a text match."""
    if not expected:
        return False
    try:
        statements = sqlglot.parse(sql, read="postgres")
    except SqlglotError:
        return False
    if len(statements) != 1 or not isinstance(statements[0], exp.Select):
        return False
    stmt = statements[0]
    source = stmt.args.get("from_")
    where = stmt.args.get("where")
    if not isinstance(source, exp.From) or not isinstance(where, exp.Where):
        return False
    table = source.this
    if not isinstance(table, exp.Table) or table.name.lower() not in _ACCOUNT_TABLES:
        return False
    # A second account source could read unrelated rows. Allow the usual
    # latest-run subquery over churn_runs, which contains no account data.
    if stmt.find(exp.Join, exp.With, exp.SetOperation) or table.alias_column_names:
        return False
    if any(
        t is not table and t.name.lower() != "churn_runs"
        for t in stmt.find_all(exp.Table)
    ):
        return False

    # Only split AND. Finding the right ID in one arm of OR proves nothing.
    pending = [where.this]
    matches = False
    while pending:
        term = pending.pop().unnest()
        if isinstance(term, exp.And):
            pending.extend([term.this, term.expression])
            continue
        ids = _ids_in_filter(term)
        if ids is not None:
            if ids != expected:
                return False
            matches = True
        elif any(c.name.lower() == "account_id" for c in term.find_all(exp.Column)):
            return False
    return matches


def rows_in_scope(rows: Sequence[Mapping[str, Any]], expected: frozenset[str]) -> bool:
    """Require each returned row to identify a requested account."""
    for row in rows:
        account = row.get("account_id")
        if not isinstance(account, str) or account not in expected:
            return False
    return True
