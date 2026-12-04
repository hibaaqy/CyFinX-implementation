"""Read-only CyFinX evidence tools, structured retrieval, and legacy code execution."""

import ast
import copy
import io
import json
import math
import signal
import statistics
import threading
import time as _time
from contextlib import redirect_stdout
from datetime import date, datetime, timedelta
from pathlib import Path
import sys
import re
import sqlite3


def _safe_strftime(value, fmt):
    """Format date/time values without lazy imports inside the restricted namespace."""
    if not isinstance(fmt, str):
        raise TypeError("strftime format must be a string")

    microseconds = f"{getattr(value, 'microsecond', 0):06d}"
    parts = []
    index = 0
    while index < len(fmt):
        if fmt[index] == "%" and index + 1 < len(fmt):
            token = fmt[index + 1]
            if token == "%":
                parts.append("%%")
            elif token == "f":
                parts.append(microseconds)
            else:
                parts.append(fmt[index:index + 2])
            index += 2
        else:
            parts.append(fmt[index])
            index += 1
    return _time.strftime("".join(parts), value.timetuple())


class _SafeDate(date):
    """Date constructor exposed to generated code without import access."""

    @classmethod
    def today(cls):
        current = datetime.now().date()
        return cls(current.year, current.month, current.day)

    def strftime(self, fmt):
        return _safe_strftime(self, fmt)


class _SafeDateTime(datetime):
    """Datetime constructor with a safe wrapper for the lazy strptime import."""

    @classmethod
    def strptime(cls, date_string, format):
        # datetime.strptime lazily imports _strptime. Calling it here (in the
        # trusted module namespace) avoids granting __import__ to generated code.
        parsed = datetime.strptime(date_string, format)
        return cls.fromisoformat(parsed.isoformat())

    @classmethod
    def today(cls):
        current = datetime.now()
        return cls(current.year, current.month, current.day)

    def date(self):
        current = super().date()
        return _SafeDate(current.year, current.month, current.day)

    def strftime(self, fmt):
        return _safe_strftime(self, fmt)


def _parse_timestamp(value):
    """Parse an ISO-like database timestamp or date/datetime value."""
    if isinstance(value, datetime):
        return value
    if isinstance(value, date):
        return datetime(value.year, value.month, value.day)
    if not isinstance(value, str) or not value.strip():
        raise ValueError("A timestamp string or datetime value is required.")
    return datetime.fromisoformat(value.strip().replace("Z", "+00:00"))


def shift_timestamp(value, days=0, hours=0, minutes=0, seconds=0):
    """Return ``value`` shifted by the given offsets, in the same text format.

    Generated code uses this to build case-anchored time-window filters, e.g.
    ``shift_timestamp(tx_time, hours=-24)``. Database timestamps are stored as
    ISO text; preserving the input format keeps string comparisons consistent.
    """
    for offset in (days, hours, minutes, seconds):
        if isinstance(offset, bool) or not isinstance(offset, (int, float)):
            raise TypeError("Time offsets must be numbers.")
    parsed = _parse_timestamp(value)
    shifted = parsed + timedelta(
        days=days, hours=hours, minutes=minutes, seconds=seconds
    )
    if isinstance(value, str):
        text = value.strip()
        separator = "T" if "T" in text else " "
        if len(text) == 10:
            return shifted.date().isoformat()
        timespec = "microseconds" if "." in text else "seconds"
        return shifted.isoformat(sep=separator, timespec=timespec)
    return shifted


def minutes_between(start, end):
    """Return elapsed minutes from ``start`` to ``end`` (negative if reversed)."""
    delta = _parse_timestamp(end) - _parse_timestamp(start)
    return round(delta.total_seconds() / 60.0, 3)


# Make the project root available for imports
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from app.database.connection import OPERATIONAL_DB_PATH
from app.database.models import Base
from app.utils.evidence_boundary import (
    cutoff_sql_text,
    enforce_evidence_boundary,
    normalize_timestamp,
    require_cutoff,
    sql_boundary_condition,
)


# Only registered operational tables can be accessed.
ALLOWED_TABLES = {
    table.name: {
        column.name for column in table.columns
    }
    for table in Base.metadata.sorted_tables
}

# Once the persistent SchemaRegistry has introspected the operational SQLite
# database, it becomes the authoritative runtime allowlist. Static SQLAlchemy
# metadata remains the bootstrap fallback only.
LIVE_SCHEMA_ALLOWLIST = None
LIVE_SCHEMA_DETAILS = None


def set_live_schema_registry(registry):
    """Make a verified live SchemaRegistry authoritative for all SQL checks."""
    global LIVE_SCHEMA_ALLOWLIST, LIVE_SCHEMA_DETAILS
    schemas = getattr(registry, "schemas", registry)
    if not isinstance(schemas, dict) or not schemas:
        raise ValueError("A non-empty live schema registry is required.")
    allowlist = {}
    details = {}
    for table, schema in schemas.items():
        columns = schema.get("columns", [])
        names = {
            item.get("name") if isinstance(item, dict) else str(item)
            for item in columns
        }
        names.discard(None)
        if not names:
            raise ValueError(f"Live schema for {table} has no columns.")
        allowlist[str(table)] = names
        details[str(table)] = copy.deepcopy(schema)
    LIVE_SCHEMA_ALLOWLIST = allowlist
    LIVE_SCHEMA_DETAILS = details
    return {
        "table_count": len(allowlist),
        "column_count": sum(len(items) for items in allowlist.values()),
    }


def clear_live_schema_registry():
    """Reset the runtime allowlist (used by isolated tests)."""
    global LIVE_SCHEMA_ALLOWLIST, LIVE_SCHEMA_DETAILS
    LIVE_SCHEMA_ALLOWLIST = None
    LIVE_SCHEMA_DETAILS = None


def _current_schema_allowlist():
    return LIVE_SCHEMA_ALLOWLIST if LIVE_SCHEMA_ALLOWLIST is not None else ALLOWED_TABLES


ALLOWED_OPERATORS = {
    "=", "!=", "<", "<=", ">", ">=", "LIKE",
    "IS NULL", "IS NOT NULL", "IN"
}

ALLOWED_AGGREGATIONS = {
    "COUNT", "SUM", "AVG", "MIN", "MAX"
}

DEFAULT_QUERY_LIMIT = 50
MAX_QUERY_LIMIT = 100


class RecoverableRetrievalExecutionError(ValueError):
    """A query-level SQLite error that may be corrected in the JSON request."""


class RetrievalIntegrityError(RuntimeError):
    """The trusted executor returned evidence that failed source verification."""


class RetrievalInfrastructureError(RuntimeError):
    """SQLite/OS failure that cannot be corrected by changing the JSON request."""


def connect_readonly():
    """Open the operational database in read-only mode."""

    if not OPERATIONAL_DB_PATH.exists():
        raise FileNotFoundError(
            f"Database not found: {OPERATIONAL_DB_PATH}"
        )

    uri = OPERATIONAL_DB_PATH.resolve().as_uri() + "?mode=ro"

    connection = sqlite3.connect(uri, uri=True)
    connection.row_factory = sqlite3.Row

    # Prevent database modifications through this connection.
    connection.execute("PRAGMA query_only = ON")

    return connection


def validate_table(table):
    if table not in _current_schema_allowlist():
        raise ValueError(f"Table not permitted: {table}")


def validate_column(table, column):
    validate_table(table)

    if column not in _current_schema_allowlist()[table]:
        raise ValueError(
            f"Column '{column}' does not exist in '{table}'"
        )


def quote_identifier(name):
    return '"' + name.replace('"', '""') + '"'


def list_tables():
    """List available operational evidence tables."""

    return sorted(_current_schema_allowlist().keys())


def describe_table(table):
    """Return live columns, primary keys and verified relationships."""

    validate_table(table)
    if LIVE_SCHEMA_DETAILS is not None and table in LIVE_SCHEMA_DETAILS:
        return copy.deepcopy(LIVE_SCHEMA_DETAILS[table])

    connection = connect_readonly()
    try:
        rows = connection.execute(
            f"PRAGMA table_info({quote_identifier(table)})"
        ).fetchall()

        foreign_keys = connection.execute(
            f"PRAGMA foreign_key_list({quote_identifier(table)})"
        ).fetchall()
    finally:
        connection.close()

    return {
        "table": table,
        "columns": [
            {
                "name": row["name"],
                "type": row["type"],
                "primary_key": bool(row["pk"]),
                "nullable": not bool(row["notnull"])
                and not bool(row["pk"])
            }
            for row in rows
        ],
        "foreign_keys": [
            {
                "column": row["from"],
                "referenced_table": row["table"],
                "referenced_column": row["to"]
            }
            for row in foreign_keys
        ]
    }


def build_filters(table, filters):
    """Build parameterized SQL conditions."""

    conditions = []
    parameters = []

    for item in filters or []:

        column = item["column"]
        operator = item["operator"].upper()
        value = item.get("value")

        validate_column(table, column)

        if operator not in ALLOWED_OPERATORS:
            raise ValueError(
                f"Unsupported filter operator: {operator}"
            )

        identifier = quote_identifier(column)
        if item.get("_datetime_compare") is True:
            # Internal executor-only flag: compare ISO timestamps by their
            # temporal value rather than SQLite's raw TEXT lexical ordering.
            identifier = f"julianday({identifier})"

        if operator == "IS NULL":
            conditions.append(f"{identifier} IS NULL")

        elif operator == "IS NOT NULL":
            conditions.append(f"{identifier} IS NOT NULL")

        elif operator == "IN":

            if not isinstance(value, list) or not value:
                raise ValueError(
                    "IN requires a non-empty list of values."
                )

            if len(value) > 200:
                raise ValueError("Too many IN values.")

            placeholders = ", ".join("?" for _ in value)

            conditions.append(
                f"{identifier} IN ({placeholders})"
            )

            parameters.extend(value)

        else:

            if value is None:
                raise ValueError(
                    "Use IS NULL or IS NOT NULL for null values."
                )

            value_expression = "julianday(?)" if item.get("_datetime_compare") is True else "?"
            conditions.append(f"{identifier} {operator} {value_expression}")

            parameters.append(value)

    where_clause = ""

    if conditions:
        where_clause = " WHERE " + " AND ".join(conditions)

    return where_clause, parameters


def _apply_boundary(table, where_clause, parameters, evidence_cutoff):
    """AND the alert-time boundary into a WHERE clause (parameterised)."""
    if evidence_cutoff is None:
        return where_clause, parameters
    condition, extra = sql_boundary_condition(
        table, cutoff_sql_text(require_cutoff(evidence_cutoff))
    )
    if not condition:
        return where_clause, parameters
    if where_clause:
        where_clause += " AND " + condition
    else:
        where_clause = " WHERE " + condition
    return where_clause, list(parameters) + extra


def query_evidence(
    table,
    columns,
    filters=None,
    order_by=None,
    descending=False,
    limit=DEFAULT_QUERY_LIMIT,
    evidence_cutoff=None,
    connection=None,
):
    """Retrieve selected evidence records from an operational table.

    ``evidence_cutoff`` (alert timestamp) excludes records created after the
    alert at the SQL level. It is supplied by the executor, never by
    generated code.
    """

    validate_table(table)

    if not columns:
        raise ValueError("Specify at least one column.")

    for column in columns:
        validate_column(table, column)

    if not isinstance(limit, int) or not 1 <= limit <= MAX_QUERY_LIMIT:
        raise ValueError(f"Limit must be between 1 and {MAX_QUERY_LIMIT}.")

    if order_by:
        validate_column(table, order_by)

    where_clause, parameters = build_filters(table, filters)
    where_clause, parameters = _apply_boundary(
        table, where_clause, parameters, evidence_cutoff
    )

    selected_columns = ", ".join(
        quote_identifier(column) for column in columns
    )

    sql = (
        f"SELECT {selected_columns} "
        f"FROM {quote_identifier(table)}"
        f"{where_clause}"
    )

    if order_by:
        direction = "DESC" if descending else "ASC"
        sql += f" ORDER BY {quote_identifier(order_by)} {direction}"

    sql += " LIMIT ?"
    parameters.append(limit)

    owns_connection = connection is None
    if owns_connection:
        connection = connect_readonly()
    try:
        rows = connection.execute(sql, parameters).fetchall()
    finally:
        if owns_connection:
            connection.close()

    return {
        "table": table,
        "columns": columns,
        "returned_records": len(rows),
        "limit": limit,
        "rows": [dict(row) for row in rows]
    }


def aggregate_evidence(
    table,
    group_by,
    metrics,
    filters=None,
    limit=DEFAULT_QUERY_LIMIT,
    evidence_cutoff=None,
    connection=None,
):
    """Calculate grouped statistics from operational evidence.

    ``evidence_cutoff`` restricts aggregation to records at or before the
    alert timestamp (executor-supplied).
    """

    validate_table(table)

    for column in group_by:
        validate_column(table, column)

    if not metrics:
        raise ValueError("Specify at least one metric.")

    if not isinstance(limit, int) or not 1 <= limit <= MAX_QUERY_LIMIT:
        raise ValueError(f"Limit must be between 1 and {MAX_QUERY_LIMIT}.")

    expressions = [
        quote_identifier(column)
        for column in group_by
    ]

    for metric in metrics:

        function = metric["function"].upper()
        column = metric.get("column")
        alias = metric.get("alias")

        if function not in ALLOWED_AGGREGATIONS:
            raise ValueError(
                f"Unsupported aggregation: {function}"
            )

        if not alias or not re.fullmatch(
            r"[A-Za-z_][A-Za-z0-9_]{0,49}", alias
        ):
            raise ValueError("Invalid metric alias.")

        if function == "COUNT" and column == "*":
            expression = "COUNT(*)"

        else:
            validate_column(table, column)

            expression = (
                f"{function}({quote_identifier(column)})"
            )

        expressions.append(
            f"{expression} AS {quote_identifier(alias)}"
        )

    where_clause, parameters = build_filters(table, filters)
    where_clause, parameters = _apply_boundary(
        table, where_clause, parameters, evidence_cutoff
    )

    sql = (
        "SELECT " + ", ".join(expressions)
        + f" FROM {quote_identifier(table)}"
        + where_clause
    )

    if group_by:
        sql += " GROUP BY " + ", ".join(
            quote_identifier(column)
            for column in group_by
        )

    sql += f" LIMIT {limit}"

    owns_connection = connection is None
    if owns_connection:
        connection = connect_readonly()
    try:
        rows = connection.execute(sql, parameters).fetchall()
    finally:
        if owns_connection:
            connection.close()

    return {
        "table": table,
        "group_by": group_by,
        "results": [dict(row) for row in rows]
    }


def run_tool(request):
    """Dispatch an FAA tool request to an approved operation."""

    action = request.get("action")

    if action == "list_tables":
        return list_tables()

    if action == "describe_table":
        return describe_table(request["table"])

    if action == "query":
        return query_evidence(
            table=request["table"],
            columns=request["columns"],
            filters=request.get("filters"),
            order_by=request.get("order_by"),
            descending=request.get("descending", False),
            limit=request.get("limit", DEFAULT_QUERY_LIMIT)
        )

    if action == "aggregate":
        return aggregate_evidence(
            table=request["table"],
            group_by=request.get("group_by", []),
            metrics=request["metrics"],
            filters=request.get("filters"),
            limit=request.get("limit", DEFAULT_QUERY_LIMIT)
        )

    raise ValueError(f"Unknown FAA tool action: {action}")


# ---------------------------------------------------------------------------
# Structured, deterministic Information-Gathering
# ---------------------------------------------------------------------------

def _retrieval_scalar(value):
    return value is None or isinstance(value, (str, int, float, bool))


def _primary_key_columns(table):
    """Return primary keys from the live registry, or model metadata fallback."""
    if LIVE_SCHEMA_DETAILS is not None and table in LIVE_SCHEMA_DETAILS:
        return list(LIVE_SCHEMA_DETAILS[table].get("primary_key", []))
    metadata_table = Base.metadata.tables.get(table)
    if metadata_table is None:
        return []
    return [column.name for column in metadata_table.primary_key.columns]


def normalize_missing_primary_keys(request, allowed_columns):
    """Add omitted primary keys to row queries when Planning authorised them.

    Planning's column-closure step already adds every selected table's primary
    key to its allowlist.  The retrieval model can still omit that key from its
    requested projection.  Since row-level evidence must retain stable source
    identifiers, add only those registered primary-key columns that are
    already present in Planning's allowlist.  Aggregation operations are left
    unchanged because aggregate rows are not citable source records.

    Returns ``(copied_request, normalization_notes)`` and never mutates the
    model's original response.  If Planning did not authorise a primary key,
    this function does not widen permissions; normal validation still fails.
    """
    normalized = copy.deepcopy(request)
    notes = []
    if not isinstance(normalized, dict):
        return normalized, notes

    queries = normalized.get("queries")
    if not isinstance(queries, list) or not isinstance(allowed_columns, dict):
        return normalized, notes

    for query in queries:
        if not isinstance(query, dict) or query.get("operation") != "query":
            continue
        table = query.get("table")
        columns = query.get("columns")
        if not isinstance(table, str) or not isinstance(columns, list):
            continue

        permitted = allowed_columns.get(table, ())
        if not isinstance(permitted, (list, tuple, set)):
            continue
        permitted = set(permitted)

        for primary_key in _primary_key_columns(table):
            if primary_key in permitted and primary_key not in columns:
                columns.append(primary_key)
                notes.append(
                    f"Added primary-key column {table}.{primary_key} to preserve "
                    "stable evidence record identification; it was already "
                    "authorised by Planning."
                )

    return normalized, notes


def normalize_known_retrieval_aliases(request):
    """Normalize a known receiver-ID alias for Beneficiaries retrieval.

    ``Receiver_ID`` is a Transactions column, not a Beneficiaries column.
    In Beneficiaries, an internal recipient customer ID is stored in
    ``Beneficiary_customer_ID`` and an external recipient account is stored in
    ``Beneficiary_account``.  If a model incorrectly asks for
    ``Beneficiaries.Receiver_ID`` as a filter, this function maps it only when
    the filter value unambiguously identifies one of those two value types.

    Returns ``(copied_request, normalization_notes)``.  Ambiguous values are
    rejected rather than guessed.
    """
    normalized = copy.deepcopy(request)
    notes = []
    if not isinstance(normalized, dict):
        return normalized, notes

    queries = normalized.get("queries")
    if not isinstance(queries, list):
        return normalized, notes

    customer_id_pattern = re.compile(r"C\d+\Z")
    for query in queries:
        if not isinstance(query, dict) or query.get("table") != "Beneficiaries":
            continue

        filters = query.get("filters", [])
        if not isinstance(filters, list):
            continue

        mapped_target = None
        for item in filters:
            if not isinstance(item, dict) or item.get("column") != "Receiver_ID":
                continue

            value = item.get("value")
            values = value if isinstance(value, list) else [value]
            if not values or not all(isinstance(v, str) and v.strip() for v in values):
                raise ValueError(
                    "Beneficiaries has no Receiver_ID column. Use "
                    "Beneficiary_customer_ID for internal receiver customer IDs "
                    "or Beneficiary_account for external account identifiers."
                )

            if all(customer_id_pattern.fullmatch(v.strip()) for v in values):
                target = "Beneficiary_customer_ID"
            elif all(not customer_id_pattern.fullmatch(v.strip()) for v in values):
                target = "Beneficiary_account"
            else:
                raise ValueError(
                    "A Beneficiaries Receiver_ID filter mixes internal customer IDs "
                    "and external account identifiers; split it into separate queries."
                )

            if mapped_target is not None and mapped_target != target:
                raise ValueError(
                    "A Beneficiaries query cannot mix internal receiver IDs and "
                    "external account identifiers in Receiver_ID filters."
                )
            mapped_target = target
            item["column"] = target
            notes.append(
                f"Mapped Beneficiaries.Receiver_ID to Beneficiaries.{target} "
                "using the receiver identifier's value format."
            )

        # Keep a selected alias consistent with the filter mapping.  Other
        # unsupported uses (for example ordering by Receiver_ID without a
        # receiver filter) are deliberately left for the validator to reject.
        if mapped_target and isinstance(query.get("columns"), list):
            query["columns"] = [
                mapped_target if column == "Receiver_ID" else column
                for column in query["columns"]
            ]

    return normalized, notes


def normalize_duplicate_retrieval_queries(request):
    """Drop exact duplicate query targets before validation/execution.

    Query labels and list ordering are presentation details. Identical
    parameterised retrieval operations should execute once, not consume
    database work or create duplicate evidence-manifest entries.
    """
    normalized = copy.deepcopy(request)
    notes = []
    if not isinstance(normalized, dict) or not isinstance(normalized.get("queries"), list):
        return normalized, notes

    seen = set()
    unique = []
    for query in normalized["queries"]:
        if not isinstance(query, dict):
            unique.append(query)
            continue
        target = {key: value for key, value in query.items() if key != "name"}
        if isinstance(target.get("columns"), list):
            target["columns"] = sorted(target["columns"])
        if isinstance(target.get("filters"), list):
            target["filters"] = sorted(
                target["filters"],
                key=lambda item: json.dumps(item, sort_keys=True, default=str),
            )
        if isinstance(target.get("group_by"), list):
            target["group_by"] = sorted(target["group_by"])
        if isinstance(target.get("metrics"), list):
            target["metrics"] = sorted(
                target["metrics"],
                key=lambda item: json.dumps(item, sort_keys=True, default=str),
            )
        signature = json.dumps(
            target, ensure_ascii=False, sort_keys=True, separators=(",", ":"),
            default=str,
        )
        if signature in seen:
            notes.append(
                f"Removed duplicate retrieval operation '{query.get('name', 'unnamed')}' "
                f"for {query.get('table', 'unknown table')}; the identical operation "
                "is already included in this request."
            )
            continue
        seen.add(signature)
        unique.append(query)

    normalized["queries"] = unique
    return normalized, notes


# Top-level keys of the canonical planning action (app/agents/action_registry).
# The retrieval model receives that action as context only; echoing it back is
# the v3.3.0 Kaggle failure mode and must be diagnosed precisely, never wrapped
# or converted into a query.
PLANNING_ACTION_KEYS = frozenset({
    "action_id", "description", "objective", "parameters", "registry_version",
    "selected_lead", "tables_to_inspect", "columns_to_retrieve",
    "expected_insight", "canonical_action_id",
})


def check_retrieval_request_envelope(request):
    """Reject anything other than ``{"queries": [...]}`` with a precise reason.

    This is the strict top-level contract; it never repairs or wraps input.
    """
    if not isinstance(request, dict):
        raise ValueError(
            "Retrieval request must contain only a 'queries' array; received "
            f"a JSON {type(request).__name__}, not an object."
        )
    keys = sorted(str(key) for key in request)
    if set(request) == {"queries"}:
        if not isinstance(request["queries"], list):
            raise ValueError(
                "Retrieval request must contain only a 'queries' array; 'queries' "
                f"is a {type(request['queries']).__name__}, not an array."
            )
        return
    planning_keys = sorted(set(keys) & PLANNING_ACTION_KEYS)
    if planning_keys and "queries" not in request:
        raise ValueError(
            "Retrieval request must contain only a 'queries' array. The response "
            f"reproduced the planning action (top-level keys {keys}). The planning "
            "action is input context only; return a NEW object whose only "
            "top-level key is \"queries\", containing retrieval operations "
            "(name, operation, table, columns, filters, ...)."
        )
    if "queries" not in request:
        raise ValueError(
            "Retrieval request must contain only a 'queries' array; the required "
            f"'queries' key is missing (top-level keys {keys})."
        )
    unexpected = [key for key in keys if key != "queries"]
    raise ValueError(
        "Retrieval request must contain only a 'queries' array; remove the "
        f"unexpected top-level key(s) {unexpected}."
    )


def validate_retrieval_request(
    request, *, allowed_tables, allowed_columns, case_time_anchor=None
):
    """Validate and normalise a model-produced JSON retrieval specification.

    The model cannot provide Python or SQL. It can only select from a bounded
    set of read-only query/aggregate operations, and every identifier is checked
    against Planning's table/column permissions before execution.
    """
    check_retrieval_request_envelope(request)

    queries = request.get("queries")
    if not isinstance(queries, list) or not 1 <= len(queries) <= 8:
        raise ValueError("Retrieval request must contain between 1 and 8 queries.")

    if not isinstance(allowed_tables, (list, tuple, set)) or not allowed_tables:
        raise ValueError("Planning must provide at least one allowed table.")
    permitted_tables = set(allowed_tables)

    if not isinstance(allowed_columns, dict):
        raise ValueError("Planning columns must be a table-to-columns mapping.")
    permitted_columns = {
        table: set(columns)
        for table, columns in allowed_columns.items()
    }
    if set(permitted_columns) != permitted_tables:
        raise ValueError(
            "Retrieval permissions must match the tables selected during Planning."
        )

    anchor = case_time_anchor or {}
    if not isinstance(anchor, dict):
        raise ValueError("Case time anchor must be an object.")

    normalised_queries = []
    seen_names = set()

    schema_validate_column = validate_column

    def check_selected_column(table, column, purpose):
        if not isinstance(column, str) or not column:
            raise ValueError(f"{purpose} must be a non-empty column name.")
        if column not in permitted_columns.get(table, set()):
            message = (
                f"{purpose} column was not selected during Planning: "
                f"{table}.{column}"
            )
            live = _current_schema_allowlist()
            if column not in live.get(table, set()):
                # The column does not exist in this table at all. Say so, and
                # name where it does exist, so a repair moves the field instead
                # of repeating it (observed: Transactions.Device_ID, ALT0000002).
                holders = sorted(
                    name for name, names in live.items()
                    if column in names and name != table
                )
                message += (
                    f". {table} has no column {column}"
                    + (f"; {column} exists in {holders}" if holders else "")
                    + f". Filter {table} only by its own allowed columns: "
                    + f"{sorted(permitted_columns.get(table, set()))}."
                )
            raise ValueError(message)
        schema_validate_column(table, column)
        return column

    def validate_filters(table, filters):
        if filters is None:
            filters = []
        if not isinstance(filters, list) or len(filters) > 20:
            raise ValueError("filters must be an array containing at most 20 items.")
        clean = []
        for item in filters:
            if not isinstance(item, dict) or set(item) - {"column", "operator", "value"}:
                raise ValueError("Each filter must contain column, operator and optional value.")
            column = check_selected_column(table, item.get("column"), "Filter")
            operator = item.get("operator")
            if not isinstance(operator, str):
                raise ValueError("Filter operator must be a string.")
            operator = operator.upper().strip()
            if operator not in ALLOWED_OPERATORS:
                raise ValueError(f"Unsupported filter operator: {operator}")
            entry = {"column": column, "operator": operator}
            if operator in ("IS NULL", "IS NOT NULL"):
                if "value" in item and item.get("value") is not None:
                    raise ValueError(f"{operator} does not accept a value.")
            else:
                if "value" not in item:
                    raise ValueError(f"{operator} filter requires a value.")
                value = item.get("value")
                if operator == "IN":
                    if (
                        not isinstance(value, list) or not value
                        or len(value) > 200
                        or not all(_retrieval_scalar(v) for v in value)
                    ):
                        raise ValueError("IN requires 1-200 scalar values.")
                elif not _retrieval_scalar(value):
                    raise ValueError("Filter values must be scalar; use IN for lists.")
                entry["value"] = value
            clean.append(entry)
        return clean

    def validate_time_window(table, window):
        if window is None:
            return None
        if not isinstance(window, dict) or set(window) - {
            "column", "anchor", "hours_before", "offset_hours"
        } or not {"column", "anchor", "hours_before"}.issubset(window):
            raise ValueError(
                "time_window must contain column, anchor, hours_before and optional offset_hours."
            )
        column = check_selected_column(table, window.get("column"), "Time-window")
        anchor_name = window.get("anchor")
        if anchor_name not in ("alert_timestamp", "transaction_timestamp"):
            raise ValueError(
                "time_window.anchor must be alert_timestamp or transaction_timestamp."
            )
        hours = window.get("hours_before")
        if (
            isinstance(hours, bool) or not isinstance(hours, (int, float))
            or not 0 < hours <= 8760
        ):
            raise ValueError("time_window.hours_before must be between 0 and 8760.")
        if not anchor.get(anchor_name):
            raise ValueError(
                f"Case time anchor is missing {anchor_name} required by time_window."
            )
        offset_hours = window.get("offset_hours", 0)
        if (
            isinstance(offset_hours, bool)
            or not isinstance(offset_hours, (int, float))
            or not 0 <= offset_hours <= 8760
            or hours + offset_hours > 8760
        ):
            raise ValueError("time_window.offset_hours must be between 0 and 8760, with total scope <= 8760 hours.")
        result = {
            "column": column,
            "anchor": anchor_name,
            "hours_before": hours,
        }
        if offset_hours:
            result["offset_hours"] = offset_hours
        return result

    for index, raw in enumerate(queries, start=1):
        if not isinstance(raw, dict):
            raise ValueError(f"Query {index} must be an object.")
        name = raw.get("name")
        if (
            not isinstance(name, str)
            or not re.fullmatch(r"[A-Za-z][A-Za-z0-9_]{0,49}", name)
        ):
            raise ValueError(
                f"Query {index} name must be a short identifier (letters, numbers, underscore)."
            )
        if name in seen_names:
            raise ValueError(f"Duplicate retrieval query name: {name}")
        seen_names.add(name)

        operation = raw.get("operation")
        table = raw.get("table")
        if operation not in ("query", "aggregate"):
            raise ValueError("operation must be 'query' or 'aggregate'.")
        if not isinstance(table, str) or table not in permitted_tables:
            raise ValueError(f"Table was not selected during Planning: {table}")
        validate_table(table)

        filters = validate_filters(table, raw.get("filters", []))
        time_window = validate_time_window(table, raw.get("time_window"))
        limit = raw.get("limit", DEFAULT_QUERY_LIMIT)
        if isinstance(limit, bool) or not isinstance(limit, int) or not 1 <= limit <= MAX_QUERY_LIMIT:
            raise ValueError(f"limit must be an integer between 1 and {MAX_QUERY_LIMIT}.")

        if operation == "query":
            allowed_keys = {
                "name", "operation", "table", "columns", "filters",
                "order_by", "descending", "limit", "time_window",
            }
            if set(raw) - allowed_keys:
                raise ValueError(f"Unsupported fields in query '{name}'.")
            columns = raw.get("columns")
            if not isinstance(columns, list) or not columns:
                raise ValueError(f"Query '{name}' must select at least one column.")
            if not all(isinstance(col, str) for col in columns):
                raise ValueError(f"Query '{name}' columns must be strings.")
            if len(columns) != len(set(columns)):
                raise ValueError(f"Query '{name}' repeats a selected column.")
            for column in columns:
                check_selected_column(table, column, "Selected")
            missing_pk = set(_primary_key_columns(table)) - set(columns)
            if missing_pk:
                raise ValueError(
                    f"Query '{name}' must include primary-key columns: {sorted(missing_pk)}."
                )
            order_by = raw.get("order_by")
            if order_by is not None:
                check_selected_column(table, order_by, "order_by")
            descending = raw.get("descending", False)
            if not isinstance(descending, bool):
                raise ValueError(f"Query '{name}' descending must be boolean.")
            clean = {
                "name": name, "operation": operation, "table": table,
                "columns": list(columns), "filters": filters,
                "order_by": order_by, "descending": descending, "limit": limit,
            }
        else:
            allowed_keys = {
                "name", "operation", "table", "group_by", "metrics",
                "filters", "limit", "time_window",
            }
            if set(raw) - allowed_keys:
                raise ValueError(f"Unsupported fields in aggregate '{name}'.")
            group_by = raw.get("group_by", [])
            if (
                not isinstance(group_by, list) or len(group_by) > 10
                or not all(isinstance(col, str) and col for col in group_by)
            ):
                raise ValueError(f"Aggregate '{name}' group_by must be an array of up to 10 column names.")
            if len(group_by) != len(set(group_by)):
                raise ValueError(f"Aggregate '{name}' repeats a group_by column.")
            for column in group_by:
                check_selected_column(table, column, "group_by")
            metrics = raw.get("metrics")
            if not isinstance(metrics, list) or not 1 <= len(metrics) <= 8:
                raise ValueError(f"Aggregate '{name}' must contain 1-8 metrics.")
            clean_metrics = []
            aliases = set()
            for metric in metrics:
                if not isinstance(metric, dict) or set(metric) != {
                    "function", "column", "alias"
                }:
                    raise ValueError(
                        f"Each metric in '{name}' must contain function, column and alias."
                    )
                function = metric.get("function")
                column = metric.get("column")
                alias = metric.get("alias")
                if not isinstance(function, str) or function.upper() not in ALLOWED_AGGREGATIONS:
                    raise ValueError(f"Unsupported aggregate function in '{name}'.")
                function = function.upper()
                if not isinstance(alias, str) or not re.fullmatch(
                    r"[A-Za-z_][A-Za-z0-9_]{0,49}", alias
                ):
                    raise ValueError(f"Invalid metric alias in '{name}'.")
                if alias in aliases or alias in group_by:
                    raise ValueError(f"Duplicate aggregate alias in '{name}': {alias}")
                aliases.add(alias)
                if function == "COUNT" and column == "*":
                    pass
                else:
                    check_selected_column(table, column, "Metric")
                clean_metrics.append({
                    "function": function, "column": column, "alias": alias,
                })
            clean = {
                "name": name, "operation": operation, "table": table,
                "group_by": list(group_by), "metrics": clean_metrics,
                "filters": filters, "limit": limit,
            }

        if time_window is not None:
            clean["time_window"] = time_window
        normalised_queries.append(clean)

    return {"queries": normalised_queries}


def execute_retrieval_request(
    request, output_dir, *, allowed_tables, allowed_columns,
    evidence_cutoff, case_time_anchor=None, query_cache=None,
):
    """Execute a validated JSON retrieval request without executing model code.

    SQL is constructed only by the trusted parameterised query functions above.
    All table/column permissions and the alert-time boundary are enforced here.
    """
    cutoff = require_cutoff(evidence_cutoff)
    cutoff_text = cutoff.isoformat(sep=" ")
    normalised = validate_retrieval_request(
        request,
        allowed_tables=allowed_tables,
        allowed_columns=allowed_columns,
        case_time_anchor=case_time_anchor,
    )

    evidence_results = {}
    boundary_reports = []
    executed = []
    execution_log = []
    cache_hits = 0
    cache_misses = 0
    connection = None

    def cache_key(query):
        target = {key: value for key, value in query.items() if key != "name"}
        if isinstance(target.get("columns"), list):
            target["columns"] = sorted(target["columns"])
        if isinstance(target.get("filters"), list):
            target["filters"] = sorted(
                target["filters"],
                key=lambda item: json.dumps(item, sort_keys=True, default=str),
            )
        if isinstance(target.get("group_by"), list):
            target["group_by"] = sorted(target["group_by"])
        if isinstance(target.get("metrics"), list):
            target["metrics"] = sorted(
                target["metrics"],
                key=lambda item: json.dumps(item, sort_keys=True, default=str),
            )
        return json.dumps(
            {
                "query": target,
                "cutoff": cutoff_text,
                "case_time_anchor": case_time_anchor or {},
            },
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
            default=str,
        )

    def verify_query_result(query, result):
        if not isinstance(result, dict) or result.get("table") != query["table"]:
            raise RetrievalIntegrityError(
                f"Trusted retrieval returned an unexpected table for query {query['name']}."
            )
        if query["operation"] == "query":
            rows = result.get("rows")
            if not isinstance(rows, list):
                raise RetrievalIntegrityError(
                    f"Query {query['name']} did not return a row list."
                )
            primary_keys = _primary_key_columns(query["table"])
            source_ids = []
            if not primary_keys:
                raise RetrievalIntegrityError(
                    f"Table {query['table']} has no registered primary key for source attribution."
                )
            for row_index, row in enumerate(rows, start=1):
                if not isinstance(row, dict) or any(pk not in row for pk in primary_keys):
                    raise RetrievalIntegrityError(
                        f"Query {query['name']} row {row_index} is missing a primary-key field."
                    )
                values = [row.get(pk) for pk in primary_keys]
                if any(value in (None, "") for value in values):
                    raise RetrievalIntegrityError(
                        f"Query {query['name']} row {row_index} has a null/empty primary key."
                    )
                if len(primary_keys) == 1:
                    source_ids.append(str(values[0]))
                else:
                    composite = json.dumps(
                        {key: row.get(key) for key in primary_keys},
                        ensure_ascii=False,
                        sort_keys=True,
                        separators=(",", ":"),
                        default=str,
                    )
                    digest = hashlib.sha256(composite.encode("utf-8")).hexdigest()[:20]
                    source_ids.append(f"{query['table']}:COMPOSITE_PK:{digest}")
            if len(source_ids) != len(set(source_ids)):
                raise RetrievalIntegrityError(
                    f"Query {query['name']} returned duplicate source record IDs."
                )
            return len(rows), source_ids, list(primary_keys)

        groups = result.get("results")
        if not isinstance(groups, list):
            raise RetrievalIntegrityError(
                f"Aggregate {query['name']} did not return a result list."
            )
        return len(groups), [], []

    try:
        for query in normalised["queries"]:
            filters = list(query.get("filters", []))
            window_info = None
            time_window = query.get("time_window")
            if time_window:
                anchor_value = (case_time_anchor or {}).get(time_window["anchor"])
                anchor_datetime = normalize_timestamp(anchor_value)
                if anchor_datetime is None:
                    raise ValueError(
                        f"Time-window anchor {time_window['anchor']} is missing or unparseable."
                    )
                # A transaction-relative look-back must end at the transaction,
                # not a few minutes later at the alert. Never allow the chosen
                # anchor to move the upper bound beyond the alert cutoff.
                window_end = min(anchor_datetime, cutoff) - timedelta(
                    hours=float(time_window.get("offset_hours", 0) or 0)
                )
                window_end_text = cutoff_sql_text(window_end)
                lower = shift_timestamp(
                    window_end_text, hours=-time_window["hours_before"]
                )
                offset_hours = float(time_window.get("offset_hours", 0) or 0)
                # The current alert-anchored window includes its upper cutoff.
                # Shifted historical windows are upper-exclusive so adjacent
                # current/baseline windows cannot count a boundary event twice.
                upper_inclusive = offset_hours == 0
                filters.extend([
                    {
                        "column": time_window["column"],
                        "operator": ">=",
                        "value": lower,
                        "_datetime_compare": True,
                    },
                    {
                        "column": time_window["column"],
                        "operator": "<=" if upper_inclusive else "<",
                        "value": window_end_text,
                        "_datetime_compare": True,
                    },
                ])
                window_info = {
                    "column": time_window["column"],
                    "anchor": time_window["anchor"],
                    "hours_before": time_window["hours_before"],
                    "offset_hours": offset_hours,
                    "from": lower,
                    "to": window_end_text,
                    "lower_inclusive": True,
                    "upper_inclusive": upper_inclusive,
                    "upper_operator": "<=" if upper_inclusive else "<",
                    "alert_cutoff": cutoff_text,
                }

            key = cache_key(query)
            cached = query_cache.get(key) if isinstance(query_cache, dict) else None
            cache_hit = cached is not None
            if cache_hit:
                cache_hits += 1
                result = copy.deepcopy(cached)
                result["query_name"] = query["name"]
                result["operation"] = query["operation"]
                result["cache_hit"] = True
            else:
                cache_misses += 1
                if connection is None:
                    try:
                        connection = connect_readonly()
                    except (sqlite3.Error, OSError) as error:
                        raise RetrievalInfrastructureError(
                            f"Could not open the operational database read-only: {error}"
                        ) from error
                try:
                    if query["operation"] == "query":
                        result = query_evidence(
                            table=query["table"],
                            columns=query["columns"],
                            filters=filters,
                            order_by=query.get("order_by"),
                            descending=query.get("descending", False),
                            limit=query["limit"],
                            evidence_cutoff=cutoff_text,
                            connection=connection,
                        )
                    else:
                        result = aggregate_evidence(
                            table=query["table"],
                            group_by=query["group_by"],
                            metrics=query["metrics"],
                            filters=filters,
                            limit=query["limit"],
                            evidence_cutoff=cutoff_text,
                            connection=connection,
                        )
                except sqlite3.OperationalError as error:
                    message = str(error).lower()
                    repairable_fragments = (
                        "no such column", "ambiguous column name",
                        "syntax error", "misuse of aggregate", "datatype mismatch",
                        "no such function",
                    )
                    if any(fragment in message for fragment in repairable_fragments):
                        raise RecoverableRetrievalExecutionError(
                            f"Read-only query {query['name']} on {query['table']} "
                            f"could not execute: {error}"
                        ) from error
                    raise RetrievalInfrastructureError(
                        f"SQLite could not execute retrieval query {query['name']}: {error}"
                    ) from error
                except sqlite3.DatabaseError as error:
                    raise RetrievalInfrastructureError(
                        f"SQLite database failure during retrieval query {query['name']}: {error}"
                    ) from error
                result["query_name"] = query["name"]
                result["operation"] = query["operation"]
                result["cache_hit"] = False

            if window_info:
                result["time_window_applied"] = window_info
            returned_count, source_ids, primary_key_fields = verify_query_result(query, result)
            result["source_record_ids"] = source_ids
            result["source_primary_key_fields"] = primary_key_fields
            result["source_record_count"] = len(source_ids)
            if cache_hit:
                result["execution_status"] = (
                    "reused_cached_empty" if returned_count == 0
                    else "reused_cached_rows"
                )
            else:
                result["execution_status"] = (
                    "executed_empty" if returned_count == 0
                    else "executed_with_rows"
                )
                if isinstance(query_cache, dict):
                    cache_copy = copy.deepcopy(result)
                    cache_copy.pop("cache_hit", None)
                    cache_copy.pop("execution_status", None)
                    query_cache[key] = cache_copy

            clean, report = enforce_evidence_boundary(result, cutoff)
            evidence_results[query["name"]] = clean
            boundary_reports.append(report)
            execution_log.append({
                "query_name": query["name"],
                "table": query["table"],
                "operation": query["operation"],
                "status": clean["execution_status"],
                "returned_rows_or_groups": returned_count,
                "source_record_count": len(source_ids),
                "source_record_ids": source_ids,
                "source_primary_key_fields": primary_key_fields,
                "cache_hit": cache_hit,
                "time_window_applied": window_info,
            })
            executed.append(
                f"{query['name']} ({query['operation']} {query['table']}; "
                f"{clean['execution_status']})"
            )
    finally:
        if connection is not None:
            connection.close()

    evidence_results, final_report = enforce_evidence_boundary(
        evidence_results, cutoff
    )

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "retrieval_request.json").write_text(
        json.dumps(normalised, indent=2, ensure_ascii=False, default=str),
        encoding="utf-8",
    )

    return {
        "evidence_results": evidence_results,
        "retrieval_request": normalised,
        "stdout": "Resolved read-only retrieval operations: " + "; ".join(executed),
        "chart_path": None,
        "generated_code": "",
        "retrieval_execution_log": execution_log,
        "query_cache_hits": cache_hits,
        "query_cache_misses": cache_misses,
        "evidence_boundary": {
            "cutoff": final_report["cutoff"],
            "rule": "records at or before the alert timestamp only",
            "sql_level_enforced": True,
            "query_level": {
                key: sum(report[key] for report in boundary_reports)
                for key in (
                    "rows_removed", "rows_removed_unparseable_time",
                    "values_masked",
                )
            },
            "final_check": {
                key: final_report[key]
                for key in (
                    "rows_removed", "rows_removed_unparseable_time",
                    "values_masked",
                )
            },
        },
    }


# ---------------------------------------------------------------------------
# Legacy restricted Python execution retained for backwards compatibility.
# The standard FAA Information-Gathering path uses structured JSON retrieval.
# This is a project-level restriction layer, not a hardened security sandbox.
# Do not execute untrusted code or use this prototype with production data.
# ---------------------------------------------------------------------------

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

_SAFE_BUILTINS = {
    "abs": abs, "all": all, "any": any, "bool": bool, "dict": dict,
    "enumerate": enumerate, "float": float, "int": int, "len": len,
    "list": list, "max": max, "min": min, "range": range, "round": round,
    "set": set, "sorted": sorted, "str": str, "sum": sum, "tuple": tuple,
    "zip": zip, "print": print, "isinstance": isinstance,
}

_SAFE_CALL_NAMES = set(_SAFE_BUILTINS) | {
    "query_evidence", "aggregate_evidence",
    # Explicitly preloaded date/time constructors used in fraud-window analysis.
    "date", "datetime", "timedelta",
    # Trusted, side-effect-free helpers for case-anchored time windows.
    "shift_timestamp", "minutes_between",
}

_SAFE_CALL_ATTRIBUTES = {
    # Mapping and sequence operations
    "get", "items", "keys", "values", "append", "extend", "update",
    "sort", "count", "index", "copy", "lower", "upper", "strip", "split",
    # Set membership collection (e.g. seen_devices.add(row["Device_ID"])).
    # The validator additionally requires exactly one positional argument.
    "add",
    "replace", "startswith", "endswith", "join", "tolist",
    # Pandas constructors and in-memory analysis
    "DataFrame", "Series", "to_datetime", "to_numeric", "concat",
    "crosstab", "isna", "notna", "groupby",
    "agg", "aggregate", "describe", "mean", "median", "min", "max",
    "sum", "count", "value_counts", "sort_values", "to_dict", "head",
    "tail", "reset_index", "rename", "dropna", "fillna", "astype",
    "unique", "nunique", "quantile", "corr", "pivot_table", "round",
    "between", "apply", "transform", "map",
    # Statistics and math
    "stdev", "variance", "median_low", "median_high", "mode", "sqrt",
    "log", "log10", "ceil", "floor", "fabs",
    # Date/time operations on the preloaded date/datetime/timedelta objects.
    "strptime", "strftime", "isoformat", "date", "time", "total_seconds",
    "now", "today", "fromisoformat", "fromtimestamp", "combine",
    "timestamp", "weekday", "isoweekday", "toordinal",
    # Matplotlib (the executor saves the one permitted figure)
    "figure", "subplots", "bar", "barh", "hist", "plot", "scatter",
    "pie", "boxplot", "xlabel", "ylabel", "title", "legend", "grid",
    "tight_layout", "xticks", "yticks", "axhline", "axvline", "show",
    "close", "get_fignums", "set_title", "set_xlabel", "set_ylabel",
    "set_xticks", "set_xticklabels", "tick_params",
    # JSON serialization
    "dumps", "loads",
}

# Collection methods that are only accepted in their single-item form.
_SINGLE_ARGUMENT_ATTRIBUTES = {"add"}

_DENIED_NAMES = {
    "__import__", "eval", "exec", "compile", "open", "input", "globals",
    "locals", "vars", "getattr", "setattr", "delattr", "breakpoint",
    "help", "dir", "memoryview", "type", "object",
}

_ALLOWED_AST_NODES = (
    ast.Module, ast.Expr, ast.Assign, ast.AugAssign, ast.Name, ast.Load,
    ast.Store, ast.Constant, ast.Dict, ast.List, ast.Tuple, ast.Set,
    ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp,
    ast.comprehension, ast.Call, ast.keyword, ast.Attribute, ast.Subscript,
    ast.Lambda, ast.arguments, ast.arg,
    ast.Slice, ast.BinOp, ast.UnaryOp, ast.BoolOp, ast.Compare, ast.If,
    ast.For, ast.IfExp, ast.JoinedStr, ast.FormattedValue, ast.Pass,
    ast.Break, ast.Continue, ast.Add, ast.Sub, ast.Mult, ast.Div, ast.FloorDiv,
    ast.Mod, ast.Pow, ast.USub, ast.UAdd, ast.Not, ast.And, ast.Or, ast.Eq,
    ast.NotEq, ast.Lt, ast.LtE, ast.Gt, ast.GtE, ast.In, ast.NotIn, ast.Is,
    ast.IsNot,
)


def validate_generated_code(code):
    """Reject imports, unsafe builtins, dunder access, and unsupported syntax."""
    if not isinstance(code, str) or not code.strip():
        raise ValueError("The FAA generated no Python code.")
    if len(code) > 25_000:
        raise ValueError("Generated code exceeds the 25,000-character limit.")
    try:
        tree = ast.parse(code, mode="exec")
    except SyntaxError as error:
        raise ValueError(f"Generated Python has a syntax error: {error}") from error
    nodes = list(ast.walk(tree))
    if len(nodes) > 3_000:
        raise ValueError("Generated code is too complex (over 3,000 syntax nodes).")
    for node in nodes:
        if not isinstance(node, _ALLOWED_AST_NODES):
            raise ValueError(
                f"Generated code contains unsupported syntax: {type(node).__name__}"
            )
        if isinstance(node, ast.Name):
            if node.id.startswith("__") or node.id in _DENIED_NAMES:
                raise ValueError(f"Use of restricted name: {node.id}")
        if isinstance(node, ast.Attribute) and node.attr.startswith("_"):
            raise ValueError("Private/dunder attribute access is prohibited.")
        if isinstance(node, ast.arg):
            if node.arg.startswith("__") or node.arg in _DENIED_NAMES:
                raise ValueError(f"Restricted lambda parameter: {node.arg}")
        if isinstance(node, ast.Lambda):
            args = node.args
            if (
                args.vararg is not None
                or args.kwarg is not None
                or args.kwonlyargs
                or args.posonlyargs
                or args.defaults
                or any(value is not None for value in args.kw_defaults)
            ):
                raise ValueError(
                    "Only simple positional parameters are supported in lambda expressions."
                )
        if isinstance(node, ast.Call):
            function = node.func
            if isinstance(function, ast.Name):
                if function.id not in _SAFE_CALL_NAMES:
                    raise ValueError(f"Call to unapproved function: {function.id}")
            elif isinstance(function, ast.Attribute):
                if function.attr not in _SAFE_CALL_ATTRIBUTES:
                    raise ValueError(
                        f"Call to unapproved method/function: {function.attr}"
                    )
                if function.attr in _SINGLE_ARGUMENT_ATTRIBUTES and (
                    len(node.args) != 1
                    or node.keywords
                    or any(isinstance(arg, ast.Starred) for arg in node.args)
                ):
                    raise ValueError(
                        f".{function.attr}() must be called with exactly one "
                        "positional argument."
                    )
            elif isinstance(function, ast.Lambda):
                raise ValueError(
                    "Direct lambda invocation is not supported; use a lambda only "
                    "as a callback to an approved function or method."
                )
            else:
                raise ValueError("Unsupported function call in generated code.")
    return tree


class _ExecutionTimeout(TimeoutError):
    pass


def _run_with_timeout(code_object, namespace, timeout_seconds):
    """Run generated code with a wall-clock timeout where SIGALRM is available."""
    if (
        hasattr(signal, "SIGALRM")
        and threading.current_thread() is threading.main_thread()
    ):
        previous_handler = signal.getsignal(signal.SIGALRM)

        def timeout_handler(signum, frame):
            raise _ExecutionTimeout(
                f"Generated code exceeded {timeout_seconds} seconds."
            )

        signal.signal(signal.SIGALRM, timeout_handler)
        signal.setitimer(signal.ITIMER_REAL, timeout_seconds)
        try:
            exec(code_object, namespace, namespace)
        finally:
            signal.setitimer(signal.ITIMER_REAL, 0)
            signal.signal(signal.SIGALRM, previous_handler)
    else:
        # Colab/Linux uses SIGALRM. This fallback supports local smoke tests.
        exec(code_object, namespace, namespace)


def execute_generated_code(
    code,
    output_dir,
    timeout_seconds=30,
    allowed_tables=None,
    allowed_columns=None,
    evidence_cutoff=None,
):
    """Execute FAA-generated Python with approved evidence functions.

    When ``evidence_cutoff`` (the alert timestamp) is supplied, every query and
    aggregate is restricted in SQL to records at or before it, each returned
    result is post-filtered/masked, and the final ``evidence_results`` is
    checked again. Generated code cannot change or bypass the cutoff.

    The generated code must assign a dictionary to `evidence_results`.
    At most one matplotlib figure is accepted per investigation step.
    When Planning supplies an allowed-column map, selected, filtered, grouped,
    aggregated, and ordered columns are all restricted to that map.
    """
    tree = validate_generated_code(code)
    cutoff = require_cutoff(evidence_cutoff) if evidence_cutoff is not None else None
    code_object = compile(tree, filename="<faa-generated-code>", mode="exec")
    plt.close("all")
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    allowed_tables = set(
        _current_schema_allowlist().keys() if allowed_tables is None else allowed_tables
    )
    selected_columns = None
    if allowed_columns is not None:
        if not isinstance(allowed_columns, dict):
            raise ValueError("allowed_columns must be a table-to-columns mapping.")
        selected_columns = {
            table: set(columns)
            for table, columns in allowed_columns.items()
        }
        unknown_column_tables = set(selected_columns) - allowed_tables
        if unknown_column_tables:
            raise ValueError(
                "Column permissions include tables not selected during Planning: "
                f"{sorted(unknown_column_tables)}"
            )

    def _require_selected_table(table):
        if table not in allowed_tables:
            raise ValueError(f"Table was not selected during Planning: {table}")

    def _require_selected_column(table, column):
        _require_selected_table(table)
        if selected_columns is not None:
            permitted = selected_columns.get(table, set())
            if column not in permitted:
                raise ValueError(
                    f"Column was not selected during Planning: {table}.{column}"
                )

    def _require_selected_filter_columns(table, filters):
        for item in filters or []:
            _require_selected_column(table, item.get("column"))

    def restricted_query_evidence(
        table, columns, filters=None, order_by=None, descending=False, limit=DEFAULT_QUERY_LIMIT
    ):
        _require_selected_table(table)
        for column in columns or []:
            _require_selected_column(table, column)
        _require_selected_filter_columns(table, filters)
        if order_by:
            _require_selected_column(table, order_by)
        kwargs = {"evidence_cutoff": cutoff} if cutoff is not None else {}
        result = query_evidence(
            table=table,
            columns=columns,
            filters=filters,
            order_by=order_by,
            descending=descending,
            limit=limit,
            **kwargs,
        )
        return _bounded_result(result)

    def restricted_aggregate_evidence(
        table, group_by, metrics, filters=None, limit=DEFAULT_QUERY_LIMIT
    ):
        _require_selected_table(table)
        for column in group_by or []:
            _require_selected_column(table, column)
        for metric in metrics or []:
            column = metric.get("column")
            if column and column != "*":
                _require_selected_column(table, column)
        _require_selected_filter_columns(table, filters)
        kwargs = {"evidence_cutoff": cutoff} if cutoff is not None else {}
        result = aggregate_evidence(
            table=table,
            group_by=group_by,
            metrics=metrics,
            filters=filters,
            limit=limit,
            **kwargs,
        )
        return _bounded_result(result)

    boundary_reports = []

    def _bounded_result(result):
        # Defence in depth: post-filter rows and mask post-alert timestamps
        # even though SQL already applied the boundary.
        if cutoff is None:
            return result
        clean, report = enforce_evidence_boundary(result, cutoff)
        boundary_reports.append(report)
        return clean

    namespace = {
        "__builtins__": _SAFE_BUILTINS,
        "query_evidence": restricted_query_evidence,
        "aggregate_evidence": restricted_aggregate_evidence,
        "pd": pd,
        "plt": plt,
        "statistics": statistics,
        "math": math,
        "date": _SafeDate,
        "datetime": _SafeDateTime,
        "timedelta": timedelta,
        "shift_timestamp": shift_timestamp,
        "minutes_between": minutes_between,
        "json": json,
    }
    captured_output = io.StringIO()
    try:
        with redirect_stdout(captured_output):
            _run_with_timeout(code_object, namespace, timeout_seconds)
        evidence_results = namespace.get("evidence_results")
        if not isinstance(evidence_results, dict):
            raise ValueError(
                "Generated code must assign a dictionary to `evidence_results`."
            )
        boundary = None
        if cutoff is not None:
            evidence_results, final_report = enforce_evidence_boundary(
                evidence_results, cutoff
            )
            boundary = {
                "cutoff": final_report["cutoff"],
                "rule": "records at or before the alert timestamp only",
                "query_level": {
                    key: sum(r[key] for r in boundary_reports)
                    for key in ("rows_removed", "rows_removed_unparseable_time",
                                "values_masked")
                },
                "final_check": {
                    key: final_report[key]
                    for key in ("rows_removed", "rows_removed_unparseable_time",
                                "values_masked")
                },
            }
        figure_numbers = plt.get_fignums()
        if len(figure_numbers) > 1:
            raise ValueError(
                "FAA guideline violation: no more than one visualization "
                "is allowed per investigation step."
            )
        chart_path = None
        if figure_numbers:
            chart_path = output_dir / "investigation_chart.png"
            plt.figure(figure_numbers[0]).savefig(
                chart_path, dpi=160, bbox_inches="tight"
            )
        return {
            "evidence_results": evidence_results,
            "stdout": captured_output.getvalue(),
            "chart_path": str(chart_path) if chart_path else None,
            "generated_code": code,
            "evidence_boundary": boundary,
        }
    finally:
        plt.close("all")
