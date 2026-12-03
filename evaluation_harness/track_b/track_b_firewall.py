"""Observation-time firewall for Track B (dynamic retrieval).

The FAA evidence tool (app/tools/code_execution_tool.py) reads the whole
operational database, including events dated AFTER a case was created. Track A
snapshots never contain such events, so Track B must not either. This module
patches the tool so every query sees the database "as of" the case's
Case_created_timestamp, without editing the project's source files.

How: each tool call opens its own read-only connection through
``code_execution_tool.connect_readonly``. We replace that function with one that
adds TEMP VIEWS named exactly like the real tables. SQLite resolves an
unqualified table name to the TEMP view first, and the tool never writes
schema-qualified names, so the model's code can only ever reach the views.

Rules (inferred from the Track A snapshots, which contain zero post-cutoff
records and null the "last seen" columns):
  * a row is visible only if its event timestamp is <= the cutoff;
  * Devices.Device_last_seen and Customer_Device.Last_seen are always NULL
    (cumulative fields that cannot be time-sliced);
  * Network_Sessions.Session_end and KYC_records.KYC_last_updated_date are NULL
    when they fall after the cutoff.
Fail-closed: a table without a rule makes installation fail, and a row whose
event timestamp cannot be parsed is hidden.
"""
import inspect
import json
import re
import sqlite3
from pathlib import Path

# table -> (event column that decides row visibility,
#           columns NULLed when later than the cutoff,
#           columns that are always NULL)
TIME_RULES = {
    "Transactions":        ("Timestamp", [], []),
    "Authentication_Logs": ("Event_timestamp", [], []),
    "Biometric_Logs":      ("Event_Timestamp", [], []),
    "Network_Sessions":    ("Session_start", ["Session_end"], []),
    "Beneficiaries":       ("Beneficiary_added_time", [], []),
    "Fraud_Alerts":        ("Alert_timestamp", [], []),
    "Complaints":          ("Complaint_timestamp", [], []),
    "Cases":               ("Case_created_timestamp", [], []),
    "Customer_Device":     ("First_seen", [], ["Last_seen"]),
    "Devices":             ("Device_first_seen", [], ["Device_last_seen"]),
    "KYC_records":         ("KYC_Reg_Date", ["KYC_last_updated_date"], []),
    "customers":           ("Reg_Date", [], []),
    "Agent_Retailers":     ("Agent_reg_date", [], []),
}

_CUTOFF_RE = re.compile(r"^\d{4}-\d{2}-\d{2}[ T]\d{2}:\d{2}:\d{2}(\.\d+)?$")


def _q(name):
    return '"' + str(name).replace('"', '""') + '"'


def _check_cutoff(cutoff):
    text = str(cutoff).strip()
    if not _CUTOFF_RE.match(text):
        raise ValueError(f"Unusable case cutoff timestamp: {cutoff!r}")
    return text.replace("T", " ")


def _open_raw(db_path):
    uri = Path(db_path).resolve().as_uri() + "?mode=ro"
    con = sqlite3.connect(uri, uri=True)
    con.row_factory = sqlite3.Row
    return con


def build_view_sql(raw_connection, cutoff):
    """CREATE TEMP VIEW statements for every table, as of ``cutoff``."""
    cutoff = _check_cutoff(cutoff)
    cutoff_expr = f"datetime('{cutoff}')"
    statements = {}
    for table, (event, null_after, always_null) in TIME_RULES.items():
        columns = [
            row["name"] for row in
            raw_connection.execute(f"PRAGMA main.table_info({_q(table)})")
        ]
        if not columns:
            raise RuntimeError(f"Table {table} not found in the database.")
        for needed in [event, *null_after, *always_null]:
            if needed not in columns:
                raise RuntimeError(f"{table} has no column {needed}.")
        expressions = []
        for column in columns:
            if column in always_null:
                expressions.append(f"NULL AS {_q(column)}")
            elif column in null_after:
                expressions.append(
                    f"CASE WHEN datetime({_q(column)}) > {cutoff_expr} THEN NULL "
                    f"ELSE {_q(column)} END AS {_q(column)}"
                )
            else:
                expressions.append(_q(column))
        statements[table] = (
            f"CREATE TEMP VIEW {_q(table)} AS SELECT {', '.join(expressions)} "
            f"FROM main.{_q(table)} "
            f"WHERE datetime({_q(event)}) <= {cutoff_expr}"
        )
    return statements


def open_firewalled(db_path, cutoff):
    """Read-only connection that can only see the database as of ``cutoff``."""
    connection = _open_raw(db_path)
    try:
        for statement in build_view_sql(connection, cutoff).values():
            connection.execute(statement)
        connection.execute("PRAGMA query_only = ON")
    except Exception:
        connection.close()
        raise
    return connection


def _json_safe(value):
    return json.loads(json.dumps(value, default=str))


class TimeFirewall:
    """Context manager that patches the FAA evidence tool for one case."""

    def __init__(self, tool_module, db_path, cutoff, customer_id=None,
                 stage_getter=None):
        self.tool = tool_module
        self.db_path = db_path
        self.cutoff = _check_cutoff(cutoff)
        self.customer_id = customer_id
        self.stage_getter = stage_getter
        self.query_log = []
        self._saved = {}

    # -- fail-closed check -------------------------------------------------
    def _verify_rules_cover_tool(self):
        uncovered = sorted(set(self.tool.ALLOWED_TABLES) - set(TIME_RULES))
        if uncovered:
            raise RuntimeError(
                "Time firewall has no rule for table(s): "
                + ", ".join(uncovered) + ". Refusing to run."
            )

    def connect(self):
        return open_firewalled(self.db_path, self.cutoff)

    def __enter__(self):
        self._verify_rules_cover_tool()
        # Prove the rules work against this database before any model call.
        self.connect().close()

        tool = self.tool
        self._saved = {
            name: getattr(tool, name)
            for name in ("connect_readonly", "describe_table",
                         "query_evidence", "aggregate_evidence")
        }
        original_connect = self._saved["connect_readonly"]
        original_describe = self._saved["describe_table"]

        def firewalled_describe(table):
            # PRAGMA foreign_key_list is empty for views, so describe the real
            # table; the schema shown to the model stays identical to the
            # original FAA (column names/types/foreign keys, no row data).
            tool.connect_readonly = original_connect
            try:
                return original_describe(table)
            finally:
                tool.connect_readonly = self.connect

        tool.connect_readonly = self.connect
        tool.describe_table = firewalled_describe
        tool.query_evidence = self._logged("query_evidence")
        tool.aggregate_evidence = self._logged("aggregate_evidence")
        return self

    def __exit__(self, exc_type, exc, tb):
        for name, original in self._saved.items():
            setattr(self.tool, name, original)
        self._saved = {}
        return False

    # -- query logging -----------------------------------------------------
    def _logged(self, name):
        original = self._saved[name]
        signature = inspect.signature(original)

        def wrapper(*args, **kwargs):
            try:
                bound = signature.bind(*args, **kwargs)
                bound.apply_defaults()
                request = _json_safe(dict(bound.arguments))
            except TypeError:
                request = {"unbindable_call": True}
            entry = {
                "seq": len(self.query_log) + 1,
                "function": name,
                "stage": self.stage_getter() if self.stage_getter else None,
                "request": request,
            }
            try:
                result = original(*args, **kwargs)
            except Exception as error:
                entry.update(ok=False, rows=0,
                             error=f"{type(error).__name__}: {error}")
                self.query_log.append(entry)
                raise
            rows = result.get("rows", result.get("results", [])) or []
            other = 0
            if self.customer_id:
                other = sum(
                    1 for row in rows
                    if row.get("Customer_ID") not in (None, self.customer_id)
                )
            entry.update(
                ok=True, rows=len(rows), other_customer_rows=other,
                row_fingerprints=[
                    json.dumps(row, sort_keys=True, default=str) for row in rows
                ][:500],
            )
            self.query_log.append(entry)
            return result

        return wrapper
