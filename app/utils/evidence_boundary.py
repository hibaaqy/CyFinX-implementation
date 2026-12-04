"""Programmatic alert-time evidence boundary.

Investigation evidence must describe what was knowable when the alert was
raised. Every operational table has a *boundary column*: the time at which the
record came into existence (not a mutable "last updated/last seen" field).

Records whose boundary time is AFTER the alert timestamp are excluded; records
AT or BEFORE it are kept. Records whose boundary time cannot be parsed are
excluded (fail closed). Mutable timestamps inside kept records that fall after
the alert (e.g. ``Device_last_seen``) are masked to ``None`` so post-alert
information cannot leak through an otherwise valid record.

The same comparison semantics are used in SQL (``julianday``) and in Python
(:func:`normalize_timestamp`): ISO dates with a space or ``T`` separator,
optional fractional seconds and optional ``Z``/``+HH:MM`` offsets. Offset
values are converted to UTC; naive values are treated as already in the
database's reference time (as SQLite does).
"""

from datetime import date, datetime, timezone
import re

# Creation/event time of each table's records.
BOUNDARY_COLUMNS = {
    "Transactions": "Timestamp",
    "Authentication_Logs": "Event_timestamp",
    "Biometric_Logs": "Event_Timestamp",
    "Network_Sessions": "Session_start",
    "Customer_Device": "First_seen",
    "Devices": "Device_first_seen",
    "Beneficiaries": "Beneficiary_added_time",
    "Complaints": "Complaint_timestamp",
    "Fraud_Alerts": "Alert_timestamp",
    "Cases": "Case_created_timestamp",
    "KYC_records": "KYC_Reg_Date",
    "Agent_Retailers": "Agent_reg_date",
    "customers": "Reg_Date",
}

_ISO_LIKE = re.compile(
    r"^\d{4}-\d{2}-\d{2}(?:[ T]\d{2}:\d{2}(?::\d{2}(?:\.\d{1,6})?)?)?"
    r"(?:Z|[+-]\d{2}:?\d{2})?$"
)


class EvidenceBoundaryError(ValueError):
    """Raised when the alert boundary cannot be established (fail closed)."""


def normalize_timestamp(value):
    """Return a naive datetime (UTC for offset values) or ``None`` if unparseable."""
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, datetime):
        parsed = value
    elif isinstance(value, date):
        parsed = datetime(value.year, value.month, value.day)
    elif isinstance(value, str):
        text = value.strip()
        if not text or not _ISO_LIKE.match(text):
            return None
        text = text.replace("Z", "+00:00")
        # Pad fractional seconds to 6 digits (older Python fromisoformat).
        text = re.sub(r"\.(\d{1,6})", lambda m: "." + m.group(1).ljust(6, "0"), text)
        # Python < 3.11 compatibility for "+0500" style offsets.
        text = re.sub(r"([+-]\d{2})(\d{2})$", r"\1:\2", text)
        try:
            parsed = datetime.fromisoformat(text)
        except ValueError:
            return None
    else:
        return None
    if parsed.tzinfo is not None:
        parsed = parsed.astimezone(timezone.utc).replace(tzinfo=None)
    return parsed


def looks_like_timestamp(value):
    return isinstance(value, str) and bool(_ISO_LIKE.match(value.strip()))


def require_cutoff(alert_timestamp):
    """Parse the alert timestamp or refuse to investigate."""
    cutoff = normalize_timestamp(alert_timestamp)
    if cutoff is None:
        raise EvidenceBoundaryError(
            "The alert timestamp is missing or unparseable "
            f"({alert_timestamp!r}); the post-alert evidence boundary cannot be "
            "enforced, so the investigation is refused."
        )
    return cutoff


def sql_boundary_condition(table, cutoff_text):
    """Return ``(sql, params)`` restricting ``table`` to records <= cutoff.

    ``julianday`` parses the accepted ISO variants (space/T separator,
    fractional seconds, Z/offset) and returns NULL for unparseable values, so
    such records are excluded.
    """
    column = BOUNDARY_COLUMNS.get(table)
    if not column:
        return None, []
    identifier = '"' + column.replace('"', '""') + '"'
    return (
        f"julianday({identifier}) IS NOT NULL AND "
        f"julianday({identifier}) <= julianday(?)",
        [cutoff_text],
    )


def cutoff_sql_text(cutoff):
    """Canonical text for SQL comparison (naive UTC/reference time)."""
    return cutoff.isoformat(sep=" ", timespec="microseconds")


def enforce_evidence_boundary(evidence, cutoff):
    """Drop post-alert records and mask post-alert timestamps, recursively.

    ``cutoff`` is a datetime from :func:`require_cutoff`. Returns
    ``(clean_evidence, report)``; the input is not modified.
    """
    report = {
        "cutoff": cutoff.isoformat(sep=" "),
        "rows_removed": 0,
        "rows_removed_unparseable_time": 0,
        "values_masked": 0,
    }

    def row_verdict(row, table=None):
        """'keep', 'after' or 'unparseable' for a record-shaped dict."""
        from app.utils.evidence_references import infer_row_tables

        tables = [table] if table else infer_row_tables(row)
        for name in tables:
            column = BOUNDARY_COLUMNS.get(name)
            if not column or column not in row:
                continue
            moment = normalize_timestamp(row.get(column))
            if moment is None:
                return "unparseable"
            if moment > cutoff:
                return "after"
        return "keep"

    def count(verdict):
        if verdict == "after":
            report["rows_removed"] += 1
        elif verdict == "unparseable":
            report["rows_removed_unparseable_time"] += 1

    def mask(value):
        if looks_like_timestamp(value):
            moment = normalize_timestamp(value)
            if moment is not None and moment > cutoff:
                report["values_masked"] += 1
                return None
        return value

    def visit(item):
        if isinstance(item, dict):
            item_table = item.get("table") if isinstance(item.get("table"), str) else None
            result = {}
            for key, child in item.items():
                if key in ("rows", "results") and item_table and isinstance(child, list):
                    kept = []
                    for row in child:
                        if isinstance(row, dict) and key == "rows":
                            verdict = row_verdict(row, item_table)
                            if verdict != "keep":
                                count(verdict)
                                continue
                        kept.append(visit(row))
                    result[key] = kept
                elif isinstance(child, dict) and "table" not in child:
                    verdict = row_verdict(child)
                    if verdict != "keep":
                        count(verdict)
                        result[key] = None
                    else:
                        result[key] = visit(child)
                else:
                    result[key] = visit(child)
            if item_table and isinstance(result.get("rows"), list) and "returned_records" in result:
                result["returned_records"] = len(result["rows"])
            return result
        if isinstance(item, (list, tuple)):
            kept = []
            for child in item:
                if isinstance(child, dict) and "table" not in child:
                    verdict = row_verdict(child)
                    if verdict != "keep":
                        count(verdict)
                        continue
                kept.append(visit(child))
            return kept
        return mask(item)

    return visit(evidence), report
