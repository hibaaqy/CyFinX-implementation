"""Deterministic, Python-computed facts for CyFinX investigation prompts/reports."""

from collections import OrderedDict
import json
from statistics import median
from datetime import datetime

from app.utils.evidence_boundary import BOUNDARY_COLUMNS, normalize_timestamp
from app.utils.evidence_references import TABLE_PRIMARY_KEYS
from app.utils.evidence_summary import profile_rows


INTERVAL_GROUP_COLUMNS = {
    "Authentication_Logs": ("Customer_ID", "Device_ID"),
    "Biometric_Logs": ("Customer_ID", "Transaction_ID"),
    "Network_Sessions": ("Customer_ID", "Device_ID"),
    "Transactions": ("Customer_ID",),
    "Customer_Device": ("Customer_ID", "Device_ID"),
    "Beneficiaries": ("Customer_ID",),
    "Fraud_Alerts": ("Customer_ID",),
    "Complaints": ("Customer_ID",),
}


def iter_query_payloads(value):
    if isinstance(value, dict):
        if isinstance(value.get("table"), str) and (
            isinstance(value.get("rows"), list)
            or isinstance(value.get("results"), list)
        ):
            yield value
        for child in value.values():
            yield from iter_query_payloads(child)
    elif isinstance(value, (list, tuple)):
        for child in value:
            yield from iter_query_payloads(child)


def compute_deterministic_facts(investigation_steps):
    """Aggregate retrieved rows by source table, de-duplicated by primary key.

    This function never reads the database. It computes facts only from rows
    already returned by the trusted read-only retrieval executor.
    """
    rows_by_table = OrderedDict()
    query_status = []
    for step in investigation_steps or []:
        for payload in iter_query_payloads(step.get("evidence", {})):
            table = payload.get("table")
            if not table or not isinstance(payload.get("rows"), list):
                continue
            query_status.append({
                "step_number": step.get("step_number"),
                "query_name": payload.get("query_name"),
                "table": table,
                "execution_status": payload.get("execution_status"),
                "returned_rows": len(payload.get("rows") or []),
                "time_window_applied": payload.get("time_window_applied"),
            })
            rows_by_table.setdefault(table, OrderedDict())
            primary_key = TABLE_PRIMARY_KEYS.get(table)
            for row in payload.get("rows") or []:
                if not isinstance(row, dict):
                    continue
                if primary_key and row.get(primary_key) not in (None, ""):
                    key = str(row[primary_key])
                else:
                    key = json.dumps(row, sort_keys=True, default=str)
                rows_by_table[table].setdefault(key, dict(row))

    tables = {}
    for table, keyed_rows in rows_by_table.items():
        rows = list(keyed_rows.values())
        profile = profile_rows(rows, table) if rows else {
            "rows_total": 0, "columns": {}, "time_column": BOUNDARY_COLUMNS.get(table)
        }
        time_column = BOUNDARY_COLUMNS.get(table)
        candidate_group_columns = INTERVAL_GROUP_COLUMNS.get(
            table, ("Customer_ID", "Device_ID", "Agent_ID")
        )
        group_columns = tuple(
            column for column in candidate_group_columns
            if any(row.get(column) not in (None, "") for row in rows)
        )
        group_column = "+".join(group_columns) if group_columns else None
        grouped_times = OrderedDict()
        if time_column:
            for row in rows:
                parsed = normalize_timestamp(row.get(time_column))
                if parsed is None:
                    continue
                group_value = (
                    "|".join(
                        str(row.get(column))
                        if row.get(column) not in (None, "")
                        else "__missing__"
                        for column in group_columns
                    )
                    if group_columns else "__all_rows__"
                )
                grouped_times.setdefault(group_value, []).append(
                    (parsed, str(row.get(time_column)))
                )
        intervals = []
        for group_value, timed in grouped_times.items():
            timed.sort(key=lambda item: item[0])
            for (start, start_text), (end, end_text) in zip(timed, timed[1:]):
                minutes = round((end - start).total_seconds() / 60, 4)
                intervals.append({
                    "group_value": group_value,
                    "from": start_text,
                    "to": end_text,
                    "minutes": minutes,
                })
        interval_values = sorted(item["minutes"] for item in intervals)
        interval_summary = None
        if interval_values:
            interval_summary = {
                "count": len(interval_values),
                "min": interval_values[0],
                "median": round(median(interval_values), 4),
                "max": interval_values[-1],
            }
        if time_column and time_column in profile.get("columns", {}):
            profile["columns"][time_column]["interval_minutes"] = interval_summary

        amount_values = [
            row.get("Amount") for row in rows
            if isinstance(row.get("Amount"), (int, float))
            and not isinstance(row.get("Amount"), bool)
        ]
        amount_facts = None
        if amount_values:
            amount_facts = {
                "count": len(amount_values),
                "min": min(amount_values),
                "max": max(amount_values),
                "sum": round(sum(float(value) for value in amount_values), 2),
                "mean": round(sum(float(value) for value in amount_values) / len(amount_values), 2),
                "observed_values": sorted(set(amount_values))[:100],
            }

        tables[table] = {
            "row_count": len(rows),
            "primary_key": TABLE_PRIMARY_KEYS.get(table),
            "time_column": time_column,
            "interval_grouping_column": group_column,
            "earliest_time": min(
                (item[1] for group in grouped_times.values() for item in group),
                key=lambda value: normalize_timestamp(value),
                default=None,
            ),
            "latest_time": max(
                (item[1] for group in grouped_times.values() for item in group),
                key=lambda value: normalize_timestamp(value),
                default=None,
            ),
            "intervals": intervals[:50],
            "interval_count": len(intervals),
            "interval_minutes_summary": interval_summary,
            "amount_facts": amount_facts,
            "profile": profile,
        }

    # Velocity is transaction frequency, not transaction Amount. Compute it
    # separately for each explicitly executed Transactions time window so a
    # current window cannot silently be compared with a wider historical span.
    transaction_velocity = []
    for step in investigation_steps or []:
        for payload in iter_query_payloads(step.get("evidence", {})):
            if payload.get("table") != "Transactions" or not isinstance(payload.get("rows"), list):
                continue
            window = payload.get("time_window_applied") or {}
            start = normalize_timestamp(window.get("from"))
            end = normalize_timestamp(window.get("to"))
            if start is None or end is None or end <= start:
                continue
            rows = payload.get("rows") or []
            transaction_ids = list(dict.fromkeys(
                str(row.get("Transaction_ID"))
                for row in rows
                if isinstance(row, dict) and row.get("Transaction_ID") not in (None, "")
            ))
            hours = round((end - start).total_seconds() / 3600.0, 6)
            transaction_velocity.append({
                "step_number": step.get("step_number"),
                "query_name": payload.get("query_name"),
                "window_from": window.get("from"),
                "window_to": window.get("to"),
                "anchor": window.get("anchor"),
                "hours_before": window.get("hours_before"),
                "offset_hours": window.get("offset_hours", 0),
                "transaction_count": len(transaction_ids),
                "window_hours": hours,
                "transactions_per_hour": round(len(transaction_ids) / hours, 6),
                "source_record_ids": list(payload.get("source_record_ids") or []),
                "amount_total_separate_metric": round(sum(
                    float(row.get("Amount")) for row in rows
                    if isinstance(row, dict)
                    and isinstance(row.get("Amount"), (int, float))
                    and not isinstance(row.get("Amount"), bool)
                ), 2),
                "method": "unique Transaction_ID count / exact window duration in hours",
            })

    # Compare only same-duration, non-overlapping windows. The offset of zero
    # is the current window; positive offsets are historical windows.
    velocity_by_duration = {}
    for item in transaction_velocity:
        velocity_by_duration.setdefault(round(item["window_hours"], 6), []).append(item)
    velocity_comparisons = []
    for duration, windows in velocity_by_duration.items():
        current = [item for item in windows if float(item.get("offset_hours", 0) or 0) == 0]
        baselines = [item for item in windows if float(item.get("offset_hours", 0) or 0) > 0]
        for current_window in current:
            for baseline_window in baselines:
                velocity_comparisons.append({
                    "duration_hours": duration,
                    "current_query": current_window.get("query_name"),
                    "baseline_query": baseline_window.get("query_name"),
                    "current_transaction_count": current_window["transaction_count"],
                    "baseline_transaction_count": baseline_window["transaction_count"],
                    "count_ratio": (
                        round(current_window["transaction_count"] / baseline_window["transaction_count"], 6)
                        if baseline_window["transaction_count"] else None
                    ),
                    "current_transactions_per_hour": current_window["transactions_per_hour"],
                    "baseline_transactions_per_hour": baseline_window["transactions_per_hour"],
                    "amount_totals_are_not_used_as_velocity": True,
                })

    return {
        "source": "Python calculations over trusted retrieved rows only",
        "tables": tables,
        "query_status": query_status,
        "transaction_velocity": transaction_velocity,
        "transaction_velocity_comparisons": velocity_comparisons,
        "warning": (
            "Counts and statistics describe only the retrieved rows and their "
            "recorded query scopes. They do not imply complete history unless "
            "the corresponding query was explicitly unbounded before the alert cutoff. "
            "Transaction velocity is computed from unique Transaction_ID counts "
            "per exact time window; Amount totals are reported separately."
        ),
    }


def compact_deterministic_facts(
    facts, *, max_query_status=40, max_intervals_per_table=20,
    max_observed_amounts=30,
):
    """Bound the Python fact ledger before placing it in an LLM prompt."""
    facts = facts or {}
    compact_tables = {}
    for table_name, table in (facts.get("tables") or {}).items():
        amount = table.get("amount_facts")
        compact_amount = None
        if isinstance(amount, dict):
            compact_amount = {
                key: amount.get(key)
                for key in ("count", "min", "max", "sum", "mean")
            }
            compact_amount["observed_values_sample"] = (
                amount.get("observed_values", []) or []
            )[:max_observed_amounts]
        compact_tables[table_name] = {
            "row_count": table.get("row_count"),
            "primary_key": table.get("primary_key"),
            "time_column": table.get("time_column"),
            "interval_grouping_column": table.get("interval_grouping_column"),
            "earliest_time": table.get("earliest_time"),
            "latest_time": table.get("latest_time"),
            "interval_count": table.get("interval_count"),
            "interval_minutes_summary": table.get("interval_minutes_summary"),
            "intervals": (table.get("intervals", []) or [])[:max_intervals_per_table],
            "amount_facts": compact_amount,
        }
    query_status = facts.get("query_status", []) or []
    return {
        "source": facts.get("source"),
        "tables": compact_tables,
        "query_status": query_status[-max_query_status:],
        "query_status_total_count": len(query_status),
        "query_status_truncated": len(query_status) > max_query_status,
        "transaction_velocity": (facts.get("transaction_velocity") or [])[-max_query_status:],
        "transaction_velocity_comparisons": (facts.get("transaction_velocity_comparisons") or [])[-max_query_status:],
        "warning": facts.get("warning"),
    }
