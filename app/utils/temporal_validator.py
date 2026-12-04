"""Deterministic temporal and transaction-attribution validation."""

from __future__ import annotations

from datetime import timedelta

from app.utils.evidence_boundary import BOUNDARY_COLUMNS, normalize_timestamp, require_cutoff


class TemporalValidationError(ValueError):
    """Raised when retrieval evidence violates the declared time scope."""


def _window_bounds(window, case_time_anchor, cutoff):
    anchor_name = window.get("anchor")
    anchor = normalize_timestamp((case_time_anchor or {}).get(anchor_name))
    if anchor is None:
        raise TemporalValidationError(f"Missing/unparseable temporal anchor: {anchor_name}")
    offset_hours = float(window.get("offset_hours", 0) or 0)
    duration_hours = float(window.get("hours_before"))
    if offset_hours < 0 or duration_hours <= 0:
        raise TemporalValidationError("Temporal offsets must be >= 0 and durations must be > 0.")
    end = min(anchor, cutoff) - timedelta(hours=offset_hours)
    start = end - timedelta(hours=duration_hours)
    return start, end


def validate_temporal_scope(
    *, retrieval_request, evidence_results, execution_log, selected_lead,
    alert_timestamp, case_time_anchor, case_customer_id=None,
    case_transaction_id=None, allow_cross_account=False,
    canonical_action_id=None,
):
    """Validate windows, event-time boundaries and velocity comparability.

    The database executor already enforces the alert cutoff in SQL and Python.
    This second layer verifies that the returned evidence reports the same
    declared windows and that velocity is based on transaction counts, not
    transaction Amount totals.
    """
    cutoff = require_cutoff(alert_timestamp)
    request = retrieval_request or {}
    queries = request.get("queries") or []
    evidence = evidence_results or {}
    log_by_name = {
        item.get("query_name"): item for item in (execution_log or [])
        if isinstance(item, dict)
    }
    checked_windows = []
    issues = []
    lead = str(selected_lead or "").lower()
    is_velocity = (
        canonical_action_id == "transaction_velocity"
        or any(token in lead for token in ("velocity", "frequency", "transaction pace", "burst"))
    )
    # Baseline-window rules apply to a transaction-frequency comparison
    # (current period versus an equal prior period). Generic comparison words
    # such as "versus" in, e.g., "beneficiary added time versus transfer time"
    # do not request a second Transactions window; only an explicit baseline /
    # prior-period request, or a comparison inside a velocity lead, does.
    mentions_comparison = any(
        token in lead
        for token in ("baseline", "comparison", "comparable", "compare", "versus", " vs ", "prior period")
    )
    explicit_baseline = any(token in lead for token in ("baseline", "prior period"))
    asks_baseline = mentions_comparison and (is_velocity or explicit_baseline)
    transaction_windows = []

    for query in queries:
        if not isinstance(query, dict):
            continue
        table = query.get("table")
        window = query.get("time_window")
        query_name = query.get("name")
        if window:
            try:
                expected_time_column = BOUNDARY_COLUMNS.get(table)
                if expected_time_column and window.get("column") != expected_time_column:
                    issues.append(
                        f"{query_name}: time window must use the table's verified event-time column {expected_time_column}."
                    )
                start, end = _window_bounds(window, case_time_anchor, cutoff)
                if end > cutoff:
                    issues.append(f"{query_name}: window ends after the alert cutoff.")
                if start > end:
                    issues.append(f"{query_name}: window start is after its end.")
                payload = evidence.get(query_name, {}) if isinstance(evidence, dict) else {}
                applied = payload.get("time_window_applied") if isinstance(payload, dict) else None
                expected_upper_inclusive = float(window.get("offset_hours", 0) or 0) == 0
                if not isinstance(applied, dict):
                    issues.append(f"{query_name}: requested time window is missing from execution evidence.")
                else:
                    actual_start = normalize_timestamp(applied.get("from"))
                    actual_end = normalize_timestamp(applied.get("to"))
                    if actual_start is None or actual_end is None:
                        issues.append(f"{query_name}: executed time-window bounds are unparseable.")
                    elif actual_start != start or actual_end != end:
                        issues.append(f"{query_name}: executed bounds do not match the validated request.")
                    if actual_end and actual_end > cutoff:
                        issues.append(f"{query_name}: executed window exceeds the alert cutoff.")
                    if applied.get("lower_inclusive") is not True:
                        issues.append(f"{query_name}: lower time-window bound must be inclusive.")
                    if applied.get("upper_inclusive") is not expected_upper_inclusive:
                        issues.append(f"{query_name}: upper-bound inclusivity does not match the current/baseline window policy.")
                checked_windows.append({
                    "query_name": query_name,
                    "table": table,
                    "column": window.get("column"),
                    "anchor": window.get("anchor"),
                    "hours_before": float(window.get("hours_before")),
                    "offset_hours": float(window.get("offset_hours", 0) or 0),
                    "from": start.isoformat(sep=" "),
                    "to": end.isoformat(sep=" "),
                    "lower_inclusive": True,
                    "upper_inclusive": expected_upper_inclusive,
                })
                if table == "Transactions":
                    transaction_windows.append(checked_windows[-1])
            except Exception as error:
                issues.append(f"{query_name}: {type(error).__name__}: {error}")

        # If a query returns rows, verify visible event timestamps are not after
        # the cutoff. The SQL boundary remains authoritative when a time column
        # was intentionally not selected.
        payload = evidence.get(query_name, {}) if isinstance(evidence, dict) else {}
        rows = payload.get("rows", []) if isinstance(payload, dict) else []
        time_column = BOUNDARY_COLUMNS.get(table)
        if time_column:
            for row_index, row in enumerate(rows or []):
                if not isinstance(row, dict) or time_column not in row:
                    continue
                moment = normalize_timestamp(row.get(time_column))
                if moment is None:
                    issues.append(f"{query_name}: row {row_index} has an unparseable {time_column}.")
                elif moment > cutoff:
                    issues.append(f"{query_name}: row {row_index} is later than the alert cutoff.")

        if table == "Transactions":
            for row_index, row in enumerate(rows or []):
                if not isinstance(row, dict):
                    continue
                row_customer = row.get("Customer_ID")
                row_transaction = row.get("Transaction_ID")
                # A row without Customer_ID (column not selected) cannot be
                # attributed either way; only a present, different value is a
                # mismatch. Unverifiable is not "different".
                if (
                    case_transaction_id not in (None, "")
                    and str(row_transaction) == str(case_transaction_id)
                    and case_customer_id not in (None, "")
                    and row_customer not in (None, "")
                    and str(row_customer) != str(case_customer_id)
                ):
                    issues.append(
                        f"{query_name}: alerted Transaction_ID is attributed to a different Customer_ID."
                    )
                if (
                    not allow_cross_account
                    and case_customer_id not in (None, "")
                    and row_customer not in (None, "")
                    and str(row_customer) != str(case_customer_id)
                ):
                    issues.append(
                        f"{query_name}: transaction row {row_index} belongs to a different customer outside a cross-account investigation."
                    )

        if table == "Transactions" and is_velocity and window:
            if window.get("column") != "Timestamp":
                issues.append(f"{query_name}: transaction velocity must use Transactions.Timestamp.")

        log_entry = log_by_name.get(query_name)
        if log_entry and log_entry.get("status") not in {
            "executed_empty", "executed_with_rows", "reused_cached_empty", "reused_cached_rows"
        }:
            issues.append(f"{query_name}: retrieval status is not a completed execution.")

    if is_velocity:
        tx_queries = [query for query in queries if isinstance(query, dict) and query.get("table") == "Transactions"]
        if not tx_queries:
            issues.append("Velocity analysis requires a Transactions retrieval.")
        if not transaction_windows:
            issues.append("Velocity analysis requires an explicit alert/transaction-anchored time window.")
        tx_row_queries = [
            query for query in tx_queries
            if query.get("operation") == "query"
            and "Transaction_ID" in (query.get("columns") or [])
        ]
        if not tx_row_queries:
            issues.append("Velocity analysis requires primary-key-bearing Transactions rows so Python can count unique Transaction_ID values.")
        for query in tx_queries:
            payload = evidence.get(query.get("name"), {}) if isinstance(evidence, dict) else {}
            rows = payload.get("rows", []) if isinstance(payload, dict) else []
            source_ids = payload.get("source_record_ids") if isinstance(payload, dict) else None
            expected_statuses = (
                {"executed_with_rows", "reused_cached_rows"}
                if rows else {"executed_empty", "reused_cached_empty"}
            )
            if (
                not isinstance(source_ids, list)
                or len(source_ids) != len(rows)
                or payload.get("execution_status") not in expected_statuses
            ):
                issues.append(
                    f"{query.get('name')}: transaction velocity result is not a trusted completed query with verified source IDs (or a verified empty result)."
                )
            if query.get("operation") == "aggregate":
                metrics = query.get("metrics") or []
                has_count = any(
                    str(metric.get("function", "")).upper() == "COUNT"
                    for metric in metrics if isinstance(metric, dict)
                )
                if not has_count:
                    issues.append(
                        f"{query.get('name')}: velocity aggregate must include COUNT; Amount totals alone are not transaction frequency."
                    )
            if query.get("operation") == "query" and "Transaction_ID" not in (query.get("columns") or []):
                issues.append(f"{query.get('name')}: velocity row retrieval must include Transaction_ID.")

    if asks_baseline and transaction_windows:
        durations = {round(item["hours_before"], 6) for item in transaction_windows}
        anchors = {item["anchor"] for item in transaction_windows}
        if len(anchors) > 1:
            issues.append("Baseline and current Transactions windows must use the same anchor.")
        if len(transaction_windows) < 2:
            issues.append("A baseline comparison requires at least two Transactions windows.")
        if len(durations) > 1:
            issues.append("Baseline and current Transactions windows must have identical durations.")
        ordered = sorted(transaction_windows, key=lambda item: item["offset_hours"])
        for previous, current in zip(ordered, ordered[1:]):
            previous_start = normalize_timestamp(previous["from"])
            previous_end = normalize_timestamp(previous["to"])
            current_start = normalize_timestamp(current["from"])
            current_end = normalize_timestamp(current["to"])
            if previous_start and previous_end and current_start and current_end:
                if current_start < previous_end and previous_start < current_end:
                    issues.append("Baseline and current Transactions windows overlap.")
                    break

    return {
        "valid": not issues,
        "alert_cutoff": cutoff.isoformat(sep=" "),
        "checked_windows": checked_windows,
        "velocity_validation": {
            "required": is_velocity,
            "transaction_windows": len(transaction_windows),
            "count_based": is_velocity and not any("must include COUNT" in issue for issue in issues),
            "baseline_requested": asks_baseline,
        },
        "issues": issues,
    }
