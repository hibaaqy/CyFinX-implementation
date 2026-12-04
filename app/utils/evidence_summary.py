"""Deterministic summaries of long evidence for model prompts.

Long row sets are NOT simply truncated. Aggregates are computed in Python
over EVERY retrieved row first (counts, numeric totals, time span, intervals,
category counts, distinct identifiers), then the prompt receives those
summaries plus a small, deterministic set of representative rows: rows that
contain the alert's own records, the earliest and latest rows, the rows with
the minimum/maximum amount, and evenly spaced rows. The full evidence is never
modified; only the copy sent to the model is summarised.
"""

from collections import Counter
from datetime import datetime
from statistics import median

from app.utils.evidence_boundary import BOUNDARY_COLUMNS, looks_like_timestamp, normalize_timestamp

DEFAULT_MAX_ROWS = 20
DEFAULT_REPRESENTATIVE_ROWS = 10
DEFAULT_MAX_SCALARS = 30
MAX_STRING = 300
_TOP_CATEGORIES = 8


def _is_number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _time_column(rows, table=None):
    if table and BOUNDARY_COLUMNS.get(table):
        column = BOUNDARY_COLUMNS[table]
        if any(column in row for row in rows):
            return column
    for column in BOUNDARY_COLUMNS.values():
        if any(column in row for row in rows):
            return column
    return None


def _amount_column(rows, numeric_columns):
    for preferred in ("Amount",):
        if preferred in numeric_columns:
            return preferred
    return numeric_columns[0] if numeric_columns else None


def profile_rows(rows, table=None):
    """Aggregate statistics computed over ALL rows."""
    columns = []
    for row in rows:
        for key in row:
            if key not in columns:
                columns.append(key)
    time_column = _time_column(rows, table)
    profile = {"rows_total": len(rows), "columns": {}}
    numeric_columns = []
    for column in columns:
        values = [row.get(column) for row in rows if row.get(column) is not None]
        stats = {"non_null": len(values)}
        if values and all(_is_number(v) for v in values):
            numeric_columns.append(column)
            total = sum(float(v) for v in values)
            stats.update({
                "min": min(values), "max": max(values),
                "sum": round(total, 2), "mean": round(total / len(values), 2),
            })
        elif values and all(looks_like_timestamp(v) for v in values):
            parsed = sorted(
                (moment, raw) for raw in values
                if (moment := normalize_timestamp(raw)) is not None
            )
            if parsed:
                stats.update({"earliest": parsed[0][1], "latest": parsed[-1][1]})
                if column == time_column and len(parsed) > 1:
                    gaps = [
                        round((parsed[i][0] - parsed[i - 1][0]).total_seconds() / 60, 2)
                        for i in range(1, len(parsed))
                    ]
                    stats["interval_minutes"] = {
                        "min": min(gaps), "median": round(median(gaps), 2),
                        "max": max(gaps),
                    }
        elif str(column).endswith("_ID"):
            counts = Counter(str(v) for v in values)
            stats["distinct"] = len(counts)
            # Low-cardinality relationship IDs (same agent/device/session
            # repeating) matter for velocity; unique keys are not listed.
            if len(counts) <= _TOP_CATEGORIES and len(counts) < len(values):
                stats["top_values"] = dict(counts.most_common(_TOP_CATEGORIES))
        else:
            counts = Counter(str(v) for v in values)
            stats["distinct"] = len(counts)
            if len(counts) <= 25:
                stats["top_values"] = dict(counts.most_common(_TOP_CATEGORIES))
        profile["columns"][column] = stats

    amount = _amount_column(rows, numeric_columns)
    if amount:
        for column, stats in profile["columns"].items():
            values = stats.get("top_values")
            if not values or column == amount or len(values) > _TOP_CATEGORIES:
                continue
            breakdown = {}
            for row in rows:
                key = row.get(column)
                number = row.get(amount)
                if key is None:
                    continue
                entry = breakdown.setdefault(str(key), {"count": 0, f"sum_{amount}": 0.0})
                entry["count"] += 1
                if _is_number(number):
                    entry[f"sum_{amount}"] = round(entry[f"sum_{amount}"] + float(number), 2)
            profile[f"by_{column}"] = breakdown
    profile["time_column"] = time_column
    return profile


def representative_rows(rows, table=None, subjects=(), limit=DEFAULT_REPRESENTATIVE_ROWS):
    """Deterministic, explainable sample of rows (original order kept)."""
    if len(rows) <= limit:
        return list(rows)
    subjects = {str(s) for s in subjects}
    chosen = []

    def take(index):
        if index not in chosen and len(chosen) < limit:
            chosen.append(index)

    for index, row in enumerate(rows):
        if any(str(v) in subjects for v in row.values() if v is not None):
            take(index)
    time_column = _time_column(rows, table)
    if time_column:
        def time_key(i):
            moment = normalize_timestamp(rows[i].get(time_column))
            return (moment is None, moment or datetime.min)

        order = sorted(range(len(rows)), key=time_key)
    else:
        order = list(range(len(rows)))
    for index in order[:2] + order[-2:]:
        take(index)
    numeric = [
        c for c in rows[0]
        if all(_is_number(r.get(c)) for r in rows if r.get(c) is not None)
        and any(r.get(c) is not None for r in rows)
    ] if rows else []
    amount = _amount_column(rows, numeric)
    if amount:
        valued = [i for i, r in enumerate(rows) if _is_number(r.get(amount))]
        if valued:
            take(min(valued, key=lambda i: rows[i][amount]))
            take(max(valued, key=lambda i: rows[i][amount]))
    if len(chosen) < limit:
        step = max(1, len(rows) // (limit - len(chosen) + 1))
        for index in range(0, len(rows), step):
            take(index)
        for index in range(len(rows)):
            take(index)
    return [rows[i] for i in sorted(chosen)]


def summarize_for_prompt(evidence, subjects=(), max_rows=DEFAULT_MAX_ROWS,
                         representative=DEFAULT_REPRESENTATIVE_ROWS,
                         max_scalars=DEFAULT_MAX_SCALARS, max_string=MAX_STRING):
    """Return ``(prompt_copy, info)`` with long row sets summarised."""
    info = {"summarized": [], "scalar_lists_summarized": 0}

    def summarize_rows(rows, table, path):
        reps = representative_rows(rows, table, subjects, representative)
        info["summarized"].append({
            "path": path, "table": table, "rows_total": len(rows),
            "rows_shown": len(reps),
        })
        return {
            "summary_of_all_rows": profile_rows(rows, table),
            "representative_rows": [visit(r, path) for r in reps],
            "rows_total": len(rows),
            "rows_shown": len(reps),
        }

    def visit(item, path="evidence"):
        if isinstance(item, dict):
            table = item.get("table") if isinstance(item.get("table"), str) else None
            rows = item.get("rows")
            if table and isinstance(rows, list) and len(rows) > max_rows and all(
                isinstance(r, dict) for r in rows
            ):
                out = {k: visit(v, f"{path}.{k}") for k, v in item.items()
                       if k not in ("rows", "returned_records")}
                out.update(summarize_rows(rows, table, path))
                limit = item.get("limit")
                if isinstance(limit, int) and len(rows) >= limit:
                    out["query_limit_reached"] = True
                return out
            return {k: visit(v, f"{path}.{k}") for k, v in item.items()}
        if isinstance(item, (list, tuple)):
            items = list(item)
            if len(items) > max_rows and all(isinstance(r, dict) for r in items):
                return summarize_rows(items, None, path)
            if len(items) > max_scalars:
                info["scalar_lists_summarized"] += 1
                if all(_is_number(v) for v in items):
                    total = sum(float(v) for v in items)
                    return {
                        "count": len(items), "min": min(items), "max": max(items),
                        "sum": round(total, 2), "mean": round(total / len(items), 2),
                        "first_values": items[:10],
                    }
                return [visit(v, path) for v in items[:max_scalars]] + [
                    {"_omitted_items": len(items) - max_scalars}
                ]
            return [visit(v, path) for v in items]
        if isinstance(item, str) and len(item) > max_string:
            return item[:max_string] + "…"
        return item

    return visit(evidence), info
