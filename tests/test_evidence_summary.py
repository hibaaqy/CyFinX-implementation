"""Long-evidence summaries are computed over ALL rows (pure Python, no model)."""

import json

from app.agents.fraud_analyst_assistant import FraudAnalystAssistant
from app.utils.evidence_summary import profile_rows, representative_rows, summarize_for_prompt


def _rows(n=60):
    rows = []
    for i in range(n):
        rows.append({
            "Transaction_ID": f"TX{i:04d}",
            "Customer_ID": "C1",
            "Timestamp": f"2026-05-01 {8 + i // 60:02d}:{i % 60:02d}:00",
            "Transaction_Type": "cash_in" if i % 3 == 0 else "cash_out",
            "Amount": 100 + i,
            "Agent_ID": "AG1" if i < 50 else "AG2",
        })
    return rows


def test_profile_aggregates_cover_every_row():
    rows = _rows()
    profile = profile_rows(rows, "Transactions")
    amount = profile["columns"]["Amount"]
    assert profile["rows_total"] == 60
    assert amount["sum"] == sum(100 + i for i in range(60))
    assert amount["min"] == 100 and amount["max"] == 159
    ts = profile["columns"]["Timestamp"]
    assert ts["earliest"] == "2026-05-01 08:00:00"
    assert ts["latest"] == "2026-05-01 08:59:00"
    assert ts["interval_minutes"] == {"min": 1.0, "median": 1.0, "max": 1.0}
    assert profile["columns"]["Transaction_ID"]["distinct"] == 60
    by_type = profile["by_Transaction_Type"]
    assert by_type["cash_in"]["count"] == 20 and by_type["cash_out"]["count"] == 40
    assert by_type["cash_in"]["sum_Amount"] + by_type["cash_out"]["sum_Amount"] == amount["sum"]
    assert profile["by_Agent_ID"]["AG2"]["count"] == 10


def test_representative_rows_include_subject_extremes_and_ends():
    rows = _rows()
    picked = representative_rows(rows, "Transactions", subjects={"TX0030"}, limit=10)
    ids = [r["Transaction_ID"] for r in picked]
    assert len(picked) == 10
    assert "TX0030" in ids                      # alert's own record
    assert "TX0000" in ids and "TX0059" in ids  # earliest/latest and min/max amount
    assert ids == sorted(ids)                   # original order kept


def test_summarize_for_prompt_replaces_long_rows_but_keeps_short_ones():
    evidence = {
        "long": {"table": "Transactions", "returned_records": 60, "limit": 60,
                 "rows": _rows()},
        "short": {"table": "Transactions", "rows": _rows(5)},
        "intervals": [1.0] * 45,
    }
    copy, info = summarize_for_prompt(evidence, subjects={"TX0030"})
    assert "rows" not in copy["long"]
    assert copy["long"]["rows_total"] == 60
    assert copy["long"]["summary_of_all_rows"]["columns"]["Amount"]["sum"] == sum(
        100 + i for i in range(60))
    assert copy["long"]["query_limit_reached"] is True
    assert len(copy["short"]["rows"]) == 5
    assert copy["intervals"]["count"] == 45 and copy["intervals"]["sum"] == 45.0
    assert info["summarized"][0]["rows_total"] == 60
    assert len(evidence["long"]["rows"]) == 60  # original evidence untouched
    assert len(json.dumps(copy)) < len(json.dumps(evidence))


def test_untyped_long_row_lists_are_summarised_too():
    copy, info = summarize_for_prompt({"rows_copy": _rows(30)})
    assert copy["rows_copy"]["rows_total"] == 30
    assert info["summarized"][0]["table"] is None


def test_query_limit_produces_deterministic_limitation():
    notes = FraudAnalystAssistant._query_limit_notes(
        {"q": {"table": "Transactions", "limit": 50, "rows": [{}] * 50},
         "ok": {"table": "Transactions", "limit": 50, "rows": [{}] * 3}})
    assert len(notes) == 1 and "maximum of 50 rows" in notes[0]
