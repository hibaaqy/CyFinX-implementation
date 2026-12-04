"""Alert-time evidence boundary tests.

SQL-level tests run the REAL read-only executor against a temporary SYNTHETIC
SQLite file created from the SQLAlchemy schema (not the operational database).
Timestamps are inserted as raw text so inconsistent formats can be tested.
"""

import sqlite3

import pytest

from app.database import models
from app.tools import code_execution_tool as tool
from app.utils.evidence_boundary import (
    BOUNDARY_COLUMNS,
    EvidenceBoundaryError,
    enforce_evidence_boundary,
    normalize_timestamp,
    require_cutoff,
)

ALERT_TS = "2026-05-01 10:22:00"

TX_ROWS = [
    # (Transaction_ID, raw Timestamp text, expected to be kept?)
    ("TX_BEFORE", "2026-05-01 10:21:59", True),
    ("TX_AT", "2026-05-01 10:22:00", True),
    ("TX_AT_T_MICRO", "2026-05-01T10:22:00.000000", True),
    ("TX_AFTER_FRACTION", "2026-05-01 10:22:00.500000", False),
    ("TX_AFTER", "2026-05-01 10:22:01", False),
    ("TX_BEFORE_T", "2026-05-01T09:00:00", True),
    ("TX_BEFORE_OFFSET", "2026-05-01 15:10:00+05:00", True),   # 10:10 UTC
    ("TX_AFTER_Z", "2026-05-01T10:30:00Z", False),
    ("TX_DATE_ONLY", "2026-04-30", True),
    ("TX_UNPARSEABLE", "01/05/2026 09:00", False),             # fail closed
]


@pytest.fixture()
def fixture_db(tmp_path, monkeypatch):
    path = tmp_path / "boundary.db"
    from sqlalchemy import create_engine

    engine = create_engine(f"sqlite:///{path}")
    models.Base.metadata.create_all(engine)
    engine.dispose()
    with sqlite3.connect(path) as conn:
        for tid, ts, _ in TX_ROWS:
            conn.execute(
                'INSERT INTO "Transactions" (Transaction_ID, Customer_ID, Session_ID, '
                "Timestamp, Transaction_Type, Amount, Currency, Channel, "
                "Transaction_status, Sender_balance_before, Sender_balance_after) "
                "VALUES (?, 'C1', 'S1', ?, 'cash_out', 10, 'PKR', 'agent', "
                "'success', 100, 90)",
                (tid, ts),
            )
        conn.execute(
            'INSERT INTO "Devices" VALUES (?, ?, ?, ?, ?, ?, ?)',
            ("D1", "phone", "android", "M", "2025-01-01 00:00:00",
             "2026-06-01 00:00:00", "active"),
        )
    monkeypatch.setattr(tool, "OPERATIONAL_DB_PATH", path)
    return path


EXPECTED_KEPT = sorted(tid for tid, _, keep in TX_ROWS if keep)


def test_sql_boundary_keeps_before_and_at_and_excludes_after(fixture_db):
    result = tool.query_evidence(
        table="Transactions", columns=["Transaction_ID", "Timestamp"],
        limit=100, evidence_cutoff=ALERT_TS,
    )
    assert sorted(r["Transaction_ID"] for r in result["rows"]) == EXPECTED_KEPT


def test_without_cutoff_all_rows_are_visible_to_trusted_callers(fixture_db):
    result = tool.query_evidence(
        table="Transactions", columns=["Transaction_ID"], limit=100,
    )
    assert len(result["rows"]) == len(TX_ROWS)


def test_aggregates_are_restricted_by_the_boundary(fixture_db):
    result = tool.aggregate_evidence(
        table="Transactions", group_by=[],
        metrics=[{"function": "COUNT", "column": "*", "alias": "n"}],
        evidence_cutoff=ALERT_TS,
    )
    assert result["results"][0]["n"] == len(EXPECTED_KEPT)


GENERATED = '''
evidence_results = {}
txs = query_evidence(table="Transactions", columns=["Transaction_ID", "Timestamp"],
                     limit=100)
count = aggregate_evidence(table="Transactions", group_by=[],
                           metrics=[{"function": "COUNT", "column": "*", "alias": "n"}])
dev = query_evidence(table="Devices",
                     columns=["Device_ID", "Device_first_seen", "Device_last_seen"])
evidence_results["transactions"] = txs
evidence_results["count"] = count
evidence_results["device"] = dev
evidence_results["claimed_window_end"] = "2026-05-02 00:00:00"
'''


def test_generated_code_cannot_bypass_the_boundary(fixture_db, tmp_path):
    result = tool.execute_generated_code(
        GENERATED, tmp_path / "art", evidence_cutoff=ALERT_TS,
    )
    evidence = result["evidence_results"]
    ids = sorted(r["Transaction_ID"] for r in evidence["transactions"]["rows"])
    assert ids == EXPECTED_KEPT
    assert evidence["count"]["results"][0]["n"] == len(EXPECTED_KEPT)
    # A kept record's mutable post-alert timestamp is masked.
    device = evidence["device"]["rows"][0]
    assert device["Device_first_seen"] == "2025-01-01 00:00:00"
    assert device["Device_last_seen"] is None
    # Derived post-alert timestamps are masked too.
    assert evidence["claimed_window_end"] is None
    assert result["evidence_boundary"]["cutoff"] == ALERT_TS
    assert result["evidence_boundary"]["query_level"]["values_masked"] >= 1


def test_generated_code_cannot_pass_its_own_cutoff(fixture_db, tmp_path):
    code = '''
evidence_results = {}
evidence_results["t"] = query_evidence(table="Transactions",
    columns=["Transaction_ID"], evidence_cutoff="2030-01-01 00:00:00")
'''
    with pytest.raises(TypeError):
        tool.execute_generated_code(code, tmp_path / "art", evidence_cutoff=ALERT_TS)


def test_post_filter_handles_before_at_after_in_python():
    cutoff = require_cutoff(ALERT_TS)
    evidence = {"tx": {"table": "Transactions", "returned_records": len(TX_ROWS),
                       "rows": [{"Transaction_ID": t, "Timestamp": ts}
                                for t, ts, _ in TX_ROWS]}}
    clean, report = enforce_evidence_boundary(evidence, cutoff)
    kept = sorted(r["Transaction_ID"] for r in clean["tx"]["rows"])
    assert kept == EXPECTED_KEPT
    assert clean["tx"]["returned_records"] == len(EXPECTED_KEPT)
    assert report["rows_removed_unparseable_time"] == 1
    assert report["rows_removed"] == 3


def test_untyped_post_alert_rows_are_removed():
    cutoff = require_cutoff(ALERT_TS)
    evidence = {
        "rows": [{"Transaction_ID": "A", "Timestamp": "2026-05-01 10:00:00", "Amount": 1},
                 {"Transaction_ID": "B", "Timestamp": "2026-05-03 10:00:00", "Amount": 2}],
        "single": {"Auth_event_ID": "E1", "Event_timestamp": "2026-05-02 00:00:00"},
    }
    clean, _ = enforce_evidence_boundary(evidence, cutoff)
    assert [r["Transaction_ID"] for r in clean["rows"]] == ["A"]
    assert clean["single"] is None


@pytest.mark.parametrize("raw, expected", [
    ("2026-05-01 10:22:00", "2026-05-01 10:22:00"),
    ("2026-05-01T10:22:00", "2026-05-01 10:22:00"),
    ("2026-05-01 10:22:00.250", "2026-05-01 10:22:00.250000"),
    ("2026-05-01T15:22:00+05:00", "2026-05-01 10:22:00"),
    ("2026-05-01T15:22:00+0500", "2026-05-01 10:22:00"),
    ("2026-05-01T10:22:00Z", "2026-05-01 10:22:00"),
    ("2026-05-01", "2026-05-01 00:00:00"),
    ("  2026-05-01 10:22  ", "2026-05-01 10:22:00"),
])
def test_normalize_timestamp_accepts_iso_variants(raw, expected):
    assert normalize_timestamp(raw).isoformat(sep=" ") == expected


@pytest.mark.parametrize("raw", [
    "01/05/2026 10:22", "2026/05/01 10:22:00", "May 1 2026", "", "   ",
    "2026-13-01 00:00:00", None, 1714558920, True,
])
def test_normalize_timestamp_rejects_inconsistent_formats(raw):
    assert normalize_timestamp(raw) is None


@pytest.mark.parametrize("bad", [None, "", "01/05/2026 10:22", "not a date"])
def test_missing_or_unparseable_alert_timestamp_fails_closed(bad):
    with pytest.raises(EvidenceBoundaryError):
        require_cutoff(bad)


def test_every_operational_table_has_a_boundary_column():
    schema = {t.name: {c.name for c in t.columns} for t in models.Base.metadata.sorted_tables}
    assert set(BOUNDARY_COLUMNS) == set(schema)
    for table, column in BOUNDARY_COLUMNS.items():
        assert column in schema[table]
