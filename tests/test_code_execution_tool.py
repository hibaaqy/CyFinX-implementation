import pytest

from app.tools import code_execution_tool as tool


def test_executes_approved_read_only_tool_calls(tmp_path, monkeypatch):
    monkeypatch.setattr(
        tool,
        "query_evidence",
        lambda table, **kwargs: {"rows": [{"Transaction_ID": "T1"}]},
    )
    code = '''
evidence_results = {}
result = query_evidence(
    table="Transactions",
    columns=["Transaction_ID"],
    filters=[],
    limit=10
)
evidence_results["transactions"] = result.get("rows", [])
print(len(evidence_results["transactions"]))
'''
    result = tool.execute_generated_code(code, tmp_path)
    assert result["evidence_results"]["transactions"] == [
        {"Transaction_ID": "T1"}
    ]
    assert result["stdout"].strip() == "1"
    assert result["chart_path"] is None


def test_rejects_imports():
    with pytest.raises(ValueError, match="unsupported syntax"):
        tool.validate_generated_code("import os\nevidence_results = {}")


def test_rejects_dunder_access():
    with pytest.raises(ValueError):
        tool.validate_generated_code("evidence_results = {}\nx = (1).__class__")


def test_saves_one_chart(tmp_path):
    code = '''
evidence_results = {"summary": "chart test"}
plt.figure()
plt.plot([1, 2, 3], [2, 4, 3])
plt.title("Test chart")
'''
    result = tool.execute_generated_code(code, tmp_path)
    assert result["chart_path"] is not None
    assert (tmp_path / "investigation_chart.png").is_file()


def test_rejects_more_than_one_chart(tmp_path):
    code = '''
evidence_results = {}
plt.figure()
plt.figure()
'''
    with pytest.raises(ValueError, match="no more than one visualization"):
        tool.execute_generated_code(code, tmp_path)


def test_generated_code_cannot_query_unselected_table(tmp_path, monkeypatch):
    monkeypatch.setattr(
        tool,
        "query_evidence",
        lambda table, **kwargs: {"rows": []},
    )
    code = '''
evidence_results = {}
result = query_evidence(
    table="Fraud_Alerts",
    columns=["Alert_ID"],
    filters=[],
    limit=5
)
evidence_results["alerts"] = result.get("rows", [])
'''
    with pytest.raises(ValueError, match="not selected during Planning"):
        tool.execute_generated_code(
            code,
            tmp_path,
            allowed_tables=["Transactions"],
        )


def test_preloaded_datetime_constructors_and_methods_are_allowed(tmp_path):
    code = '''
evidence_results = {}
observed = datetime.strptime("2026-11-27 10:30:00", "%Y-%m-%d %H:%M:%S")
cutoff = observed - timedelta(days=3)
anchor = datetime(2026, 11, 27, 10, 30, 0)
parsed_iso = datetime.fromisoformat("2026-11-27T10:30:00")
current_day = date.today()
current_time = datetime.now()
evidence_results["window"] = {
    "observed": observed.isoformat(),
    "cutoff": cutoff.isoformat(),
    "anchor": anchor.isoformat(),
    "today": date(2026, 11, 27).isoformat(),
    "parsed_iso": parsed_iso.isoformat(),
    "current_day": current_day.isoformat(),
    "current_time": current_time.isoformat(),
}
'''
    result = tool.execute_generated_code(code, tmp_path)
    assert result["evidence_results"]["window"]["observed"] == "2026-11-27T10:30:00"
    assert result["evidence_results"]["window"]["cutoff"] == "2026-11-24T10:30:00"
    assert result["evidence_results"]["window"]["anchor"] == "2026-11-27T10:30:00"
    assert result["evidence_results"]["window"]["parsed_iso"] == "2026-11-27T10:30:00"
    assert result["evidence_results"]["window"]["current_day"]
    assert result["evidence_results"]["window"]["current_time"]


def test_generated_code_can_only_query_planned_columns(tmp_path, monkeypatch):
    monkeypatch.setattr(
        tool,
        "query_evidence",
        lambda table, **kwargs: {"rows": [{"Transaction_ID": "T1"}]},
    )
    code = '''
evidence_results = {}
result = query_evidence(
    table="Transactions",
    columns=["Transaction_ID"],
    filters=[{"column": "Customer_ID", "operator": "=", "value": "C1"}],
    limit=5
)
evidence_results["rows"] = result["rows"]
'''
    result = tool.execute_generated_code(
        code,
        tmp_path,
        allowed_tables=["Transactions"],
        allowed_columns={"Transactions": ["Transaction_ID", "Customer_ID"]},
    )
    assert result["evidence_results"]["rows"] == [{"Transaction_ID": "T1"}]

    bad_code = code.replace('"Customer_ID"', '"Amount"')
    with pytest.raises(ValueError, match="Column was not selected during Planning"):
        tool.execute_generated_code(
            bad_code,
            tmp_path,
            allowed_tables=["Transactions"],
            allowed_columns={"Transactions": ["Transaction_ID", "Customer_ID"]},
        )


def test_generated_code_cannot_aggregate_unplanned_column(tmp_path, monkeypatch):
    monkeypatch.setattr(
        tool,
        "aggregate_evidence",
        lambda table, **kwargs: {"results": []},
    )
    code = '''
evidence_results = {}
result = aggregate_evidence(
    table="Transactions",
    group_by=["Transaction_status"],
    metrics=[{"function": "SUM", "column": "Amount", "alias": "total_amount"}],
    limit=10
)
evidence_results["summary"] = result["results"]
'''
    with pytest.raises(ValueError, match="Column was not selected during Planning"):
        tool.execute_generated_code(
            code,
            tmp_path,
            allowed_tables=["Transactions"],
            allowed_columns={"Transactions": ["Transaction_status"]},
        )


def test_safe_lambda_callbacks_are_accepted_and_executed(tmp_path):
    code = """
rows = [
    {"Transaction_ID": "TX1", "Timestamp": "2026-11-25"},
    {"Transaction_ID": "TX2", "Timestamp": "2026-11-27"},
]
ordered = sorted(rows, key=lambda row: row.get("Timestamp"))
latest = max(rows, key=lambda row: row.get("Timestamp"))
evidence_results = {
    "ordered_ids": [row.get("Transaction_ID") for row in ordered],
    "latest_id": latest.get("Transaction_ID"),
}
"""
    result = tool.execute_generated_code(code, tmp_path)
    assert result["evidence_results"]["ordered_ids"] == ["TX1", "TX2"]
    assert result["evidence_results"]["latest_id"] == "TX2"


def test_lambda_cannot_call_restricted_imports():
    code = """
rows = [{"value": 1}]
ordered = sorted(rows, key=lambda row: __import__("os"))
evidence_results = {"rows": ordered}
"""
    with pytest.raises(ValueError, match="unapproved function"):
        tool.validate_generated_code(code)


def test_direct_lambda_invocation_is_rejected():
    with pytest.raises(ValueError, match="Direct lambda invocation"):
        tool.validate_generated_code(
            "evidence_results = (lambda value: value)(1)"
        )


def test_datetime_and_date_strftime_work_without_import_access(tmp_path):
    code = """
moment = datetime(2026, 11, 27, 14, 7, 6, 123456)
day = date(2026, 11, 27)
evidence_results = {
    "datetime": moment.strftime("%Y-%m-%d %H:%M:%S.%f"),
    "date": day.strftime("%Y-%m-%d"),
    "escaped_percent": moment.strftime("%%Y"),
}
"""
    result = tool.execute_generated_code(code, tmp_path)
    assert result["evidence_results"]["datetime"] == "2026-11-27 14:07:06.123456"
    assert result["evidence_results"]["date"] == "2026-11-27"
    assert result["evidence_results"]["escaped_percent"] == "%Y"


def test_query_limit_is_capped_at_one_hundred():
    table = next(iter(tool.ALLOWED_TABLES))
    column = next(iter(tool.ALLOWED_TABLES[table]))
    with pytest.raises(ValueError, match="Limit must be between 1 and 100"):
        tool.query_evidence(table=table, columns=[column], limit=101)


def test_pandas_apply_accepts_safe_lambda_callback(tmp_path):
    code = """
frame = pd.DataFrame({"Timestamp": ["2026-11-25", "2026-11-27"]})
frame["year"] = frame["Timestamp"].apply(lambda value: value[:4])
evidence_results = {"years": frame["year"].tolist()}
"""
    result = tool.execute_generated_code(code, tmp_path)
    assert result["evidence_results"]["years"] == ["2026", "2026"]


# ---------------------------------------------------------------------------
# v2 regression tests: safe set.add() support and time-window helpers.
# These are local executor tests (no database, no model).
# ---------------------------------------------------------------------------

def test_safe_set_add_collects_values(tmp_path):
    code = '''
evidence_results = {}
seen = set()
for value in ["D1", "D2", "D1"]:
    seen.add(value)
evidence_results["distinct_devices"] = sorted(seen)
evidence_results["count"] = len(seen)
'''
    result = tool.execute_generated_code(code, tmp_path)
    assert result["evidence_results"] == {
        "distinct_devices": ["D1", "D2"], "count": 2,
    }


def test_add_inside_comprehension_loop_with_query_rows(tmp_path, monkeypatch):
    monkeypatch.setattr(
        tool,
        "query_evidence",
        lambda table, **kwargs: {"table": table, "rows": [
            {"Customer_Device_ID": "CD1", "Customer_ID": "C1", "Device_ID": "D1"},
            {"Customer_Device_ID": "CD2", "Customer_ID": "C2", "Device_ID": "D1"},
        ]},
    )
    code = '''
evidence_results = {}
links = query_evidence(table="Customer_Device",
                       columns=["Customer_Device_ID", "Customer_ID", "Device_ID"],
                       filters=[{"column": "Device_ID", "operator": "=", "value": "D1"}])
customers = set()
for row in links["rows"]:
    customers.add(row.get("Customer_ID"))
evidence_results["links"] = links
evidence_results["distinct_linked_customers"] = len(customers)
'''
    result = tool.execute_generated_code(code, tmp_path)
    assert result["evidence_results"]["distinct_linked_customers"] == 2


@pytest.mark.parametrize("snippet", [
    "s = set()\ns.add(1, 2)",
    "s = set()\ns.add()",
    "s = set()\ns.add(value=1)",
    "s = set()\nitems = [1]\ns.add(*items)",
])
def test_add_requires_exactly_one_positional_argument(snippet):
    with pytest.raises(ValueError, match="exactly one positional argument"):
        tool.validate_generated_code("evidence_results = {}\n" + snippet)


@pytest.mark.parametrize("snippet, message", [
    ("s = set()\ns.pop()", "unapproved method"),
    ("s = set()\ns.discard(1)", "unapproved method"),
    ("x = getattr(set(), 'add')", "restricted name|unapproved function"),
    ("x = __import__('os')", "restricted name|unapproved function"),
    ("s = set()\ns.add((1).__class__)", "Private/dunder"),
    ("import os", "unsupported syntax"),
])
def test_add_support_does_not_weaken_existing_restrictions(snippet, message):
    with pytest.raises(ValueError, match=message):
        tool.validate_generated_code("evidence_results = {}\n" + snippet)


def test_shift_timestamp_preserves_database_format():
    assert tool.shift_timestamp("2026-05-01 10:00:00", hours=-24) == "2026-04-30 10:00:00"
    assert (
        tool.shift_timestamp("2026-05-01 10:00:00.000000", minutes=-90)
        == "2026-05-01 08:30:00.000000"
    )
    assert tool.shift_timestamp("2026-05-01T10:00:00", days=-1) == "2026-04-30T10:00:00"
    assert tool.minutes_between("2026-05-01 10:00:00", "2026-05-01 10:14:30") == 14.5


def test_time_helpers_available_to_generated_code(tmp_path, monkeypatch):
    captured = {}

    def fake_query(table, **kwargs):
        captured.update(kwargs)
        return {"table": table, "rows": [
            {"Transaction_ID": "T1", "Timestamp": "2026-05-01 09:41:00"},
            {"Transaction_ID": "T2", "Timestamp": "2026-05-01 09:55:00"},
        ]}

    monkeypatch.setattr(tool, "query_evidence", fake_query)
    code = '''
evidence_results = {}
anchor = "2026-05-01 10:00:00"
lower = shift_timestamp(anchor, hours=-1)
rows = query_evidence(table="Transactions",
                      columns=["Transaction_ID", "Timestamp"],
                      filters=[{"column": "Timestamp", "operator": ">=", "value": lower},
                               {"column": "Timestamp", "operator": "<=", "value": anchor}],
                      order_by="Timestamp")
times = [r["Timestamp"] for r in rows["rows"]]
evidence_results["window"] = {"from": lower, "to": anchor}
evidence_results["intervals_minutes"] = [
    minutes_between(times[i - 1], times[i]) for i in range(1, len(times))
]
'''
    result = tool.execute_generated_code(
        code, tmp_path,
        allowed_tables=["Transactions"],
        allowed_columns={"Transactions": ["Transaction_ID", "Timestamp"]},
    )
    assert result["evidence_results"]["window"]["from"] == "2026-05-01 09:00:00"
    assert result["evidence_results"]["intervals_minutes"] == [14.0]
    assert captured["filters"][0]["value"] == "2026-05-01 09:00:00"



def test_beneficiary_receiver_id_alias_maps_internal_customer_id_to_real_column():
    request = {
        "queries": [{
            "name": "beneficiary_lookup",
            "operation": "query",
            "table": "Beneficiaries",
            "columns": ["Beneficiary_ID", "Customer_ID", "Beneficiary_status"],
            "filters": [{
                "column": "Receiver_ID", "operator": "=", "value": "C001107"
            }],
            "limit": 20,
        }]
    }

    normalized, notes = tool.normalize_known_retrieval_aliases(request)
    allowed = {
        "Beneficiaries": [
            "Beneficiary_ID", "Customer_ID", "Beneficiary_status",
            "Beneficiary_customer_ID",
        ]
    }
    clean = tool.validate_retrieval_request(
        normalized,
        allowed_tables=["Beneficiaries"],
        allowed_columns=allowed,
    )

    assert clean["queries"][0]["filters"][0]["column"] == "Beneficiary_customer_ID"
    assert notes and "Beneficiary_customer_ID" in notes[0]
    # The original model response remains unchanged for diagnostics.
    assert request["queries"][0]["filters"][0]["column"] == "Receiver_ID"


def test_beneficiary_receiver_id_alias_maps_external_account_to_account_column():
    request = {
        "queries": [{
            "name": "beneficiary_lookup",
            "operation": "query",
            "table": "Beneficiaries",
            "columns": ["Beneficiary_ID", "Beneficiary_status"],
            "filters": [{
                "column": "Receiver_ID", "operator": "=", "value": "SYN1234567890"
            }],
            "limit": 20,
        }]
    }
    normalized, notes = tool.normalize_known_retrieval_aliases(request)
    clean = tool.validate_retrieval_request(
        normalized,
        allowed_tables=["Beneficiaries"],
        allowed_columns={
            "Beneficiaries": [
                "Beneficiary_ID", "Beneficiary_status", "Beneficiary_account"
            ]
        },
    )
    assert clean["queries"][0]["filters"][0]["column"] == "Beneficiary_account"
    assert "Beneficiary_account" in notes[0]


def test_beneficiary_receiver_id_alias_rejects_mixed_identifier_types():
    request = {
        "queries": [{
            "name": "beneficiary_lookup",
            "operation": "query",
            "table": "Beneficiaries",
            "columns": ["Beneficiary_ID"],
            "filters": [{
                "column": "Receiver_ID", "operator": "IN",
                "value": ["C001107", "SYN1234567890"],
            }],
            "limit": 20,
        }]
    }
    with pytest.raises(ValueError, match="mixes internal customer IDs"):
        tool.normalize_known_retrieval_aliases(request)


def test_structured_retrieval_adds_planned_network_session_primary_key():
    request = {
        "queries": [{
            "name": "DeviceSessions",
            "operation": "query",
            "table": "Network_Sessions",
            "columns": ["Customer_ID", "Device_ID", "IP_address", "City", "Session_start"],
            "filters": [{
                "column": "Device_ID", "operator": "=", "value": "D0003294"
            }],
            "time_window": {
                "column": "Session_start",
                "anchor": "alert_timestamp",
                "hours_before": 24,
            },
            "limit": 50,
        }]
    }
    allowed = {
        "Network_Sessions": [
            "Session_ID", "Customer_ID", "Device_ID", "IP_address", "City",
            "Session_start",
        ]
    }

    normalized, notes = tool.normalize_missing_primary_keys(request, allowed)
    clean = tool.validate_retrieval_request(
        normalized,
        allowed_tables=["Network_Sessions"],
        allowed_columns=allowed,
        case_time_anchor={"alert_timestamp": "2026-11-28 10:00:00"},
    )

    assert "Session_ID" in clean["queries"][0]["columns"]
    assert any("Network_Sessions.Session_ID" in note for note in notes)
    # The normalizer must not mutate the original model response.
    assert "Session_ID" not in request["queries"][0]["columns"]


def test_structured_retrieval_does_not_add_unplanned_primary_key():
    request = {
        "queries": [{
            "name": "DeviceSessions",
            "operation": "query",
            "table": "Network_Sessions",
            "columns": ["Device_ID", "IP_address"],
            "filters": [],
            "limit": 10,
        }]
    }
    normalized, notes = tool.normalize_missing_primary_keys(
        request,
        {"Network_Sessions": ["Device_ID", "IP_address"]},
    )
    assert "Session_ID" not in normalized["queries"][0]["columns"]
    assert notes == []
    with pytest.raises(ValueError, match="must include primary-key columns"):
        tool.validate_retrieval_request(
            normalized,
            allowed_tables=["Network_Sessions"],
            allowed_columns={"Network_Sessions": ["Device_ID", "IP_address"]},
        )


def test_duplicate_structured_retrieval_operations_are_deduplicated():
    request = {
        "queries": [
            {
                "name": "recent_a", "operation": "query", "table": "Transactions",
                "columns": ["Transaction_ID", "Timestamp"],
                "filters": [{"column": "Customer_ID", "operator": "=", "value": "C1"}],
                "limit": 50,
            },
            {
                "name": "recent_b", "operation": "query", "table": "Transactions",
                "columns": ["Timestamp", "Transaction_ID"],
                "filters": [{"column": "Customer_ID", "operator": "=", "value": "C1"}],
                "limit": 50,
            },
        ]
    }
    clean, notes = tool.normalize_duplicate_retrieval_queries(request)
    assert len(clean["queries"]) == 1
    assert clean["queries"][0]["name"] == "recent_a"
    assert len(notes) == 1 and "recent_b" in notes[0]
    assert len(request["queries"]) == 2  # input is not mutated


def test_unbounded_customer_device_lookup_still_enforces_alert_upper_cutoff(
    tmp_path, monkeypatch
):
    captured = {}

    def fake_query_evidence(table, **kwargs):
        captured["table"] = table
        captured.update(kwargs)
        return {
            "table": table,
            "columns": kwargs["columns"],
            "returned_records": 0,
            "limit": kwargs["limit"],
            "rows": [],
        }

    monkeypatch.setattr(tool, "query_evidence", fake_query_evidence)
    class DummyConnection:
        def close(self):
            return None

    monkeypatch.setattr(tool, "connect_readonly", lambda: DummyConnection())
    request = {"queries": [{
        "name": "device_links",
        "operation": "query",
        "table": "Customer_Device",
        "columns": ["Customer_Device_ID", "Customer_ID", "Device_ID", "First_seen"],
        "filters": [{"column": "Device_ID", "operator": "=", "value": "D001234"}],
        "limit": 100,
    }]}
    result = tool.execute_retrieval_request(
        request,
        tmp_path,
        allowed_tables=["Customer_Device"],
        allowed_columns={
            "Customer_Device": [
                "Customer_Device_ID", "Customer_ID", "Device_ID", "First_seen",
            ]
        },
        evidence_cutoff="2026-10-02 03:49:39",
        case_time_anchor={"alert_timestamp": "2026-10-02 03:49:39"},
    )

    assert captured["table"] == "Customer_Device"
    assert captured["filters"] == [{
        "column": "Device_ID", "operator": "=", "value": "D001234",
    }]
    assert captured["evidence_cutoff"] == "2026-10-02 03:49:39"
    assert "time_window_applied" not in result["evidence_results"]["device_links"]
