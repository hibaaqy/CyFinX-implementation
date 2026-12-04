"""Unit tests for table-aware evidence attribution (no database needed)."""

from app.utils.evidence_references import (
    EXCLUDED_REFERENCE_FIELDS,
    TABLE_PRIMARY_KEYS,
    explain_invalid_reference,
    extract_record_identifiers,
    extract_relationship_identifiers,
    extract_source_records,
    infer_row_tables,
    is_authentication_record,
)


def test_primary_keys_come_from_operational_schema():
    assert TABLE_PRIMARY_KEYS["Transactions"] == "Transaction_ID"
    assert TABLE_PRIMARY_KEYS["Biometric_Logs"] == "Biometric_event_ID"
    assert TABLE_PRIMARY_KEYS["Authentication_Logs"] == "Auth_event_ID"
    assert TABLE_PRIMARY_KEYS["Fraud_Alerts"] == "Alert_ID"


def test_known_source_record_examples_are_attributed_to_their_tables():
    evidence = {
        "tx": {"table": "Transactions", "rows": [{
            "Transaction_ID": "TX000114002", "Customer_ID": "C0001",
            "Session_ID": "SES1", "Receiver_ID": "R1", "Amount": 10,
        }]},
        "bio": {"table": "Biometric_Logs", "rows": [{
            "Biometric_event_ID": "BIO00014497", "Transaction_ID": "TX000114002",
            "Customer_ID": "C0001", "Result": "success",
        }]},
        "auth": {"table": "Authentication_Logs", "rows": [{
            "Auth_event_ID": "AUTH00155867", "Customer_ID": "C0001",
            "Device_ID": "DEV1", "Session_ID": "SES1", "Result": "success",
        }]},
    }
    records = extract_source_records(evidence)
    assert list(records) == ["TX000114002", "BIO00014497", "AUTH00155867"]
    assert records["BIO00014497"]["table"] == "Biometric_Logs"
    assert records["AUTH00155867"]["table"] == "Authentication_Logs"


def test_customer_case_receiver_ids_are_never_references():
    evidence = [{
        "Case_ID": "CASE1", "Customer_ID": "C1", "Alert_ID": "ALT1",
        "Case_source": "alert",
    }, {
        "Transaction_ID": "TX1", "Customer_ID": "C1", "Receiver_ID": "R1",
        "Amount": 5,
    }, {
        "Beneficiary_ID": "B1", "Customer_ID": "C1",
        "Beneficiary_customer_ID": "C2", "Beneficiary_added_time": "2026-01-01",
    }, {
        "Customer_ID": "C9", "City": "Lahore", "Acc_Status": "active",
    }]
    ids = extract_record_identifiers(evidence)
    for excluded in ("CASE1", "C1", "R1", "C2", "C9"):
        assert excluded not in ids
    assert "TX1" in ids and "B1" in ids
    assert {"Case_ID", "Customer_ID", "Receiver_ID"} <= EXCLUDED_REFERENCE_FIELDS


def test_foreign_keys_are_not_source_records():
    # A Transaction_ID inside a Biometric_Logs row is a relationship only.
    evidence = {"table": "Biometric_Logs", "rows": [
        {"Biometric_event_ID": "BIO1", "Transaction_ID": "TX9", "Agent_ID": "AG1"}
    ]}
    assert extract_record_identifiers(evidence) == ["BIO1"]
    relationships = extract_relationship_identifiers(evidence)
    assert relationships["Transaction_ID"] == ["TX9"]
    assert relationships["Agent_ID"] == ["AG1"]


def test_device_and_session_ids_are_relationship_values_unless_row_retrieved():
    untyped_filter_values = [{"Session_ID": "S1"}, {"Device_ID": "D1", "n": 3}]
    assert extract_record_identifiers(untyped_filter_values) == []
    rel = extract_relationship_identifiers(untyped_filter_values)
    assert rel["Session_ID"] == ["S1"] and rel["Device_ID"] == ["D1"]

    # Retrieved Network_Sessions / Devices rows are source records.
    typed = {
        "sessions": {"table": "Network_Sessions", "rows": [
            {"Session_ID": "S2", "Device_ID": "D2", "City": "Multan"}
        ]},
        "device": [{"Device_ID": "D3", "Device_model": "X"}],
    }
    records = extract_source_records(typed)
    assert records["S2"]["table"] == "Network_Sessions"
    assert records["D3"]["table"] == "Devices"
    assert "D2" not in records  # FK inside the session row


def test_live_executor_verified_source_ids_override_static_model_metadata():
    # The live schema registry is authoritative for query execution. When its
    # primary key differs from the ORM model, use the executor-verified IDs
    # rather than accidentally citing a same-named foreign-key field.
    evidence = {
        "query": {
            "table": "Transactions",
            "rows": [{
                "Live_Transaction_PK": "TX-LIVE-PK",
                "Transaction_ID": "TX-RELATED-FK",
                "Customer_ID": "C1",
            }],
            "source_record_ids": ["TX-LIVE-PK"],
            "source_record_count": 1,
            "execution_status": "executed_with_rows",
        }
    }
    records = extract_source_records(evidence)
    assert list(records) == ["TX-LIVE-PK"]
    assert records["TX-LIVE-PK"]["table"] == "Transactions"
    assert "TX-RELATED-FK" not in records


def test_live_executor_verified_ids_support_tables_not_in_static_orm_metadata():
    evidence = {
        "query": {
            "table": "Live_Extension_Table",
            "rows": [{"Live_PK": "ROW-1"}],
            "source_record_ids": ["ROW-1"],
            "source_record_count": 1,
            "execution_status": "executed_with_rows",
        }
    }
    records = extract_source_records(evidence)
    assert list(records) == ["ROW-1"]
    assert records["ROW-1"]["table"] == "Live_Extension_Table"


def test_unverified_source_record_ids_are_not_trusted():
    evidence = {
        "query": {
            "table": "Live_Extension_Table",
            "rows": [{"Live_PK": "ROW-1"}],
            "source_record_ids": ["UNVERIFIED-1"],
            "source_record_count": 1,
        }
    }
    assert extract_source_records(evidence) == {}


def test_aggregate_results_without_primary_keys_have_no_source_records():
    evidence = {"table": "Customer_Device", "results": [{"Device_ID": "D1", "n": 3}]}
    assert extract_record_identifiers(evidence) == []


def test_untyped_rows_resolve_foreign_keys_by_table():
    assert infer_row_tables({"Alert_ID": "A", "Transaction_ID": "T"}) == ["Fraud_Alerts"]
    assert infer_row_tables({"Transaction_ID": "T", "Session_ID": "S"}) == ["Transactions"]
    assert infer_row_tables({"Auth_event_ID": "E", "Device_ID": "D"}) == ["Authentication_Logs"]


def test_derived_event_id_lists_are_accepted_only_for_event_tables():
    evidence = {"transaction_ids": ["TX1", "TX2"], "device_ids": ["D1"]}
    assert extract_record_identifiers(evidence) == ["TX1", "TX2"]


def test_explain_invalid_reference_names_relationship_role():
    records = extract_source_records({"table": "Authentication_Logs", "rows": [
        {"Auth_event_ID": "AUTH1", "Device_ID": "D1"}
    ]})
    rel = extract_relationship_identifiers({"table": "Authentication_Logs", "rows": [
        {"Auth_event_ID": "AUTH1", "Device_ID": "D1"}
    ]})
    assert "Device_ID relationship" in explain_invalid_reference("D1", records, rel)
    assert "does not appear" in explain_invalid_reference("ZZZ", records, rel)
    assert is_authentication_record("AUTH1", records)
