"""Playbooks must reference only real schema tables/columns and no labels."""

import json

import pytest

from app.agents.investigation_playbooks import (
    PLAYBOOKS,
    TIME_COLUMNS,
    classify_alert_type,
    playbook_for_alert,
    structural_columns,
)
from app.database.models import Base

SCHEMA = {t.name: {c.name for c in t.columns} for t in Base.metadata.sorted_tables}


def test_every_playbook_column_exists_in_operational_schema():
    for family, playbook in PLAYBOOKS.items():
        for table, columns in playbook["columns"].items():
            assert table in SCHEMA, f"{family}: unknown table {table}"
            unknown = set(columns) - SCHEMA[table]
            assert not unknown, f"{family}: {table} has no columns {unknown}"


def test_time_columns_exist():
    for table, column in TIME_COLUMNS.items():
        assert column in SCHEMA[table]


def test_beneficiaries_has_no_city_column_and_guidance_never_uses_it():
    assert "City" not in SCHEMA["Beneficiaries"]
    for playbook in PLAYBOOKS.values():
        assert "City" not in playbook["columns"].get("Beneficiaries", [])
        assert "Beneficiaries.City" not in json.dumps(playbook)


def test_playbooks_contain_no_ground_truth_or_scenario_labels():
    text = json.dumps(PLAYBOOKS).lower()
    for forbidden in (
        "ground_truth", "ground truth", "fraud_type", "scenario_id",
        "account_takeover", "ato_new_device", "is_fraud", "label",
    ):
        assert forbidden not in text


@pytest.mark.parametrize("alert_type, family", [
    ("unusual_account_access_activity", "account_access"),
    ("rapid_multi_account_device_use", "multi_account_device"),
    ("unusual_multi_account_device_activity", "multi_account_device"),
    ("unusual_authenticated_transaction", "authenticated_transaction"),
    ("unusual_cashout_velocity", "cashout_velocity"),
    ("unusual_cashout_amount", "cashout_amount"),
    ("identity_reverification_required", "identity_reverification"),
    ("new_device_activity", "new_device"),
    ("credential_recovery_activity", "credential_recovery"),
    ("repeated_biometric_attempts", "biometric"),
    ("unusual_wallet_activity", "general"),
    (None, "general"),
])
def test_alert_types_map_to_specific_playbooks(alert_type, family):
    assert classify_alert_type(alert_type) == family


def test_identity_playbook_states_mpin_is_not_reverification():
    guidance = playbook_for_alert("identity_reverification_required")
    assert any("NOT identity re-verification" in c for c in guidance["cautions"])


def test_velocity_playbook_requests_counts_intervals_and_cumulative_amounts():
    guidance = playbook_for_alert("unusual_cashout_velocity")
    text = " ".join(guidance["cautions"] + guidance["candidate_questions"])
    for term in ("count", "minutes_between", "cumulative", "ending at the alert"):
        assert term in text


def test_structural_columns_include_pk_time_join_and_registered_lookup_keys():
    tx_columns = SCHEMA["Transactions"]
    cols = structural_columns("Transactions", tx_columns)
    assert cols[:2] == ["Transaction_ID", "Timestamp"]
    assert {"Customer_ID", "Session_ID", "Beneficiary_ID", "Agent_ID"} <= set(cols)
    assert "Receiver_ID" not in cols  # not a declared foreign key
    assert structural_columns("Transactions", ["Transaction_ID"]) == ["Transaction_ID"]

    beneficiary_cols = structural_columns("Beneficiaries", SCHEMA["Beneficiaries"])
    assert "Beneficiary_customer_ID" in beneficiary_cols
    assert structural_columns("Beneficiaries", ["Beneficiary_ID"]) == ["Beneficiary_ID"]


def test_multi_account_device_playbook_separates_link_history_from_session_window():
    guidance = playbook_for_alert("rapid_multi_account_device_use")
    questions = " ".join(guidance["candidate_questions"])
    cautions = " ".join(guidance["cautions"])
    assert "ALL pre-alert" in questions
    assert "24h window before the alert" in questions
    assert "all pre-alert sessions" in questions
    assert "link-creation timestamp" in cautions
    assert "upper cutoff" in cautions
