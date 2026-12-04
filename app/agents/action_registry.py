"""Canonical, deterministic registry of FAA investigative actions.

The Qwen planner may choose an action ID, but Python validates it against this
registry and constructs the authoritative parameter block from the case and
verified schema. This keeps the plan semantic and bounded without introducing
an ML classifier or allowing the model to expand query permissions.
"""

from __future__ import annotations

import re



ACTION_REGISTRY = {
    "transaction_history": {
        "description": "Inspect the customer's or transaction's prior transaction records.",
        "table_hints": ["Transactions"],
        "required_columns": {"Transactions": ["Transaction_ID", "Timestamp"]},
    },
    "transaction_velocity": {
        "description": "Measure transaction frequency and pace in comparable time windows.",
        "table_hints": ["Transactions"],
        "required_columns": {"Transactions": ["Transaction_ID", "Timestamp"]},
    },
    "authentication_activity": {
        "description": "Inspect authentication events, outcomes and attempts.",
        "table_hints": ["Authentication_Logs", "Biometric_Logs"],
        "required_columns": {},
    },
    "device_linkage": {
        "description": "Resolve and inspect customer-device relationships.",
        "table_hints": ["Customer_Device", "Devices", "Network_Sessions"],
        "required_columns": {},
    },
    "session_activity": {
        "description": "Inspect network sessions, locations and session timing.",
        "table_hints": ["Network_Sessions"],
        "required_columns": {},
    },
    "beneficiary_relationships": {
        "description": "Inspect beneficiary creation, ownership and transfer relationships.",
        "table_hints": ["Beneficiaries", "Transactions"],
        "required_columns": {},
    },
    "complaint_history": {
        "description": "Inspect complaints and case history relevant to the customer or transaction.",
        "table_hints": ["Complaints", "Cases"],
        "required_columns": {},
    },
    "identity_verification": {
        "description": "Inspect KYC and identity re-verification records.",
        "table_hints": ["KYC_records"],
        "required_columns": {},
    },
    "agent_retailer_activity": {
        "description": "Inspect agent or retailer records associated with the activity.",
        "table_hints": ["Agent_Retailers", "Transactions"],
        "required_columns": {},
    },
    "cross_account_device": {
        "description": "Investigate device reuse and linked activity across customer accounts.",
        "table_hints": ["Customer_Device", "Network_Sessions", "Transactions"],
        "required_columns": {},
    },
}


def infer_action_id(lead: str, tables=None) -> str:
    text = re.sub(r"[_-]+", " ", str(lead or "").lower())
    table_set = {str(item) for item in (tables or [])}
    if any(word in text for word in ("velocity", "frequency", "burst", "rapid", "transaction pace")):
        return "transaction_velocity"
    if any(word in text for word in ("multi account", "multiple accounts", "shared device", "cross account")):
        return "cross_account_device"
    if "kyc" in text or "identity" in text or "re verification" in text or "reverification" in text:
        return "identity_verification"
    if "auth" in text or "otp" in text or "mpin" in text or "biometric" in text:
        return "authentication_activity"
    if "beneficiar" in text or "receiver" in text or "recipient" in text:
        return "beneficiary_relationships"
    if "complaint" in text or "case history" in text:
        return "complaint_history"
    if "agent" in text or "retailer" in text:
        return "agent_retailer_activity"
    if "session" in text or "ip address" in text or "location" in text:
        return "session_activity"
    if "device" in text or table_set.intersection({"Customer_Device", "Devices"}):
        return "device_linkage"
    return "transaction_history"


def build_action_descriptor(plan, case_context=None):
    """Return a canonical action descriptor with case-derived parameters."""
    case_context = case_context or {}
    alert = case_context.get("alert") or {}
    transaction = case_context.get("transaction") or {}
    relationships = case_context.get("relationship_resolution") or {}
    action_id = plan.get("canonical_action_id") or infer_action_id(
        plan.get("selected_lead"), plan.get("tables_to_inspect")
    )
    if action_id not in ACTION_REGISTRY:
        raise ValueError(f"Unknown canonical investigative action: {action_id}")

    parameters = {
        "customer_id": transaction.get("Customer_ID") or alert.get("Customer_ID"),
        "transaction_id": transaction.get("Transaction_ID") or alert.get("Transaction_ID"),
        "session_id": transaction.get("Session_ID"),
        "device_id": relationships.get("resolved_device_id"),
        "time_scope": __import__(
            "app.agents.fraud_analyst_assistant", fromlist=["_extract_lead_time_scope"]
        )._extract_lead_time_scope(plan.get("selected_lead")),
        "selected_tables": list(plan.get("tables_to_inspect") or []),
    }
    return {
        "action_id": action_id,
        "description": ACTION_REGISTRY[action_id]["description"],
        "objective": str(plan.get("expected_insight") or plan.get("reason") or ""),
        "parameters": parameters,
        "registry_version": "1.0",
    }


def validate_action_plan(plan, schemas):
    action_id = plan.get("canonical_action_id")
    if action_id not in ACTION_REGISTRY:
        raise ValueError(f"Planning selected an unregistered action ID: {action_id!r}")
    definition = ACTION_REGISTRY[action_id]
    selected_tables = set(plan.get("tables_to_inspect") or [])
    if plan.get("canonical_action_inferred"):
        return {
            "action_id": action_id,
            "table_hints_available": [table for table in definition["table_hints"] if table in schemas],
            "table_hints_selected": [table for table in definition["table_hints"] if table in selected_tables],
            "validation_mode": "inferred_compatibility",
        }
    selected_columns = plan.get("columns_to_retrieve") or {}
    missing_tables = [
        table for table in definition["table_hints"]
        if table in schemas and table in selected_tables
    ]
    if action_id == "transaction_velocity" and "Transactions" in schemas:
        if "Transactions" not in selected_tables:
            raise ValueError("transaction_velocity requires Transactions in the selected tables.")
        required = definition["required_columns"]["Transactions"]
        schema_columns = schemas["Transactions"].get("columns", [])
        available = {
            item.get("name") for item in schema_columns if isinstance(item, dict)
        }
        unavailable = [column for column in required if column not in available]
        if unavailable:
            raise ValueError(
                "The live schema cannot support transaction_velocity; required columns are unavailable: "
                + ", ".join(unavailable)
            )
        missing = [
            column for column in required
            if column not in selected_columns.get("Transactions", [])
        ]
        if missing:
            raise ValueError(
                "transaction_velocity is missing required selected columns: " + ", ".join(missing)
            )
    return {
        "action_id": action_id,
        "table_hints_available": [table for table in definition["table_hints"] if table in schemas],
        "table_hints_selected": missing_tables,
    }
