"""Alert-type-specific investigative guidance for FAA Planning and Analysis.

The FAA paper lets the LLM choose each lead dynamically from domain knowledge.
A 4B model benefits from being reminded which *questions* matter for the
alert type it is investigating and which real tables/columns can answer them.
These playbooks therefore provide candidate questions, schema-grounded
columns and interpretation cautions. They do NOT:

* prescribe a fixed checklist or number of steps (Planning still chooses one
  lead per step and may deviate);
* contain fraud thresholds or scoring rules;
* contain ground-truth labels, scenario names or expected outcomes.

Every table/column named here is checked against ``app.database.models`` by
the unit tests, so the guidance cannot introduce non-existent schema fields.
"""

from app.utils.evidence_references import (
    TABLE_COLUMNS,
    TABLE_FOREIGN_KEYS,
    TABLE_PRIMARY_KEYS,
)

# The record-creation time column of each table, used to anchor, sort and
# restrict windows. It is the same column the executor uses for the
# post-alert evidence boundary.
from app.utils.evidence_boundary import BOUNDARY_COLUMNS as TIME_COLUMNS  # noqa: E402

COMMON_CAUTIONS = (
    "Anchor every time window to case_time_anchor and exclude records after "
    "the alert timestamp; state the window bounds you used.",
    "Compare against the customer's own recent history before the alert, not "
    "the full history; windows are analysis periods, not fraud thresholds.",
    "Successful MPIN/OTP/biometric authentication shows a credential or "
    "biometric was presented; it does not by itself establish who operated "
    "the account or that the activity was legitimate.",
    "Missing records or null fields are limitations, not evidence of fraud "
    "or legitimacy.",
)

_VELOCITY_METHOD = (
    "For velocity, report per window: transaction count, first/last "
    "Timestamp, minutes between consecutive transactions (minutes_between), "
    "cumulative Amount, and whether the same Agent_ID/Session_ID repeats."
)

PLAYBOOKS = {
    "account_access": {
        "focus": "Whether the access sequence before the alerted transaction "
                 "departs from the customer's own recent access pattern.",
        "questions": [
            "Authentication_Logs events in the alert session and the preceding "
            "24h: Event_type order, Result, Failure_reason, Attempt_count, Device_ID.",
            "Was the session device newly linked? Customer_Device First_seen and "
            "Link_status for that Device_ID versus the alert Timestamp.",
            "Did session City/IP_address/Network_type differ from the customer's "
            "recent Network_Sessions before the alert?",
            "Was the Beneficiary added shortly before the transaction "
            "(Beneficiaries.Beneficiary_added_time)?",
        ],
        "columns": {
            "Authentication_Logs": ["Event_type", "Result", "Failure_reason",
                                    "Attempt_count", "Auth_method"],
            "Customer_Device": ["First_seen", "Link_status"],
            "Network_Sessions": ["City", "IP_address", "Network_type"],
            "Beneficiaries": ["Beneficiary_added_time", "Beneficiary_status"],
        },
        "cautions": (),
    },
    "multi_account_device": {
        "focus": "Resolve the alerted transaction's session to its actual device, "
                 "then determine whether that device is linked to several customer "
                 "accounts and whether their activity converges.",
        "questions": [
            "Resolve the alert transaction's Session_ID through "
            "Network_Sessions.Session_ID to the actual Network_Sessions.Device_ID. "
            "Never invent or use a placeholder Device_ID.",
            "Customer_Device rows for the resolved Device_ID across ALL pre-alert "
            "link history (do not restrict First_seen to the behavioural 24h "
            "window): how many distinct Customer_ID values, their First_seen "
            "times and Link_status.",
            "Network_Sessions on that Device_ID: session order, IP_address and "
            "City overlap across accounts in the 24h window before the alert.",
            "If the 24h Network_Sessions query is empty, separately check all "
            "pre-alert sessions for that Device_ID before concluding that no "
            "historical session exists.",
            "Transactions from the linked accounts in the same window: do "
            "Receiver_ID or Beneficiary_ID values converge? (Receiver_ID is a "
            "filter value only, never an evidence citation.)",
        ],
        "columns": {
            "Customer_Device": ["Device_ID", "First_seen", "Last_seen", "Link_status"],
            "Network_Sessions": ["Device_ID", "Session_start", "IP_address", "City"],
            "Transactions": ["Receiver_ID", "Beneficiary_ID", "Amount", "Transaction_Type"],
        },
        "cautions": (
            "Shared devices can have benign explanations (family/agent "
            "handsets); report the observed linkage and timing, not intent.",
            "Customer_Device.First_seen is a link-creation timestamp and may "
            "predate the 24-hour session-analysis window. Query all matching "
            "links on/before the alert; the executor enforces the alert-time "
            "upper cutoff.",
            "An empty 24-hour Network_Sessions result does not establish that "
            "the device has no historical sessions. Check all pre-alert "
            "sessions separately before making an existence claim.",
        ),
    },
    "authenticated_transaction": {
        "focus": "Whether context around an authenticated transaction (device "
                 "age, location, beneficiary age, prior access) is unusual "
                 "for this customer.",
        "questions": [
            "Device used in the transaction session: Customer_Device First_seen "
            "relative to the transaction and any binding events "
            "(Authentication_Logs Event_type) before it.",
            "Session City/IP_address versus the customer's recent sessions.",
            "Beneficiary_added_time versus the transaction Timestamp, and prior "
            "transfers to the same Beneficiary_ID before the alert.",
            "Transfer Amount versus the customer's recent transfers before the alert.",
        ],
        "columns": {
            "Customer_Device": ["First_seen", "Link_status"],
            "Authentication_Logs": ["Event_type", "Result", "Auth_method"],
            "Network_Sessions": ["City", "IP_address"],
            "Beneficiaries": ["Beneficiary_added_time"],
            "Transactions": ["Amount", "Transaction_Type", "Beneficiary_ID"],
        },
        "cautions": (
            "A first-attempt successful MPIN login is compatible with both the "
            "customer and someone holding the customer's credentials.",
        ),
    },
    "cashout_velocity": {
        "focus": "The sequence and pace of cash movements immediately around "
                 "the alerted cash-out.",
        "questions": [
            "Transactions for the customer in the alert session and in windows "
            "ending at the alert Timestamp (e.g. preceding 1h and 24h): counts, "
            "intervals, cumulative Amount, Transaction_Type sequence (cash_in "
            "followed by cash_out), Agent_ID repetition.",
            "Sender_balance_before/after across that sequence.",
            "Biometric_Logs for the alerted Transaction_ID: Attempt_count, "
            "Failed_attempts, Result, Agent_ID.",
        ],
        "columns": {
            "Transactions": ["Timestamp", "Transaction_Type", "Amount", "Agent_ID",
                             "Session_ID", "Sender_balance_before",
                             "Sender_balance_after"],
            "Biometric_Logs": ["Attempt_count", "Failed_attempts", "Result", "Agent_ID"],
        },
        "cautions": (_VELOCITY_METHOD,),
    },
    "cashout_amount": {
        "focus": "How the alerted cash-out amount compares with the customer's "
                 "own recent cash-outs before the alert.",
        "questions": [
            "Customer's cash_out Transactions in a bounded recent period before "
            "the alert: count, MIN/AVG/MAX Amount (aggregate_evidence) and the "
            "underlying Transaction_IDs.",
            "Was the cash-out funded by a cash_in shortly before it (same "
            "session or Agent_ID)?",
            "Biometric_Logs outcome for the alerted Transaction_ID.",
        ],
        "columns": {
            "Transactions": ["Timestamp", "Transaction_Type", "Amount", "Agent_ID",
                             "Sender_balance_before", "Sender_balance_after"],
            "Biometric_Logs": ["Attempt_count", "Failed_attempts", "Result"],
        },
        "cautions": (
            "If the customer has few prior cash-outs in the period, say the "
            "comparison is weak rather than calling the amount unusual.",
        ),
    },
    "identity_reverification": {
        "focus": "Whether identity was actually re-verified (KYC outcome) "
                 "around reactivation or a new device, and what happened next.",
        "questions": [
            "KYC_records for the customer: every record's KYC_status, "
            "KYC_Reg_Date, KYC_last_updated_date; do identity fields "
            "(Full_name, CNIC, Guardian_Name, DOB) agree across records?",
            "customers.Acc_Status and the gap between the last Transactions "
            "before reactivation and the alert.",
            "Authentication_Logs reactivation/binding events (Event_type, "
            "Auth_method, Result) and the Device_ID used.",
        ],
        "columns": {
            "KYC_records": ["KYC_status", "KYC_Reg_Date", "KYC_last_updated_date",
                            "Full_name", "CNIC", "Guardian_Name", "DOB"],
            "customers": ["Acc_Status", "Reg_Date"],
            "Authentication_Logs": ["Event_type", "Auth_method", "Result"],
        },
        "cautions": (
            "MPIN or OTP success is NOT identity re-verification; only KYC "
            "records establish the re-verification outcome. If no KYC outcome "
            "exists, record that as unresolved.",
            "Report whether identity fields match; do not reproduce full CNIC "
            "values in findings.",
        ),
    },
    "new_device": {
        "focus": "When and how the device became linked and what the account "
                 "did on it before the alert.",
        "questions": [
            "Customer_Device First_seen/Link_status and Devices "
            "Device_first_seen for the session device.",
            "Authentication_Logs binding events (Event_type, Auth_method, "
            "Result) for that Device_ID and minutes from binding to the transaction.",
            "Is the same Device_ID linked to other customers (Customer_Device)?",
        ],
        "columns": {
            "Customer_Device": ["Device_ID", "First_seen", "Link_status"],
            "Devices": ["Device_first_seen", "Device_status", "Device_model"],
            "Authentication_Logs": ["Event_type", "Auth_method", "Result"],
        },
        "cautions": (),
    },
    "credential_recovery": {
        "focus": "The failed-login, recovery and reset sequence and how soon "
                 "value moved afterwards.",
        "questions": [
            "Authentication_Logs ordered by Event_timestamp in the 24h before "
            "the alert: failed LOGIN, MPIN recovery/reset events, Device_ID, Result.",
            "Was recovery performed on a newly linked device (Customer_Device First_seen)?",
            "Minutes from the reset to the alerted transaction; any new Beneficiary in between.",
        ],
        "columns": {
            "Authentication_Logs": ["Event_type", "Result", "Failure_reason",
                                    "Attempt_count", "Auth_method"],
            "Customer_Device": ["First_seen", "Link_status"],
            "Beneficiaries": ["Beneficiary_added_time"],
        },
        "cautions": (
            "A successful reset proves the recovery factor was presented, not "
            "who presented it.",
        ),
    },
    "biometric": {
        "focus": "The biometric attempt pattern for the transaction and "
                 "whether it fits the customer's own recent biometric history.",
        "questions": [
            "Biometric_Logs for the alerted Transaction_ID: Attempt_count, "
            "Failed_attempts, Result, Biometric_required, Agent_ID.",
            "The customer's recent Biometric_Logs before the alert (same Agent_ID or not).",
            "Customer session City versus Agent_Retailers.City for the Agent_ID.",
        ],
        "columns": {
            "Biometric_Logs": ["Attempt_count", "Failed_attempts", "Result",
                               "Biometric_required", "Agent_ID"],
            "Agent_Retailers": ["City", "Agent_status"],
        },
        "cautions": (
            "A biometric match after failures is not proof that the customer "
            "was present or consented.",
        ),
    },
    "transaction_velocity": {
        "focus": "The count and pace of transactions in windows ending at the "
                 "alerted transaction.",
        "questions": [
            "Customer Transactions in the alert session and preceding 1h/24h "
            "windows: count, intervals, cumulative Amount, Transaction_Type.",
        ],
        "columns": {
            "Transactions": ["Timestamp", "Transaction_Type", "Amount", "Session_ID"],
        },
        "cautions": (_VELOCITY_METHOD,),
    },
    "general": {
        "focus": "Establish what about the alerted transaction differs from "
                 "the customer's own recent activity.",
        "questions": [
            "Linked session, device and beneficiary context of the transaction.",
            "Customer's recent Transactions before the alert for comparison.",
        ],
        "columns": {},
        "cautions": (),
    },
}


def classify_alert_type(alert_type):
    """Map an operational Alert_type string to a playbook family."""
    text = str(alert_type or "").lower().replace("-", "_").replace(" ", "_")
    cash = "cashout" in text or "cash_out" in text
    if "biometric" in text:
        return "biometric"
    if "reverif" in text or "kyc" in text or "identity" in text:
        return "identity_reverification"
    if "recovery" in text or "credential" in text or "reset" in text:
        return "credential_recovery"
    if "multi_account" in text or ("multi" in text and "device" in text):
        return "multi_account_device"
    if cash and "velocity" in text:
        return "cashout_velocity"
    if cash:
        return "cashout_amount"
    if "authenticated" in text:
        return "authenticated_transaction"
    if "new_device" in text or "device" in text:
        return "new_device"
    if "access" in text or "login" in text:
        return "account_access"
    if "velocity" in text:
        return "transaction_velocity"
    return "general"


def playbook_for_alert(alert_type, available_tables=None):
    """Return compact, schema-filtered guidance for the alert type."""
    family = classify_alert_type(alert_type)
    playbook = PLAYBOOKS[family]
    available = set(available_tables) if available_tables is not None else None
    columns = {
        table: cols for table, cols in playbook["columns"].items()
        if available is None or table in available
    }
    return {
        "alert_family": family,
        "focus": playbook["focus"],
        "candidate_questions": list(playbook["questions"]),
        "useful_columns": columns,
        "cautions": list(COMMON_CAUTIONS) + list(playbook["cautions"]),
    }


# Relationship fields that are intentionally not declared as SQL foreign keys
# but are still required to resolve common investigative joins.  In particular,
# Receiver_ID is stored on Transactions while the corresponding internal
# recipient identifier on Beneficiaries is Beneficiary_customer_ID.
TABLE_LOOKUP_COLUMNS = {
    "Beneficiaries": ("Beneficiary_customer_ID",),
}


def structural_columns(table, available_columns):
    """Columns needed to identify, join, filter and time-restrict rows.

    Returns the table's primary key, its time column, declared foreign keys,
    and explicitly registered relationship lookup columns, restricted to
    ``available_columns`` (the live schema).
    """
    wanted = []
    pk = TABLE_PRIMARY_KEYS.get(table)
    if pk:
        wanted.append(pk)
    time_column = TIME_COLUMNS.get(table)
    if time_column:
        wanted.append(time_column)
    wanted.extend(sorted(TABLE_FOREIGN_KEYS.get(table, ())))
    wanted.extend(TABLE_LOOKUP_COLUMNS.get(table, ()))
    available = set(available_columns)
    result = []
    for column in wanted:
        if column in available and column not in result:
            result.append(column)
    return result


def schema_columns(table):
    return set(TABLE_COLUMNS.get(table, ()))
