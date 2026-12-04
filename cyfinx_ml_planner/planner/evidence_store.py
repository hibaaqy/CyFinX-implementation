"""Read-only evidence retrieval over the CyFinX V3 operational tables.

Each of the 12 evidence actions is executed against the real CSV records.
Hard rules enforced here:

* Ground_Truth.csv is never loaded (it lives in data/evaluation_only/).
* Every query is bounded by the investigation anchor time
  (Case_created_timestamp): no record created after the case is returned.
* Nothing is invented: if a table holds no matching rows the result has
  execution_status="no_records" and returned_record_count=0, and the applied
  scope is recorded so an empty bounded result is not mistaken for proof of
  absence (lesson from FAA runs ALT0000002 / ALT0000003).
* Requested scope and applied scope are stored separately.
"""
from __future__ import annotations

from datetime import timedelta
from pathlib import Path
from typing import Any

import pandas as pd

from .actions import EVIDENCE_ACTIONS

OPERATIONAL_TABLES = {
    "Agent_Retailers": ("Agent_reg_date",),
    "Authentication_Logs": ("Event_timestamp",),
    "Beneficiaries": ("Beneficiary_added_time",),
    "Biometric_Logs": ("Event_Timestamp",),
    "Cases": ("Case_created_timestamp",),
    "Complaints": ("Complaint_timestamp",),
    "Customer_Device": ("First_seen", "Last_seen"),
    "Devices": ("Device_first_seen", "Device_last_seen"),
    "Fraud_Alerts": ("Alert_timestamp",),
    "KYC_records": ("KYC_Reg_Date", "KYC_last_updated_date", "DOB"),
    "Network_Sessions": ("Session_start", "Session_end"),
    "Transactions": ("Timestamp",),
    "customers": ("Reg_Date",),
}

FORBIDDEN_TABLES = {"Ground_Truth"}

# Default and follow-up scopes (documented in REPORT.md).
SCOPES = {
    "CHECK_AUTHENTICATION_LOGS": {"default": timedelta(hours=72), "extended_30d": timedelta(days=30)},
    "CHECK_NETWORK_SESSIONS": {"default": timedelta(hours=24), "extended_30d": timedelta(days=30)},
    "CHECK_BIOMETRIC_LOGS": {"default": timedelta(hours=72)},
    "CHECK_TRANSACTION_VELOCITY": {"default": timedelta(days=30), "baseline": timedelta(days=90)},
    "CHECK_RETAILER_ACTIVITY": {"default": timedelta(hours=24)},
    "CHECK_CUSTOMER_COMPLAINTS": {"default": timedelta(days=7)},
}
FOLLOWUP_SCOPE = {
    "CHECK_AUTHENTICATION_LOGS": "extended_30d",
    "CHECK_NETWORK_SESSIONS": "extended_30d",
}
NEW_DEVICE_WINDOW = timedelta(days=7)
NEW_BENEFICIARY_WINDOW = timedelta(days=7)
MAX_PAYLOAD_RECORDS = 25


def _ts(value) -> str | None:
    if value is None or (isinstance(value, float) and pd.isna(value)) or value is pd.NaT:
        return None
    if isinstance(value, pd.Timestamp):
        return value.strftime("%Y-%m-%d %H:%M:%S")
    return str(value)


def _clean(value):
    if isinstance(value, pd.Timestamp):
        return _ts(value)
    if value is None:
        return None
    try:
        if pd.isna(value):
            return None
    except (TypeError, ValueError):
        pass
    if hasattr(value, "item"):
        return value.item()
    return value


def _records(df: pd.DataFrame, limit: int = MAX_PAYLOAD_RECORDS) -> list[dict]:
    rows = df.head(limit).to_dict(orient="records")
    return [{k: _clean(v) for k, v in row.items()} for row in rows]


class EvidenceStore:
    """Executes evidence actions against the operational CSV tables."""

    def __init__(self, data_dir: str | Path):
        self.data_dir = Path(data_dir)
        self.tables: dict[str, pd.DataFrame] = {}
        for name, date_cols in OPERATIONAL_TABLES.items():
            path = self.data_dir / f"{name}.csv"
            if not path.exists():
                raise FileNotFoundError(f"Missing operational table: {path}")
            df = pd.read_csv(path, dtype=str, keep_default_na=False, na_values=[""])
            for col in date_cols:
                if col in df.columns:
                    df[col] = pd.to_datetime(df[col], errors="coerce")
            self.tables[name] = df
        # Ground truth must never be co-located with runtime tables.
        if (self.data_dir / "Ground_Truth.csv").exists():
            raise RuntimeError(
                "Ground_Truth.csv found in the runtime data directory; "
                "move it to data/evaluation_only/."
            )

        t = self.tables
        for col in ("Amount", "Sender_balance_before", "Sender_balance_after"):
            t["Transactions"][col] = pd.to_numeric(t["Transactions"][col], errors="coerce")
        for col in ("Attempt_count",):
            t["Authentication_Logs"][col] = pd.to_numeric(t["Authentication_Logs"][col], errors="coerce")
        for col in ("Attempt_count", "Failed_attempts"):
            t["Biometric_Logs"][col] = pd.to_numeric(t["Biometric_Logs"][col], errors="coerce")
        t["Fraud_Alerts"]["Criticality_score"] = pd.to_numeric(
            t["Fraud_Alerts"]["Criticality_score"], errors="coerce"
        )

        # Customer indexes for fast lookups.
        self._by_customer = {
            name: dict(tuple(t[name].groupby("Customer_ID")))
            for name in (
                "Transactions", "Authentication_Logs", "Network_Sessions",
                "Biometric_Logs", "Beneficiaries", "Customer_Device",
                "KYC_records", "Complaints", "Fraud_Alerts",
            )
        }
        self._tx_by_id = t["Transactions"].set_index("Transaction_ID", drop=False)
        self._session_by_id = t["Network_Sessions"].set_index("Session_ID", drop=False)
        self._tx_by_agent = dict(tuple(t["Transactions"].groupby("Agent_ID")))
        self._cd_by_device = dict(tuple(t["Customer_Device"].groupby("Device_ID")))
        self._sessions_by_ip = dict(tuple(t["Network_Sessions"].groupby("IP_address")))

    # ------------------------------------------------------------------ utils
    def _cust(self, table: str, customer_id: str | None) -> pd.DataFrame:
        if not customer_id:
            return self.tables[table].iloc[0:0]
        return self._by_customer[table].get(customer_id, self.tables[table].iloc[0:0])

    @staticmethod
    def anchor_of(state) -> pd.Timestamp:
        value = state.intake_data.get("case_created_timestamp")
        if not value:
            raise ValueError("State has no case_created_timestamp anchor")
        return pd.Timestamp(value)

    def flagged_transaction(self, state) -> dict | None:
        """The intake transaction row, only if it occurred before the anchor."""
        tx_id = state.transaction_id
        if not tx_id or tx_id not in self._tx_by_id.index:
            return None
        row = self._tx_by_id.loc[tx_id]
        if row["Timestamp"] > self.anchor_of(state):
            return None
        return row.to_dict()

    def _txn_device(self, tx: dict | None, anchor) -> str | None:
        if not tx or not isinstance(tx.get("Session_ID"), str):
            return None
        sid = tx["Session_ID"]
        if sid not in self._session_by_id.index:
            return None
        s = self._session_by_id.loc[sid]
        if s["Session_start"] > anchor:
            return None
        return s["Device_ID"]

    @staticmethod
    def _result(action, requested, applied, start, end, df_or_records, ids, summary, signals, findings):
        records = df_or_records if isinstance(df_or_records, list) else _records(df_or_records)
        count = summary.pop("_record_count", len(ids))
        out = {
            "action": action,
            "requested_scope": requested,
            "applied_scope": applied,
            "window_start": _ts(start),
            "window_end": _ts(end),
            "execution_status": "success" if count > 0 else "no_records",
            "returned_record_count": int(count),
            "source_record_ids": [str(i) for i in ids],
            "records": records,
            "signals": signals,
            "findings": findings,
        }
        out.update(summary)
        return out

    # ---------------------------------------------------------------- execute
    def execute(self, state, action: str, scope: str = "default") -> dict[str, Any]:
        if action not in EVIDENCE_ACTIONS:
            return {"action": action, "execution_status": "invalid_request",
                    "error": f"Unknown evidence action {action}",
                    "returned_record_count": 0, "source_record_ids": [], "records": []}
        handler = getattr(self, "_" + action.lower())
        return handler(state, scope)

    def followup_scope_for(self, action: str) -> str | None:
        return FOLLOWUP_SCOPE.get(action)

    # --------------------------------------------------------------- actions
    def _get_transaction_details(self, state, scope):
        anchor = self.anchor_of(state)
        tx = self.flagged_transaction(state)
        if tx is None:
            return self._result("GET_TRANSACTION_DETAILS", "flagged_transaction", "flagged_transaction",
                                None, anchor, [], [], {}, {}, ["Flagged transaction not found before anchor."])
        rec = {k: _clean(v) for k, v in tx.items()}
        minutes = (anchor - tx["Timestamp"]).total_seconds() / 60
        summary = dict(rec)
        summary.update({
            "minutes_before_case": round(minutes, 2),
            "has_beneficiary": int(bool(rec.get("Beneficiary_ID"))),
            "has_session": int(bool(rec.get("Session_ID"))),
        })
        signals = {
            "is_transfer": rec.get("Transaction_Type") == "transfer",
            "is_cash_out": rec.get("Transaction_Type") == "cash_out",
            "agent_channel": bool(rec.get("Agent_ID")),
            "has_beneficiary": bool(rec.get("Beneficiary_ID")),
            "has_session": bool(rec.get("Session_ID")),
        }
        findings = [
            f"{rec['Transaction_Type']} of {rec['Amount']} {rec.get('Currency') or ''} via {rec['Channel']} "
            f"at {rec['Timestamp']} ({minutes:.0f} min before case)."
        ]
        return self._result("GET_TRANSACTION_DETAILS", "flagged_transaction", "flagged_transaction",
                            tx["Timestamp"], anchor, [rec], [rec["Transaction_ID"]], summary, signals, findings)

    def _check_transaction_velocity(self, state, scope):
        anchor = self.anchor_of(state)
        tx = self.flagged_transaction(state)
        ref_time = tx["Timestamp"] if tx else anchor
        df = self._cust("Transactions", state.customer_id)
        df = df[df["Timestamp"] <= anchor]
        w30 = df[df["Timestamp"] > ref_time - SCOPES["CHECK_TRANSACTION_VELOCITY"]["default"]]
        w24 = df[(df["Timestamp"] > ref_time - timedelta(hours=24)) & (df["Timestamp"] <= ref_time)]
        base = df[(df["Timestamp"] > ref_time - SCOPES["CHECK_TRANSACTION_VELOCITY"]["baseline"])
                  & (df["Timestamp"] < ref_time)]
        if tx:
            base = base[base["Transaction_ID"] != tx["Transaction_ID"]]
        prior = df[df["Timestamp"] < ref_time].sort_values("Timestamp")
        gap_days = None
        if len(prior):
            gap_days = round((ref_time - prior["Timestamp"].iloc[-1]).total_seconds() / 86400, 2)
        ratio = None
        hist_max = None
        cash_in_same_agent = False
        if tx:
            same_type = base[base["Transaction_Type"] == tx["Transaction_Type"]]
            if len(same_type):
                hist_max = float(same_type["Amount"].max())
                if hist_max > 0:
                    ratio = round(float(tx["Amount"]) / hist_max, 3)
            if tx["Transaction_Type"] == "cash_out" and isinstance(tx.get("Agent_ID"), str):
                recent = prior[(prior["Timestamp"] >= ref_time - timedelta(hours=2))
                               & (prior["Transaction_Type"] == "cash_in")
                               & (prior["Agent_ID"] == tx["Agent_ID"])]
                cash_in_same_agent = len(recent) > 0
        summary = {
            "transaction_count": int(len(w30)),
            "total_amount": float(w30["Amount"].sum()),
            "velocity_24h_count": int(len(w24)),
            "historical_max_same_type_amount": hist_max,
            "amount_to_hist_max_ratio": ratio,
            "days_since_previous_transaction": gap_days,
            "cash_in_same_agent_before_cashout": int(cash_in_same_agent),
        }
        signals = {
            "amount_spike": ratio is not None and ratio >= 2.0,
            "no_history_baseline": hist_max is None,
            "dormant_before": gap_days is not None and gap_days >= 90,
            "cash_in_then_out_same_agent": cash_in_same_agent,
            "burst_24h": len(w24) >= 5,
        }
        findings = [f"{len(w30)} transactions in 30 days; 24h count {len(w24)}."]
        if ratio is not None:
            findings.append(f"Flagged amount is {ratio:.2f}x the 90-day max for this type.")
        if gap_days is not None and gap_days >= 90:
            findings.append(f"No prior activity for {gap_days:.0f} days before the flagged transaction.")
        if cash_in_same_agent:
            findings.append("Cash-in at the same agent within 2h before the cash-out.")
        ordered = w30.sort_values("Timestamp", ascending=False)
        return self._result("CHECK_TRANSACTION_VELOCITY", "30d_activity_90d_baseline", "30d_activity_90d_baseline",
                            ref_time - SCOPES["CHECK_TRANSACTION_VELOCITY"]["baseline"], anchor,
                            ordered, list(ordered["Transaction_ID"]), summary, signals, findings)

    def _check_device_history(self, state, scope):
        anchor = self.anchor_of(state)
        tx = self.flagged_transaction(state)
        links = self._cust("Customer_Device", state.customer_id)
        links = links[links["First_seen"] <= anchor]
        devices = self.tables["Devices"]
        merged = links.merge(devices, on="Device_ID", how="left")
        new_links = merged[merged["First_seen"] > anchor - NEW_DEVICE_WINDOW]
        txn_device = self._txn_device(tx, anchor)
        txn_device_age_h = None
        txn_device_known = None
        if txn_device:
            row = merged[merged["Device_ID"] == txn_device]
            txn_device_known = int(len(row) > 0)
            if len(row):
                ref = tx["Timestamp"]
                txn_device_age_h = round((ref - row["First_seen"].min()).total_seconds() / 3600, 2)
        shared = 0
        for dev in merged["Device_ID"].unique():
            others = self._cd_by_device.get(dev)
            if others is None:
                continue
            others = others[(others["First_seen"] <= anchor) & (others["Customer_ID"] != state.customer_id)]
            shared = max(shared, others["Customer_ID"].nunique())
        inactive = int(((merged["Link_status"] == "inactive") | (merged["Device_status"] == "inactive")).sum())
        summary = {
            "device_count": int(merged["Device_ID"].nunique()),
            "inactive_device_count": inactive,
            "new_device_detected": int(len(new_links) > 0),
            "txn_device_age_hours": txn_device_age_h,
            "txn_device_linked": txn_device_known,
            "device_shared_customer_count": int(shared),
        }
        signals = {
            "new_device": len(new_links) > 0,
            "txn_device_new": txn_device_age_h is not None and txn_device_age_h < 24 * 7,
            "shared_device": shared >= 1,
            "no_device_links": len(merged) == 0,
        }
        findings = [f"{summary['device_count']} device link(s) on record before the case."]
        if len(new_links):
            findings.append(f"{len(new_links)} device(s) first seen within 7 days before the case.")
        if txn_device_age_h is not None:
            findings.append(f"Transaction device first linked {txn_device_age_h:.1f}h before the transaction.")
        if shared:
            findings.append(f"Customer device is also linked to {shared} other customer(s).")
        ids = list(merged["Customer_Device_ID"]) + list(merged["Device_ID"])
        return self._result("CHECK_DEVICE_HISTORY", "all_history_to_anchor", "all_history_to_anchor",
                            None, anchor, merged.sort_values("First_seen", ascending=False), ids,
                            summary, signals, findings)

    def _check_authentication_logs(self, state, scope):
        anchor = self.anchor_of(state)
        span = SCOPES["CHECK_AUTHENTICATION_LOGS"].get(scope, SCOPES["CHECK_AUTHENTICATION_LOGS"]["default"])
        df = self._cust("Authentication_Logs", state.customer_id)
        df = df[(df["Event_timestamp"] <= anchor) & (df["Event_timestamp"] > anchor - span)]
        et = df["Event_type"]
        summary = {
            "auth_event_count": int(len(df)),
            "failed_authentication_events": int((df["Result"] == "failed").sum()),
            "authentication_attempt_count": int(df["Attempt_count"].fillna(0).sum()),
            "mpin_reset_events": int(et.isin(["MPIN_RESET", "MPIN_RECOVERY_VERIFICATION"]).sum()),
            "otp_reset_events": int((et == "OTP_RESET").sum()),
            "lockout_events": int((et == "MPIN_LOCKOUT").sum()),
            "device_binding_events": int((et == "DEVICE_BINDING_REQUEST").sum()),
            "reactivation_events": int(et.isin(["ACCOUNT_REACTIVATION_REQUEST",
                                                "ACCOUNT_REACTIVATION_VERIFICATION"]).sum()),
        }
        signals = {
            "failed_auth": summary["failed_authentication_events"] > 0,
            "credential_reset": summary["mpin_reset_events"] + summary["otp_reset_events"] > 0,
            "lockout": summary["lockout_events"] > 0,
            "device_binding": summary["device_binding_events"] > 0,
            "reactivation": summary["reactivation_events"] > 0,
            "empty_window": len(df) == 0,
        }
        findings = [f"{len(df)} authentication event(s) in {scope} window; "
                    f"{summary['failed_authentication_events']} failed."]
        for key, label in (("mpin_reset_events", "MPIN reset/recovery"), ("lockout_events", "MPIN lockout"),
                           ("device_binding_events", "device binding request"),
                           ("reactivation_events", "account reactivation")):
            if summary[key]:
                findings.append(f"{summary[key]} {label} event(s).")
        ordered = df.sort_values("Event_timestamp", ascending=False)
        return self._result("CHECK_AUTHENTICATION_LOGS", scope, scope, anchor - span, anchor,
                            ordered, list(ordered["Auth_event_ID"]), summary, signals, findings)

    def _check_beneficiary_history(self, state, scope):
        anchor = self.anchor_of(state)
        tx = self.flagged_transaction(state)
        df = self._cust("Beneficiaries", state.customer_id)
        df = df[df["Beneficiary_added_time"] <= anchor]
        new = df[df["Beneficiary_added_time"] > anchor - NEW_BENEFICIARY_WINDOW]
        txn_ben_age = None
        shared = 0
        if tx and isinstance(tx.get("Beneficiary_ID"), str):
            row = df[df["Beneficiary_ID"] == tx["Beneficiary_ID"]]
            if len(row):
                txn_ben_age = round((tx["Timestamp"] - row["Beneficiary_added_time"].iloc[0]).total_seconds() / 3600, 2)
                acct = row["Beneficiary_account"].iloc[0]
                allb = self.tables["Beneficiaries"]
                others = allb[(allb["Beneficiary_account"] == acct) & (allb["Customer_ID"] != state.customer_id)
                              & (allb["Beneficiary_added_time"] <= anchor)]
                shared = int(others["Customer_ID"].nunique())
        summary = {
            "beneficiary_count": int(len(df)),
            "new_beneficiary_detected": int(len(new) > 0),
            "txn_beneficiary_age_hours": txn_ben_age,
            "beneficiary_shared_customer_count": shared,
            "external_beneficiary_count": int((df["Beneficiary_type"] == "external").sum()),
        }
        signals = {
            "new_beneficiary": len(new) > 0,
            "txn_beneficiary_fresh": txn_ben_age is not None and txn_ben_age < 24,
            "shared_beneficiary": shared >= 1,
        }
        findings = [f"{len(df)} beneficiaries on record; {len(new)} added in the 7 days before the case."]
        if txn_ben_age is not None:
            findings.append(f"Recipient was added {txn_ben_age:.1f}h before the transaction.")
        if shared:
            findings.append(f"Recipient account is also a beneficiary of {shared} other customer(s).")
        ordered = df.sort_values("Beneficiary_added_time", ascending=False)
        return self._result("CHECK_BENEFICIARY_HISTORY", "all_history_to_anchor", "all_history_to_anchor",
                            None, anchor, ordered, list(ordered["Beneficiary_ID"]), summary, signals, findings)

    def _check_kyc_records(self, state, scope):
        anchor = self.anchor_of(state)
        df = self._cust("KYC_records", state.customer_id)
        df = df[(df["KYC_Reg_Date"] <= anchor) & (df["KYC_last_updated_date"] <= anchor)]
        latest = df.sort_values("KYC_last_updated_date").tail(1)
        inconsistent = int(len(df) > 1 and (df["CNIC"].nunique() > 1 or df["Guardian_Name"].nunique() > 1))
        summary = {
            "KYC_status": latest["KYC_status"].iloc[0] if len(latest) else None,
            "kyc_record_count": int(len(df)),
            "kyc_rejected_present": int((df["KYC_status"] == "rejected").any()),
            "kyc_identity_inconsistent": inconsistent,
        }
        signals = {
            "kyc_rejected": bool(summary["kyc_rejected_present"]),
            "identity_inconsistent": bool(inconsistent),
            "kyc_pending": summary["KYC_status"] == "pending",
        }
        findings = [f"{len(df)} KYC record(s); statuses: {', '.join(df['KYC_status'].astype(str))}."]
        if inconsistent:
            findings.append("KYC records disagree on CNIC or guardian name.")
        # Personal identifiers are kept in records for analyst display only;
        # they are never turned into model features.
        return self._result("CHECK_KYC_RECORDS", "all_history_to_anchor", "all_history_to_anchor",
                            None, anchor, df, list(df["KYC_ID"]), summary, signals, findings)

    def _check_biometric_logs(self, state, scope):
        anchor = self.anchor_of(state)
        tx = self.flagged_transaction(state)
        span = SCOPES["CHECK_BIOMETRIC_LOGS"]["default"]
        df = self._cust("Biometric_Logs", state.customer_id)
        df = df[(df["Event_Timestamp"] <= anchor) & (df["Event_Timestamp"] > anchor - span)]
        txn_bio = df.iloc[0:0]
        agent_mismatch = False
        if tx:
            txn_bio = df[df["Transaction_ID"] == tx["Transaction_ID"]]
            if isinstance(tx.get("Agent_ID"), str) and len(txn_bio):
                agent_mismatch = bool((txn_bio["Agent_ID"] != tx["Agent_ID"]).any())
        summary = {
            "biometric_event_count": int(len(df)),
            "biometric_failed_attempts": int(df["Failed_attempts"].fillna(0).sum()),
            "txn_biometric_event_count": int(len(txn_bio)),
            "txn_biometric_distinct_agents": int(txn_bio["Agent_ID"].nunique()),
            "txn_biometric_agent_mismatch": int(agent_mismatch),
        }
        signals = {
            "biometric_failures": summary["biometric_failed_attempts"] > 0,
            "multi_agent_verification": summary["txn_biometric_distinct_agents"] > 1 or agent_mismatch,
            "no_txn_biometric": len(txn_bio) == 0,
        }
        findings = [f"{len(df)} biometric event(s) in 72h; {summary['biometric_failed_attempts']} failed attempt(s)."]
        if signals["multi_agent_verification"]:
            findings.append("Biometric records for the flagged transaction are attributed to different agents.")
        ordered = df.sort_values("Event_Timestamp", ascending=False)
        return self._result("CHECK_BIOMETRIC_LOGS", "72h", "72h", anchor - span, anchor,
                            ordered, list(ordered["Biometric_event_ID"]), summary, signals, findings)

    def _check_network_sessions(self, state, scope):
        anchor = self.anchor_of(state)
        span = SCOPES["CHECK_NETWORK_SESSIONS"].get(scope, SCOPES["CHECK_NETWORK_SESSIONS"]["default"])
        df = self._cust("Network_Sessions", state.customer_id)
        df = df[(df["Session_start"] <= anchor) & (df["Session_start"] > anchor - span)]
        cust = self.tables["customers"]
        reg_city = cust.loc[cust["Customer_ID"] == state.customer_id, "City"]
        reg_city = reg_city.iloc[0] if len(reg_city) else None
        cities = set(df["City"].dropna())
        off_city = sorted(c for c in cities if reg_city and c != reg_city)
        ip_shared = 0
        for ip in df["IP_address"].dropna().unique():
            other = self._sessions_by_ip.get(ip)
            if other is None:
                continue
            other = other[(other["Session_start"] <= anchor) & (other["Session_start"] > anchor - span)
                          & (other["Customer_ID"] != state.customer_id)]
            ip_shared = max(ip_shared, other["Customer_ID"].nunique())
        summary = {
            "network_session_count": int(len(df)),
            "distinct_ip_count": int(df["IP_address"].nunique()),
            "distinct_city_count": int(len(cities)),
            "off_registered_city_sessions": int(df["City"].isin(off_city).sum()),
            "ip_shared_customer_count": int(ip_shared),
        }
        signals = {
            "empty_window": len(df) == 0,
            "off_city": len(off_city) > 0,
            "shared_ip": ip_shared >= 1,
        }
        findings = [f"{len(df)} session(s) in {scope} window from {summary['distinct_ip_count']} IP(s)."]
        if off_city:
            findings.append(f"Sessions from city other than registered city ({reg_city}): {', '.join(off_city)}.")
        if ip_shared:
            findings.append(f"Session IP also used by {ip_shared} other customer(s) in the window.")
        ordered = df.sort_values("Session_start", ascending=False)
        return self._result("CHECK_NETWORK_SESSIONS", scope, scope, anchor - span, anchor,
                            ordered, list(ordered["Session_ID"]), summary, signals, findings)

    def _check_customer_complaints(self, state, scope):
        anchor = self.anchor_of(state)
        tx = self.flagged_transaction(state)
        own = self._cust("Complaints", state.customer_id)
        own = own[own["Complaint_timestamp"] <= anchor]
        intake_cmp = state.intake_data.get("complaint_id")
        prior_own = own[own["Complaint_ID"] != intake_cmp]
        related = self.tables["Complaints"].iloc[0:0]
        if tx and isinstance(tx.get("Agent_ID"), str):
            allc = self.tables["Complaints"]
            span = SCOPES["CHECK_CUSTOMER_COMPLAINTS"]["default"]
            win = allc[(allc["Complaint_timestamp"] <= anchor) & (allc["Complaint_timestamp"] > anchor - span)
                       & (allc["Customer_ID"] != state.customer_id) & allc["Transaction_ID"].notna()]
            agent_tx = self._tx_by_agent.get(tx["Agent_ID"])
            if agent_tx is not None:
                related = win[win["Transaction_ID"].isin(set(agent_tx["Transaction_ID"]))]
        both = pd.concat([prior_own, related])
        summary = {
            "complaint_count": int(len(prior_own)),
            "retailer_related_complaint_count": int(related["Customer_ID"].nunique()),
            "_record_count": int(len(both)),
        }
        signals = {
            "prior_complaints": len(prior_own) > 0,
            "other_customers_same_agent": summary["retailer_related_complaint_count"] > 0,
        }
        findings = [f"{len(prior_own)} prior complaint(s) by this customer."]
        if len(related):
            findings.append(f"{summary['retailer_related_complaint_count']} other customer(s) complained about "
                            "transactions at the same agent in the last 7 days.")
        return self._result("CHECK_CUSTOMER_COMPLAINTS", "customer_history_plus_agent_7d",
                            "customer_history_plus_agent_7d", None, anchor, both, list(both["Complaint_ID"]),
                            summary, signals, findings)

    def _check_fraud_alerts(self, state, scope):
        anchor = self.anchor_of(state)
        df = self._cust("Fraud_Alerts", state.customer_id)
        df = df[(df["Alert_timestamp"] <= anchor) & (df["Alert_ID"] != state.intake_data.get("alert_id"))]
        summary = {
            "alert_count": int(len(df)),
            "maximum_alert_criticality": float(df["Criticality_score"].max()) if len(df) else None,
        }
        signals = {"prior_alerts": len(df) > 0}
        findings = [f"{len(df)} other alert(s) for this customer before the case."]
        return self._result("CHECK_FRAUD_ALERTS", "customer_history_to_anchor", "customer_history_to_anchor",
                            None, anchor, df, list(df["Alert_ID"]), summary, signals, findings)

    def _check_retailer_activity(self, state, scope):
        anchor = self.anchor_of(state)
        txd = state.evidence.get("GET_TRANSACTION_DETAILS", {})
        agent_id = txd.get("Agent_ID") if isinstance(txd, dict) else None
        if not agent_id:
            return {"action": "CHECK_RETAILER_ACTIVITY", "execution_status": "invalid_request",
                    "error": "No Agent_ID known", "returned_record_count": 0,
                    "source_record_ids": [], "records": [], "signals": {}, "findings": []}
        ag = self.tables["Agent_Retailers"]
        agent = ag[ag["Agent_ID"] == agent_id]
        span = SCOPES["CHECK_RETAILER_ACTIVITY"]["default"]
        atx = self._tx_by_agent.get(agent_id, self.tables["Transactions"].iloc[0:0])
        win = atx[(atx["Timestamp"] <= anchor) & (atx["Timestamp"] > anchor - span)]
        co = win[win["Transaction_Type"] == "cash_out"]
        bio = self.tables["Biometric_Logs"]
        bio = bio[(bio["Agent_ID"] == agent_id) & (bio["Event_Timestamp"] <= anchor)
                  & (bio["Event_Timestamp"] > anchor - span)]
        summary = {
            "Agent_status": agent["Agent_status"].iloc[0] if len(agent) else None,
            "Agent_type": agent["Agent_type"].iloc[0] if len(agent) else None,
            "retailer_cashout_count_24h": int(len(co)),
            "retailer_distinct_customers_24h": int(co["Customer_ID"].nunique()),
            "retailer_biometric_retry_count_24h": int((bio["Failed_attempts"].fillna(0) > 0).sum()),
            "_record_count": int(len(agent) + len(co)),
        }
        signals = {
            "cashout_cluster": len(co) >= 3 and co["Customer_ID"].nunique() >= 2,
            "agent_inactive": summary["Agent_status"] == "inactive",
        }
        findings = [f"Agent {agent_id} ({summary['Agent_type']}, {summary['Agent_status']}): "
                    f"{len(co)} cash-out(s) from {summary['retailer_distinct_customers_24h']} customer(s) in 24h."]
        recs = _records(agent) + _records(co.sort_values("Timestamp", ascending=False))
        ids = list(agent["Agent_ID"]) + list(co["Transaction_ID"])
        return self._result("CHECK_RETAILER_ACTIVITY", "agent_24h", "agent_24h", anchor - span, anchor,
                            recs, ids, summary, signals, findings)

    def _check_customer_profile(self, state, scope):
        anchor = self.anchor_of(state)
        cust = self.tables["customers"]
        row = cust[(cust["Customer_ID"] == state.customer_id) & (cust["Reg_Date"] <= anchor)]
        if not len(row):
            return self._result("CHECK_CUSTOMER_PROFILE", "profile", "profile", None, anchor, [], [], {}, {},
                                ["Customer profile not found."])
        r = row.iloc[0]
        summary = {
            "Acc_Status": r["Acc_Status"],
            "Customer_segment": r["Customer_segment"],
            "account_age_days": round((anchor - r["Reg_Date"]).total_seconds() / 86400, 1),
        }
        signals = {
            "low_activity_segment": r["Customer_segment"] == "LOW_ACTIVITY",
            "account_not_active": r["Acc_Status"] != "active",
        }
        findings = [f"Account {r['Acc_Status']}, segment {r['Customer_segment']}, "
                    f"age {summary['account_age_days']:.0f} days."]
        return self._result("CHECK_CUSTOMER_PROFILE", "profile", "profile", None, anchor, row,
                            [r["Customer_ID"]], summary, signals, findings)
