"""Bridge between the CyFinX ML planner and the project's FAA (faa-implementation branch).

The planner keeps its OWN structured "shadow" state of the case, built by
running the matching planner action on the same operational data (time-capped
at Case_created_timestamp).  It never parses the FAA's free-text LLM output.

Modes
-----
off                The original FAA (no patch).
advise             Planning prompt receives the planner's top-3 actions; the LLM still
                   chooses the lead and decides when to stop.
replace            The planner chooses each step's action; the plan (tables + exact
                   columns) is built from it, so the Planning LLM call disappears.
                   The LLM still writes the query code and the Analysis.  The planner
                   decides when to stop (report vs human review), under the compliance
                   floor.  A failed Information-Gathering step is recorded as failed
                   evidence (one retry allowed) instead of crashing the case.
replace_retrieval  As `replace`, but evidence is retrieved deterministically by the
                   planner's evidence store (same tables, same time cap), so the code
                   generation LLM call disappears as well.  The LLM does Analysis,
                   the RGA report and the Detective decision.

Usage (FAA notebook):
    bridge = FAAPlannerBridge(planner, store, intake, mode="replace")
    bridge.install(FraudAnalystAssistant)
    ... run_investigation(...) ...
    bridge.uninstall(FraudAnalystAssistant)
"""
from __future__ import annotations

import copy
import time

from .actions import EVIDENCE_ACTIONS, WORKFLOW_ACTIONS
from .compliance import policy_mask
from .investigation import InvestigationSession

MODES = ("off", "advise", "replace", "replace_retrieval")

ACTION_TABLES = {
    "GET_TRANSACTION_DETAILS": ["Transactions"],
    "CHECK_TRANSACTION_VELOCITY": ["Transactions"],
    "CHECK_DEVICE_HISTORY": ["Customer_Device", "Devices"],
    "CHECK_AUTHENTICATION_LOGS": ["Authentication_Logs"],
    "CHECK_BENEFICIARY_HISTORY": ["Beneficiaries"],
    "CHECK_KYC_RECORDS": ["KYC_records"],
    "CHECK_BIOMETRIC_LOGS": ["Biometric_Logs"],
    "CHECK_NETWORK_SESSIONS": ["Network_Sessions"],
    "CHECK_CUSTOMER_COMPLAINTS": ["Complaints", "Transactions"],
    "CHECK_FRAUD_ALERTS": ["Fraud_Alerts"],
    "CHECK_RETAILER_ACTIVITY": ["Agent_Retailers", "Transactions", "Biometric_Logs"],
    "CHECK_CUSTOMER_PROFILE": ["customers"],
}

TABLE_ACTION = {
    "Customer_Device": "CHECK_DEVICE_HISTORY", "Devices": "CHECK_DEVICE_HISTORY",
    "Authentication_Logs": "CHECK_AUTHENTICATION_LOGS", "Beneficiaries": "CHECK_BENEFICIARY_HISTORY",
    "KYC_records": "CHECK_KYC_RECORDS", "Biometric_Logs": "CHECK_BIOMETRIC_LOGS",
    "Network_Sessions": "CHECK_NETWORK_SESSIONS", "Complaints": "CHECK_CUSTOMER_COMPLAINTS",
    "Fraud_Alerts": "CHECK_FRAUD_ALERTS", "Agent_Retailers": "CHECK_RETAILER_ACTIVITY",
    "customers": "CHECK_CUSTOMER_PROFILE",
    # "Transactions" handled specially (details if not yet known, else velocity)
}

DESCRIPTIONS = {
    "GET_TRANSACTION_DETAILS": "Retrieve the full record of the flagged transaction {txn}.",
    "CHECK_TRANSACTION_VELOCITY": ("Review customer {cust}'s transactions in the 30 days before the flagged "
                                   "transaction {txn}: count in the last 24 hours, total amount, gap since the "
                                   "previous transaction, and the flagged amount compared with the 90-day maximum "
                                   "for the same transaction type."),
    "CHECK_DEVICE_HISTORY": ("Review every device linked to customer {cust} up to the case time: first-seen time, "
                             "link and device status, how long before the transaction the transaction's device was "
                             "first linked, and whether the customer's devices are linked to other customers."),
    "CHECK_AUTHENTICATION_LOGS": ("Review authentication events of customer {cust} in the {auth_window} before the "
                                  "case: logins, failed attempts, MPIN/OTP resets and recovery, lockouts, device "
                                  "binding and account reactivation events."),
    "CHECK_BENEFICIARY_HISTORY": ("Review the beneficiaries of customer {cust} up to the case time: when the "
                                  "recipient of transaction {txn} was added, beneficiaries added in the last 7 days, "
                                  "and whether the recipient account is also a beneficiary of other customers."),
    "CHECK_KYC_RECORDS": ("Review the KYC records of customer {cust}: status, registration and update dates, and "
                          "whether identity fields (CNIC, guardian name) are consistent across records."),
    "CHECK_BIOMETRIC_LOGS": ("Review biometric verification events of customer {cust} in the 72 hours before the "
                             "case, especially events for transaction {txn}: result, failed attempts and which "
                             "agent recorded each event."),
    "CHECK_NETWORK_SESSIONS": ("Review network sessions of customer {cust} in the {net_window} before the case: "
                               "IP addresses, cities compared with the customer's registered city, and IPs also "
                               "used by other customers."),
    "CHECK_CUSTOMER_COMPLAINTS": ("Review prior complaints by customer {cust}, and complaints by other customers "
                                  "about transactions at the same agent in the 7 days before the case."),
    "CHECK_FRAUD_ALERTS": "Review other fraud alerts raised for customer {cust} before this case.",
    "CHECK_RETAILER_ACTIVITY": ("Review agent/retailer {agent} of transaction {txn}: status and type, and its "
                                "cash-out activity (number of cash-outs and distinct customers) and biometric "
                                "retries in the 24 hours before the case."),
    "CHECK_CUSTOMER_PROFILE": "Review the profile of customer {cust}: account status, segment and account age.",
}


class FAAPlannerBridge:
    def __init__(self, planner, store, intake, mode="replace", log=print):
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}")
        self.planner, self.store, self.intake, self.mode, self.log = planner, store, intake, mode, log
        self._alert_to_case = {r["Alert_ID"]: r["Case_ID"] for r in intake.cases if r.get("Alert_ID")}
        self._originals = {}
        self._reset()

    # ------------------------------------------------------------------ state
    def _reset(self):
        self.session = None
        self.current_action = None
        self.trace = {"mode": self.mode, "case_id": None, "decisions": [], "shadow_queries": [],
                      "terminal": None, "llm_stop_overridden": 0, "llm_continue_overridden": 0,
                      "advice_followed": [], "gathering_failures": 0}

    def start_case(self, alert_id):
        self._reset()
        case_id = self._alert_to_case.get(alert_id)
        if case_id is None:
            raise ValueError(f"No case found for alert {alert_id}")
        state = self.intake.load(case_id)
        self.session = InvestigationSession(self.store, state)
        self.trace["case_id"] = case_id
        # The FAA loads the alert's transaction before step 1 (_load_case), so the
        # planner starts from the same knowledge.
        if state.transaction_id:
            self._shadow_execute("GET_TRANSACTION_DETAILS", origin="faa_case_loading")

    def _shadow_execute(self, action, origin, simulate_failure=None):
        mask = policy_mask(self.session.state)
        if not mask.get(action):
            self.trace["shadow_queries"].append({"action": action, "origin": origin, "skipped": "not eligible"})
            return None
        res = self.session.execute(action, simulate_failure=simulate_failure)
        self.trace["shadow_queries"].append({
            "action": action, "origin": origin, "status": res.get("execution_status"),
            "records": res.get("returned_record_count"), "scope": res.get("applied_scope")})
        return res

    def _recommend(self, step_number, phase):
        t0 = time.perf_counter()
        rec = self.planner.recommend(self.session.state)
        rec_ms = (time.perf_counter() - t0) * 1000
        top = [(r["action_id"], round(r["score"], 4)) for r in rec.get("ranked_actions", [])[:3]]
        self.trace["decisions"].append({"step": step_number, "phase": phase,
                                        "recommended": rec["recommended_action"], "top3": top,
                                        "selection_type": rec["selection_type"], "latency_ms": round(rec_ms, 2)})
        return rec

    def describe(self, action):
        st = self.session.state
        tx = st.evidence.get("GET_TRANSACTION_DETAILS") or {}
        followup = action in st.completed_actions        # an eligible repeat = wider-scope follow-up
        text = DESCRIPTIONS[action].format(
            cust=st.customer_id, txn=st.transaction_id, agent=tx.get("Agent_ID") or "(none)",
            auth_window="30 days" if followup and action == "CHECK_AUTHENTICATION_LOGS" else "72 hours",
            net_window="30 days" if followup and action == "CHECK_NETWORK_SESSIONS" else "24 hours")
        return f"[{action}{' - wider-scope follow-up' if followup else ''}] {text}"

    def _evidence_action(self, rec):
        if rec["recommended_action"] in EVIDENCE_ACTIONS:
            return rec["recommended_action"]
        for r in rec.get("ranked_actions", []):
            if r["action_id"] in EVIDENCE_ACTIONS:
                return r["action_id"]
        return None

    def build_plan(self, action, rec, schemas):
        tables = [t for t in ACTION_TABLES[action] if t in schemas]
        top = ", ".join(f"{a} ({s:.2f})" for a, s in
                        [(r["action_id"], r["score"]) for r in rec.get("ranked_actions", [])[:3]])
        return {
            "selected_lead": self.describe(action),
            "reason": f"Selected by the CyFinX ML planner ({self.planner.model_version}). Top-ranked actions: {top}.",
            "tables_to_inspect": tables,
            "columns_to_retrieve": {t: [c["name"] for c in schemas[t].get("columns", [])] for t in tables},
            "expected_insight": f"Evidence for the planner action {action}.",
            "ml_planner_action": action,
        }

    def case_extras(self):
        d = self.trace
        lat = [x["latency_ms"] for x in d["decisions"]]
        followed = d["advice_followed"]
        # each step's action once (the stop check and the next Planning see the same state)
        actions = [x["recommended"] for x in d["decisions"] if x["phase"] == "planning"]
        if d["terminal"]:
            actions.append(d["terminal"])
        return {
            "planner_mode": self.mode,
            "planner_decisions": len(d["decisions"]),
            "planner_terminal": d["terminal"],
            "planner_llm_stop_overridden": d["llm_stop_overridden"],
            "planner_llm_continue_overridden": d["llm_continue_overridden"],
            "planner_advice_followed_rate": round(sum(followed) / len(followed), 3) if followed else None,
            "planner_gathering_failures": d["gathering_failures"],
            "planner_shadow_queries": sum(1 for q in d["shadow_queries"] if "skipped" not in q),
            "planner_latency_ms_mean": round(sum(lat) / len(lat), 2) if lat else None,
            "planner_actions": actions,
        }

    # ------------------------------------------------------------- patching
    def install(self, faa_class):
        self.uninstall(faa_class)
        if self.mode == "off":
            return
        bridge = self
        for name in ("investigate", "_planning_phase", "_information_gathering_phase", "_analysis_phase"):
            self._originals[name] = getattr(faa_class, name)
        o = self._originals

        def investigate(faa, alert_id, max_steps=12):
            bridge.start_case(alert_id)
            result = o["investigate"](faa, alert_id, max_steps)
            if isinstance(result, dict):
                result["ml_planner"] = copy.deepcopy(bridge.trace)
            return result

        def _planning_phase(faa, case_context, schemas, previous_steps, step_number):
            rec = bridge._recommend(step_number, "planning")
            if bridge.mode == "advise":
                advice = {
                    "recommended_next_action": rec["recommended_action"],
                    "description": (bridge.describe(rec["recommended_action"])
                                    if rec["recommended_action"] in EVIDENCE_ACTIONS else rec["recommended_action"]),
                    "top3": [r["action_id"] for r in rec.get("ranked_actions", [])[:3]],
                    "note": ("Advisory ranking from the CyFinX ML planner (trained on resolved cases). "
                             "Prefer it unless the evidence clearly justifies another lead."),
                }
                plan = o["_planning_phase"](faa, {**case_context, "ml_planner_advice": advice},
                                            schemas, previous_steps, step_number)
                chosen = bridge._actions_for_tables(plan.get("tables_to_inspect") or [])
                bridge.trace["advice_followed"].append(int(rec["recommended_action"] in chosen))
                return plan
            action = bridge._evidence_action(rec)
            if action is None:
                raise RuntimeError("ML planner has no eligible evidence action.")
            bridge.current_action = action
            plan = bridge.build_plan(action, rec, schemas)
            faa._validate_plan(plan, schemas)
            return plan

        def _information_gathering_phase(faa, case_context, schemas, previous_steps, plan, step_number):
            if bridge.mode == "advise":
                gathering = o["_information_gathering_phase"](faa, case_context, schemas, previous_steps,
                                                              plan, step_number)
                for action in bridge._actions_for_tables(plan.get("tables_to_inspect") or []):
                    bridge._shadow_execute(action, origin="faa_llm_plan")
                return gathering
            action = bridge.current_action
            if bridge.mode == "replace_retrieval":
                t0 = time.perf_counter()
                description = bridge.describe(action)
                res = bridge._shadow_execute(action, origin="planner_retrieval") or {}
                evidence = {k: v for k, v in res.items() if k not in ("signals", "new_record_ids")}
                evidence["records"] = (res.get("records") or [])[:25]
                evidence["description"] = description
                return {"evidence_results": evidence, "stdout": "", "chart_path": None, "generated_code": None,
                        "execution_seconds": round(time.perf_counter() - t0, 3), "code_generation_attempts": 0}
            try:
                gathering = o["_information_gathering_phase"](faa, case_context, schemas, previous_steps,
                                                              plan, step_number)
                bridge._shadow_execute(action, origin="faa_llm_code")
                return gathering
            except Exception as error:      # failed code is failed evidence, not the end of the case
                bridge.trace["gathering_failures"] += 1
                bridge._shadow_execute(action, origin="faa_llm_code_failed",
                                       simulate_failure="faa_information_gathering_failure")
                # The FAA already retried the code internally (code_retries), so that
                # counts as the one permitted retry: mark the action as unavailable.
                if action in bridge.session.state.retry_available:
                    bridge._shadow_execute(action, origin="faa_llm_code_failed_retries_exhausted",
                                           simulate_failure="faa_information_gathering_failure")
                return {"evidence_results": {"error": f"Information-Gathering failed: {type(error).__name__}: "
                                                      f"{str(error)[:500]}",
                                             "note": "No evidence was retrieved in this step."},
                        "stdout": "", "chart_path": None, "generated_code": None, "execution_seconds": 0.0,
                        "code_generation_attempts": faa.code_retries + 1}

        def _analysis_phase(faa, case_context, previous_steps, plan, gathering, vision_analysis, step_number):
            if bridge.mode == "advise":
                return o["_analysis_phase"](faa, case_context, previous_steps, plan, gathering,
                                            vision_analysis, step_number)
            try:
                analysis = o["_analysis_phase"](faa, case_context, previous_steps, plan, gathering,
                                                vision_analysis, step_number)
            except ValueError as error:      # invalid decision fields; the planner decides anyway
                analysis = {"integrated_assessment": f"(LLM analysis output was invalid: {error})",
                            "new_findings": [], "unresolved_questions": [],
                            "investigation_decision": None, "decision_reason": None,
                            "next_investigative_lead": None}
            llm_decision = analysis.get("investigation_decision")
            rec = bridge._recommend(step_number, "stop_decision")
            action = rec["recommended_action"]
            analysis["llm_original_decision"] = llm_decision
            analysis["llm_original_reason"] = analysis.get("decision_reason")
            if action in WORKFLOW_ACTIONS:
                bridge.trace["terminal"] = action
                if llm_decision == "continue":
                    bridge.trace["llm_continue_overridden"] += 1
                analysis["investigation_decision"] = "stop"
                analysis["next_investigative_lead"] = None
                analysis["decision_reason"] = (
                    f"ML planner: {action} ("
                    + ("evidence sufficient for a report" if action == "RECOMMEND_REPORT_GENERATION"
                       else "case requires human review")
                    + f"). LLM analysis had decided: {llm_decision}.")
            else:
                if llm_decision == "stop":
                    bridge.trace["llm_stop_overridden"] += 1
                analysis["investigation_decision"] = "continue"
                analysis["next_investigative_lead"] = bridge.describe(action)
                analysis["decision_reason"] = (
                    f"ML planner: continue with {action} (mandatory evidence or a more informative check "
                    f"remains). LLM analysis had decided: {llm_decision}.")
            return analysis

        faa_class.investigate = investigate
        faa_class._planning_phase = _planning_phase
        faa_class._information_gathering_phase = _information_gathering_phase
        faa_class._analysis_phase = _analysis_phase

    def uninstall(self, faa_class):
        for name, fn in self._originals.items():
            setattr(faa_class, name, fn)
        self._originals = {}

    # ----------------------------------------------------------- helpers
    def _actions_for_tables(self, tables):
        st = self.session.state
        actions = []
        for t in tables:
            if t == "Transactions":
                a = ("CHECK_TRANSACTION_VELOCITY" if "GET_TRANSACTION_DETAILS" in st.completed_actions
                     else "GET_TRANSACTION_DETAILS")
            else:
                a = TABLE_ACTION.get(t)
            if a and a not in actions:
                actions.append(a)
        return actions
