"""CyFinX ML Investigation Planner - standalone demonstration.

Run:  python -m streamlit run app/streamlit_app.py
No LLM / paid API is used.  Recommendations come from the saved ML models;
evidence is retrieved from the operational CSV tables (the FAA's data source).
"""
from __future__ import annotations

import copy
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import joblib  # noqa: E402
import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

from planner import ml_pipeline as mp  # noqa: E402
from planner import reference_policy as policy  # noqa: E402
from planner.actions import EVIDENCE_ACTIONS, WORKFLOW_ACTIONS  # noqa: E402
from planner.case_loader import IntakeIndex  # noqa: E402
from planner.compliance import compliance_status, policy_mask  # noqa: E402
from planner.evidence_store import EvidenceStore  # noqa: E402
from planner.investigation import InvestigationSession  # noqa: E402
from planner.ml_planner import MLPlanner, load_bundle  # noqa: E402
from planner.outcomes import concluded_case_record  # noqa: E402

MODEL_FILES = {"Logistic Regression": "logistic_regression", "Random Forest": "random_forest",
               "XGBoost": "xgboost", "LightGBM": "lightgbm"}
FAMILIES = {
    "Outcome-driven hybrid (v2, recommended)": ROOT / "models" / "outcome",
    "Rule-imitation (v1 baseline)": ROOT / "models",
}
REPORTS = {
    "Outcome-driven hybrid (v2, recommended)": ROOT / "reports" / "outcome" / "evaluation_report.json",
    "Rule-imitation (v1 baseline)": ROOT / "reports" / "evaluation_report.json",
}
CONCLUDED = ROOT / "data" / "concluded_cases" / "concluded_cases.jsonl"

st.set_page_config(page_title="CyFinX ML Investigation Planner", layout="wide")


@st.cache_resource
def resources():
    store = EvidenceStore(ROOT / "data" / "raw")
    intake = IntakeIndex(ROOT / "data" / "raw")
    planners, configs = {}, {}
    for fam, d in FAMILIES.items():
        if not (d / "model_config.json").exists():
            continue
        configs[fam] = json.loads((d / "model_config.json").read_text())
        planners[fam] = {}
        for label, fname in MODEL_FILES.items():
            b = load_bundle(d / f"{fname}.joblib")
            if b.get("fast_encoder") is None:
                mp.attach_fast_encoder(b)
            planners[fam][label] = MLPlanner(b)
    split = json.loads((ROOT / "data" / "splits" / "split_manifest.json").read_text())
    ev_path = ROOT / "models" / "outcome" / "offline_evaluators.joblib"
    evaluators = joblib.load(ev_path) if ev_path.exists() else None
    return store, intake, planners, configs, split, evaluators


def load_report(path):
    return json.loads(Path(path).read_text()) if Path(path).exists() else None


store, intake, planners, configs, split, evaluators = resources()
partition_of = {c: "train" for c in split["train_case_ids"]}
partition_of.update({c: "validation" for c in split["validation_case_ids"]})
partition_of.update({c: "test" for c in split["test_case_ids"]})

# ------------------------------------------------------------------ sidebar
st.sidebar.title("CyFinX ML Planner")
family = st.sidebar.radio("Planner family", list(planners))
cfg = configs[family]
final_label = next(k for k, v in MODEL_FILES.items() if v == cfg["selected_model"])
model_label = st.sidebar.selectbox(
    "Model", list(MODEL_FILES), index=list(MODEL_FILES).index(final_label),
    format_func=lambda m: f"{m} (selected final model)" if m == final_label else m)
part_filter = st.sidebar.radio("Cases", ["Held-out test cases", "Validation cases", "Training cases", "All cases"])
pmap = {"Held-out test cases": "test", "Validation cases": "validation", "Training cases": "train"}
case_ids = [c for c in intake.case_ids() if part_filter == "All cases" or partition_of[c] == pmap[part_filter]]
case_id = st.sidebar.selectbox("Investigation case", case_ids)

st.sidebar.markdown("**Simulate a tool failure** (demonstrates retry / escalation)")
fail_action = st.sidebar.selectbox("Failing evidence action", ["(none)"] + EVIDENCE_ACTIONS)
fail_kind = st.sidebar.radio("Failure type", ["transient", "persistent"], horizontal=True)
show_eval = st.sidebar.checkbox("Show offline evaluation view", value=False,
                                help="Evaluation-only stand-in for the FAA decision stage. Not part of the planner.")

key = (case_id, fail_action, fail_kind)
if "sessions" not in st.session_state:
    st.session_state.sessions = {}
if st.sidebar.button("Reset this investigation") or key not in st.session_state.sessions:
    plan = {} if fail_action == "(none)" else {fail_action: fail_kind}
    st.session_state.sessions[key] = {"session": InvestigationSession(store, intake.load(case_id), failure_plan=plan),
                                      "log": [], "last_rec": None, "last_result": None}
S = st.session_state.sessions[key]
session: InvestigationSession = S["session"]
state = session.state
planner = planners[family][model_label]


def rule_policy_steps(cid, plan):
    st_ = intake.load(cid)
    s_ = InvestigationSession(store, st_, failure_plan=plan)
    for _ in range(16):
        a = policy.select_action(st_, policy_mask(st_))["action"]
        s_.execute(a)
        if a in WORKFLOW_ACTIONS:
            return len(st_.query_log), a
    return len(st_.query_log), None


tab_inv, tab_perf, tab_about = st.tabs(["Investigation", "Model performance", "Method & provenance"])

# ------------------------------------------------------------------ investigation
with tab_inv:
    c1, c2, c3 = st.columns([1.2, 1, 1])
    with c1:
        st.subheader(f"{case_id} · {partition_of[case_id]} partition")
        st.markdown("**Intake (available at case creation)**")
        st.json(state.intake_data, expanded=False)
    with c2:
        st.markdown("**Investigation status**")
        st.metric("Status", state.status)
        st.metric("Evidence queries executed", len(state.query_log))
        if state.open_questions:
            st.caption("Open questions: " + "; ".join(policy.QUESTIONS[q][0] for q in state.open_questions[:4]))
    with c3:
        comp = compliance_status(state)
        st.markdown("**Compliance floor**")
        for g in comp["mandatory_groups"]:
            done = bool(set(g) & set(state.completed_actions))
            unsat = g in comp["unsatisfiable_groups"]
            icon = "✅" if done else ("⛔" if unsat else "⬜")
            st.write(f"{icon} {' or '.join(a.replace('CHECK_', '').replace('GET_', '') for a in g)}")
        if comp["escalation_flags"]:
            st.error("Mandatory escalation: " + ", ".join(comp["escalation_flags"]))
        st.caption("Report allowed" if comp["report_allowed"] else "Report generation blocked until requirements are met")

    active = state.status not in ("completed", "awaiting_human_review", "closed")
    st.divider()
    b1, b2, b3 = st.columns([1, 1, 1])
    if b1.button("Run ML Planner", type="primary", disabled=not active):
        S["last_rec"] = planner.recommend(state)
    if b3.button("Auto-run to completion", disabled=not active):
        for _ in range(16):
            rec = planner.recommend(state)
            a = rec["recommended_action"]
            if a is None:
                break
            res = session.execute(a)
            S["log"].append({"step": len(S["log"]) + 1, "action": a, "selection": rec["selection_type"],
                             "latency_ms": rec.get("latency_ms"), "status": res.get("execution_status"),
                             "records": res.get("returned_record_count")})
            S["last_result"] = (a, res)
            if a in WORKFLOW_ACTIONS:
                break
        S["last_rec"] = None
        st.rerun()

    rec = S["last_rec"]
    if rec and active:
        badge = "🤖 Trained model" if rec["selection_type"] == "model" else "🛡️ Safety fallback"
        st.markdown(f"### Recommended next action: `{rec['recommended_action']}`")
        st.markdown(f"**Source:** {badge} · `{rec['model_version']}` · latency {rec['latency_ms']} ms")
        if rec["selection_type"] != "model":
            st.warning(rec.get("reason"))
        if rec.get("raw_top_was_masked"):
            st.caption(f"Raw model top choice `{rec['raw_model_top_action']}` was masked (ineligible or compliance).")
        rk = pd.DataFrame(rec["ranked_actions"])[["action_id", "score"]]
        rk["score"] = rk["score"].round(4)
        st.dataframe(rk, hide_index=True, use_container_width=True)
        with st.expander("Masked actions and reasons"):
            st.json(rec["masked_actions"])

    if active:
        eligible = [a for a, ok in policy_mask(state).items() if ok]
        default = eligible.index(rec["recommended_action"]) if rec and rec["recommended_action"] in eligible else 0
        chosen = b2.selectbox("Action to execute", eligible, index=default, label_visibility="collapsed")
        if b2.button("Execute selected action"):
            res = session.execute(chosen)
            S["log"].append({"step": len(S["log"]) + 1, "action": chosen,
                             "selection": ("followed recommendation" if rec and chosen == rec["recommended_action"]
                                           else "analyst override"),
                             "latency_ms": rec.get("latency_ms") if rec else None,
                             "status": res.get("execution_status"), "records": res.get("returned_record_count")})
            S["last_result"] = (chosen, res)
            S["last_rec"] = None
            st.rerun()
    else:
        if state.status == "awaiting_human_review":
            st.error("Investigation stopped: **human review recommended**. The planner never issues a fraud verdict.")
        else:
            st.success("Investigation stopped: **evidence sufficient for report generation** (FAA writes the report). "
                       "The planner never issues a fraud verdict.")
        plan = {} if fail_action == "(none)" else {fail_action: fail_kind}
        rsteps, rterm = rule_policy_steps(case_id, plan)
        m1, m2 = st.columns(2)
        m1.metric("Evidence queries - this planner", len(state.query_log))
        m2.metric("Evidence queries - rule policy v1", rsteps,
                  delta=f"{len(state.query_log) - rsteps:+d} vs rule", delta_color="inverse")
        if st.button("Export concluded-case record (PFIM/RAG format)"):
            CONCLUDED.parent.mkdir(parents=True, exist_ok=True)
            rec_out = concluded_case_record(
                state, state.status, {"family": family, "model": planner.model_version},
                final_outcome=None, analyst_verified=False,
                exclude_from_memory=partition_of[case_id] != "train")
            with CONCLUDED.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(rec_out, default=str) + "\n")
            st.success(f"Appended to {CONCLUDED.relative_to(ROOT)} (analyst_verified=false; "
                       f"exclude_from_memory={rec_out['exclude_from_memory']}).")

    if S["last_result"]:
        a, res = S["last_result"]
        st.markdown(f"#### Last executed: `{a}` → {res.get('execution_status')}, "
                    f"{res.get('returned_record_count', '')} record(s), {len(res.get('new_record_ids', []) or [])} new")
        if res.get("requested_scope"):
            st.caption(f"Requested scope: {res.get('requested_scope')} · applied: {res.get('applied_scope')} · "
                       f"window {res.get('window_start')} → {res.get('window_end')}")
        for f in res.get("findings", []) or []:
            st.write("•", f)
        if res.get("records"):
            st.dataframe(pd.DataFrame(res["records"]), use_container_width=True, hide_index=True)

    st.divider()
    st.markdown("### Evidence collected so far")
    if state.query_log:
        st.dataframe(pd.DataFrame(state.query_log).drop(columns=["source_record_ids"]), hide_index=True,
                     use_container_width=True)
    else:
        st.caption("No evidence retrieved yet.")
    if state.findings:
        with st.expander("Findings", expanded=True):
            for f in state.findings:
                st.write("•", f)
    if S["log"]:
        st.markdown("**Decision log**")
        st.dataframe(pd.DataFrame(S["log"]), hide_index=True, use_container_width=True)
    if show_eval and evaluators:
        with st.expander("Offline evaluation view (NOT part of the runtime planner)", expanded=True):
            p = evaluators["judge"].proba_state(state)
            st.write(f"Evidence-only judge (stand-in for the FAA decision stage) P(fraud | evidence so far) = "
                     f"**{p:.3f}**  - confident at ≥0.9 or ≤0.1.")
            st.caption("Used only to evaluate investigations offline. The planner never receives this value.")

# ------------------------------------------------------------------ performance
with tab_perf:
    rep = load_report(REPORTS[family])
    if not rep:
        st.warning("No report found for this planner family.")
    elif family.startswith("Outcome"):
        st.info(rep["evaluation_note"])
        cols = ["correct_resolution_rate", "wrong_conclusion_rate", "report_correct_rate",
                "mandatory_escalation_rate", "discretionary_escalation_rate", "mean_evidence_queries",
                "compliance_violations"]
        st.markdown("#### Held-out test investigations (all failure conditions)")
        st.dataframe(pd.DataFrame({k: {c: v["all"].get(c) for c in cols}
                                   for k, v in rep["test_closed_loop"].items()}).T, use_container_width=True)
        for plan in ("no_failure", "transient_failure", "persistent_failure"):
            with st.expander(f"Test - {plan}"):
                st.dataframe(pd.DataFrame({k: {c: v.get(plan, {}).get(c) for c in cols}
                                           for k, v in rep["test_closed_loop"].items()}).T, use_container_width=True)
        st.markdown("#### Cross-check with independent evaluator")
        st.dataframe(pd.DataFrame({k: {c: v.get(c) for c in cols}
                                   for k, v in rep["test_closed_loop_independent_evaluator"].items()}).T,
                     use_container_width=True)
        st.markdown("#### Validation (model selection)")
        st.dataframe(pd.DataFrame({k: {c: v.get(c) for c in cols}
                                   for k, v in rep["validation_closed_loop"].items()}).T, use_container_width=True)
        st.markdown(f"**Selected:** `{rep['selection']['selected']}` - {rep['selection']['rule']}")
        st.markdown("#### Latency per recommendation (ms)")
        st.dataframe(pd.DataFrame(rep["latency"]).T, use_container_width=True)
        if rep.get("loso"):
            st.markdown("#### Leave-one-scenario-family-out (family never seen in training)")
            st.dataframe(pd.DataFrame({s: {"model_correct": v["model"]["correct_resolution_rate"],
                                           "model_wrong": v["model"]["wrong_conclusion_rate"],
                                           "model_queries": v["model"]["mean_evidence_queries"],
                                           "rule_correct": v["rule_policy_v1"]["correct_resolution_rate"],
                                           "rule_wrong": v["rule_policy_v1"]["wrong_conclusion_rate"],
                                           "rule_queries": v["rule_policy_v1"]["mean_evidence_queries"]}
                                       for s, v in rep["loso"].items()}).T, use_container_width=True)
        sel = MODEL_FILES[model_label]
        st.markdown(f"#### Test no-failure results by scenario - {model_label}")
        st.dataframe(pd.DataFrame(rep["test_closed_loop"][sel].get("no_failure_by_scenario", {})).T,
                     use_container_width=True)
    else:
        st.info(rep["evaluation_note"])
        cols = ["top1_accuracy", "top3_accuracy", "macro_f1", "raw_invalid_recommendation_rate"]
        st.dataframe(pd.DataFrame({k: {c: v.get(c) for c in cols} for k, v in rep["test_results"].items()}).T,
                     use_container_width=True)
        st.dataframe(pd.DataFrame(rep["rollouts_test_summary"]).T.drop(columns=["terminal_actions"]),
                     use_container_width=True)

with tab_about:
    p = ROOT / "REPORT.md"
    st.markdown(p.read_text(encoding="utf-8") if p.exists() else "See README.md")
