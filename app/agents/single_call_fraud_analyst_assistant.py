"""Single-model FAA loop: one combined reasoning/tool-planning call per step.

Qwen3-14B emits an evidence-grounded assessment and, when more evidence is
needed, one constrained JSON retrieval request. Python validates and executes
that request through the trusted read-only SQLite executor. The model never
writes Python or SQL.
"""

import copy
import hashlib
import json
import re
from time import perf_counter

from app.agents.fraud_analyst_assistant import (
    FraudAnalystAssistant,
    _apply_no_progress_guard,
    _compact_history,
    _compact_json,
    _compact_schemas,
    _EVIDENCE_REFERENCE_RULES,
    _evidence_observations,
    _ids_by_table,
    _retrieval_request_fingerprint,
    _source_records_for,
    _tables_named_in_lead,
    _enforce_lead_time_scope,
    _normalise_multi_account_device_time_scope,
    enforce_multi_account_transaction_scope,
    validate_multi_account_device_filters,
)
from app.agents.investigation_playbooks import TIME_COLUMNS, playbook_for_alert
from app.tools import code_execution_tool
from app.utils.evidence_boundary import require_cutoff
from app.utils.evidence_references import (
    extract_relationship_identifiers,
    extract_source_records,
)
from app.utils.evidence_provenance import subject_ids
from app.utils.evidence_summary import summarize_for_prompt
from app.utils.fact_calculations import (
    compute_deterministic_facts,
    compact_deterministic_facts,
)
from app.utils.model_output import (
    JSONGenerationValidationError,
    generate_validated_json,
)


class SingleCallFraudAnalystAssistant(FraudAnalystAssistant):
    """One Qwen assessment call plus a dedicated retrieval-spec model per step."""

    STEP_MAX_TOKENS = 2600
    # The combined FAA response is deliberately concise JSON. Reserve at least
    # 1,024 output tokens plus a 128-token guard, then allocate any remaining
    # context to the prompt instead of reserving 2,600 tokens unconditionally.
    STEP_MIN_OUTPUT_TOKENS = 1024
    STEP_CONTEXT_SAFETY_MARGIN = 128

    def __init__(self, *args, code_model_client=None, **kwargs):
        super().__init__(*args, code_model_client=code_model_client, **kwargs)
        # No same-model fallback: Qwen plans/assesses, while a dedicated
        # code-specialised model produces retrieval JSON. The Python executor
        # validates the JSON and builds parameterised read-only SQL.
        self.code_model_fallback = code_model_client is None
        if code_model_client is self.model_client and code_model_client is not None:
            raise ValueError(
                "FAA and retrieval/code models must be separate clients."
            )

    def investigate(self, alert_id, max_steps=12, faa_only=False):
        if not alert_id or not isinstance(alert_id, str):
            raise ValueError("A valid Alert_ID is required.")
        if not isinstance(max_steps, int) or max_steps < 1:
            raise ValueError("max_steps must be a positive integer.")
        if self.code_model_client is None:
            raise RuntimeError(
                "A dedicated retrieval/code model is required. Load "
                "DeepSeek-Coder (or Qwen2.5-Coder) on GPU 1 and pass "
                "code_model_client; Qwen fallback is intentionally disabled."
            )
        if not faa_only and (
            self.report_generator is None or self.detective_agent is None
        ):
            raise ValueError(
                "report_generator and detective_agent are required unless faa_only=True."
            )

        alert, transaction = self._load_case(alert_id)
        self._retrieval_cache = {}
        schemas = self._load_schemas()
        case_context = {
            "alert": alert,
            "transaction": transaction,
            "case_time_anchor": None,
        }
        from app.agents.fraud_analyst_assistant import _case_time_anchor
        case_context["case_time_anchor"] = _case_time_anchor(case_context)
        playbook = playbook_for_alert(alert.get("Alert_type"), schemas.keys())

        # Resolve the alerted transaction's Session_ID -> Device_ID path before
        # asking either model to plan retrieval. This is a trusted, read-only
        # lookup through the live schema registry, not an LLM-generated join.
        bootstrap_failure = None
        if playbook.get("alert_family") == "multi_account_device":
            try:
                self._bootstrap_multi_account_device_context(
                    case_context=case_context,
                    schemas=schemas,
                    alert_id=alert_id,
                )
            except Exception as error:
                bootstrap_failure = {
                    "status": "case_relationship_resolution_failure",
                    "stage": "trusted_case_relationship_resolution",
                    "error": str(error),
                    "human_review_required": True,
                }

        steps = []
        stopped_by_faa = False
        retrieval_failure = None

        for step_number in range(1, max_steps + 1):
            if bootstrap_failure:
                retrieval_failure = bootstrap_failure
                steps.append(self._failure_step(
                    step_number, retrieval_failure, {}
                ))
                break
            print(
                f"\n{'=' * 72}\n"
                f"FAA SINGLE-CALL INVESTIGATION STEP {step_number}\n"
                f"{'=' * 72}",
                flush=True,
            )
            step_started = perf_counter()
            output_dir = (
                self.step_output_dir
                / self.run_id
                / re.sub(r"[^A-Za-z0-9_.-]", "_", alert_id)
                / f"step_{step_number}"
            )
            execution_holder = {"result": None, "seconds": 0.0}

            try:
                combined, generation_info = self._combined_step(
                    case_context=case_context,
                    schemas=schemas,
                    previous_steps=steps,
                    step_number=step_number,
                    playbook=playbook,
                    output_dir=output_dir,
                    execution_holder=execution_holder,
                )
            except JSONGenerationValidationError as error:
                # This exception can only escape the combined Qwen assessment /
                # planning call. DeepSeek retrieval-generation failures are
                # handled inside _structured_information_gathering_phase.
                retrieval_failure = {
                    "status": "faa_combined_step_validation_failure",
                    "stage": "faa_combined_assessment_planning_validation",
                    "error": str(error.last_error or error),
                    "model_calls": error.generation_info.get("model_calls", 1),
                    "repair_attempts": error.generation_info.get("repair_attempts", 0),
                    "max_repair_attempts": error.generation_info.get(
                        "max_repair_attempts", 2
                    ),
                    "human_review_required": True,
                }
                generation_info = error.generation_info
                steps.append(self._failure_step(
                    step_number, retrieval_failure, generation_info
                ))
                break
            except (
                code_execution_tool.RetrievalIntegrityError,
                code_execution_tool.RetrievalInfrastructureError,
            ) as error:
                retrieval_failure = {
                    "status": (
                        "evidence_integrity_failure"
                        if isinstance(error, code_execution_tool.RetrievalIntegrityError)
                        else "retrieval_infrastructure_failure"
                    ),
                    "stage": (
                        "trusted_evidence_verification"
                        if isinstance(error, code_execution_tool.RetrievalIntegrityError)
                        else "read_only_database_execution"
                    ),
                    "error": str(error),
                    "human_review_required": True,
                }
                steps.append(self._failure_step(
                    step_number, retrieval_failure, {}
                ))
                break
            except RuntimeError as error:
                message = str(error)
                is_context_error = (
                    "context" in message.lower()
                    or "prompt uses" in message.lower()
                    or "context window" in message.lower()
                )
                retrieval_failure = {
                    "status": (
                        "faa_context_window_failure"
                        if is_context_error else "model_inference_failure"
                    ),
                    "stage": (
                        "faa_context_window_compaction"
                        if is_context_error else "model_inference"
                    ),
                    "error": message,
                    "human_review_required": True,
                }
                steps.append(self._failure_step(
                    step_number, retrieval_failure, {}
                ))
                break

            analysis = combined["analysis"]
            action = combined["next_action"]
            plan = action.get("plan") if action.get("action") == "retrieve" else None
            gathering = execution_holder.get("result") or {
                "evidence_results": {},
                "retrieval_request": None,
                "retrieval_execution_log": [],
                "query_cache_hits": 0,
                "query_cache_misses": 0,
                "stdout": "No retrieval was requested; the FAA selected stop.",
                "execution_seconds": 0.0,
            }
            step_retrieval_failure = gathering.get("retrieval_failure")
            if step_retrieval_failure:
                # A coder-model/validator failure is a deterministic stop, not
                # an empty result and not an FAA fraud/legitimacy conclusion.
                analysis = self._retrieval_failure_analysis(
                    plan or {}, step_retrieval_failure
                )
                combined["analysis"] = analysis
                retrieval_failure = step_retrieval_failure

            evidence = gathering.get("evidence_results", {})
            source_records = extract_source_records(evidence)
            relationship_ids = extract_relationship_identifiers(evidence)
            fingerprint = _retrieval_request_fingerprint(
                gathering.get("retrieval_request")
            )
            previous_source_ids = {
                str(identifier)
                for step in steps
                for identifier in step.get("source_record_ids", [])
            }
            previous_observations = set().union(*(
                _evidence_observations(step.get("evidence", {}))
                for step in steps
            )) if steps else set()
            current_observations = _evidence_observations(evidence)

            report_step = {
                "step_number": step_number,
                "planning": plan or {},
                "analysis": analysis,
                "analysis_input_source_record_ids": list(
                    _source_records_for(case_context, steps)
                ),
                "analysis_input_scope": (
                    "case snapshot and all evidence retrieved before this step"
                ),
                "evidence": evidence,
                "source_record_ids": list(source_records),
                "source_records": dict(source_records),
                "relationship_identifiers": dict(relationship_ids),
                "retrieval_request": gathering.get("retrieval_request"),
                "retrieval_semantic_fingerprint": (
                    hashlib.sha256(fingerprint.encode("utf-8")).hexdigest()[:12]
                    if fingerprint else None
                ),
                "new_source_record_count": len(
                    set(map(str, source_records)) - previous_source_ids
                ),
                "new_evidence_observation_count": len(
                    current_observations - previous_observations
                ),
                "retrieval_generation": gathering.get("retrieval_generation", {}),
                "faa_generation": generation_info,
                "retrieval_execution_log": gathering.get(
                    "retrieval_execution_log", []
                ),
                "retrieval_candidate_attempts": gathering.get(
                    "retrieval_candidate_attempts", []
                ),
                "retrieval_failure": step_retrieval_failure,
                "query_cache_hits": gathering.get("query_cache_hits", 0),
                "query_cache_misses": gathering.get("query_cache_misses", 0),
                "execution_stdout": gathering.get("stdout", ""),
                "generated_code": "",
                "chart_path": None,
                "vision_agent_invoked": False,
                "information_gathering_execution_seconds": round(
                    execution_holder.get("seconds", 0.0), 3
                ),
                "retrieval_request_attempts": gathering.get(
                    "retrieval_request_attempts", 0 if action.get("action") == "stop" else 1
                ),
                "code_generation_attempts": gathering.get(
                    "code_generation_attempts", 0 if action.get("action") == "stop" else 1
                ),
                "faa_planning_seconds": round(
                    float(generation_info.get("inference_seconds", 0.0) or 0.0), 3
                ),
                "total_step_wall_seconds": round(
                    perf_counter() - step_started, 3
                ),
                "deterministic_facts": compute_deterministic_facts([{
                    "step_number": step_number, "evidence": evidence
                }]),
            }
            steps.append(report_step)

            if step_retrieval_failure:
                print(
                    "RETRIEVAL MODEL / VALIDATION FAILURE: stopping for human review.",
                    flush=True,
                )
                break

            guard_result = _apply_no_progress_guard(steps)
            if guard_result:
                print(
                    "NO-PROGRESS GUARD: stopped after "
                    f"{guard_result['consecutive_semantic_requests_without_new_evidence']} "
                    "equivalent requests added no new evidence.",
                    flush=True,
                )

            decision = analysis.get("investigation_decision")
            print("FAA DECISION:", str(decision).upper())
            print("REASON:", analysis.get("decision_reason", ""))

            if guard_result or decision == "stop":
                stopped_by_faa = True
                break

            if action.get("action") != "retrieve":
                # The semantic validator normally prevents this state.
                retrieval_failure = {
                    "status": "invalid_next_action",
                    "stage": "combined_step_contract",
                    "error": "FAA continued without a validated retrieval action.",
                    "human_review_required": True,
                }
                report_step["retrieval_failure"] = retrieval_failure
                break

        result = {
            "alert_id": alert_id,
            "run_id": self.run_id,
            "case_context": case_context,
            "alert_family": playbook["alert_family"],
            "steps": steps,
            "open_questions": self._open_questions(steps),
            "evidence_limitations": self._limitations(steps),
            "status": "completed" if stopped_by_faa else "paused_max_steps",
            "architecture": "dual_model_schema_registry_retrieval",
            "model_call_policy": (
                "one Qwen FAA assessment/planning call plus one dedicated code-model "
                "JSON retrieval call per retrieval step; up to two bounded retrieval "
                "repairs; Python validates and executes parameterised read-only SQL"
            ),
            "schema_registry": self.schema_registry_info,
            "code_model_fallback": self.code_model_fallback,
            "deterministic_facts": compute_deterministic_facts(steps),
        }

        if retrieval_failure:
            result["status"] = "stopped_for_human_review"
            result["needs_human_review"] = True
            if retrieval_failure.get("stage") in {
                "faa_combined_assessment_planning_validation",
                "faa_context_window_compaction", "model_inference",
                "trusted_case_relationship_resolution",
            }:
                result["stop_reason"] = (
                    "deterministic_faa_contract_failure"
                    if retrieval_failure.get("stage") == "faa_combined_assessment_planning_validation"
                    else "deterministic_model_execution_failure"
                )
                if retrieval_failure.get("stage") == "faa_combined_assessment_planning_validation":
                    reason = (
                        "The FAA combined assessment/planning response failed "
                        "schema/evidence validation before retrieval."
                    )
                elif retrieval_failure.get("stage") == "faa_context_window_compaction":
                    reason = (
                        "The FAA prompt exceeded the model context budget; adaptive "
                        "compaction was unavailable or insufficient."
                    )
                elif retrieval_failure.get("stage") == "trusted_case_relationship_resolution":
                    reason = (
                        "Trusted resolution of the alert transaction's session/device "
                        "relationship failed."
                    )
                else:
                    reason = "A model inference stage failed before the step completed."
                result["human_review_reason"] = (
                    reason + " Previously verified evidence, if any, remains "
                    "recorded. No unsupported finding or fraud/legitimacy "
                    "decision was accepted. Failure detail: "
                    + str(retrieval_failure.get("error", "unknown error"))
                )
                result["message"] = (
                    "Investigation stopped safely after a model/contract failure. "
                    "The failure was not treated as an empty evidence result; "
                    "RGA/Detective were not run."
                )
            else:
                result["stop_reason"] = "deterministic_retrieval_failure"
                result["human_review_reason"] = (
                    "The structured retrieval request did not produce verified "
                    "read-only evidence within its bounded repair budget, or "
                    "trusted source verification failed. No fraud/legitimacy "
                    "decision was generated. Failure detail: "
                    + str(retrieval_failure.get("error", "unknown error"))
                )
                result["message"] = (
                    "Investigation stopped safely. Failed retrieval was not "
                    "treated as an empty result, and RGA/Detective were not run."
                )
            return result

        if any(step.get("no_progress_guard", {}).get("triggered") for step in steps):
            result["stop_reason"] = "deterministic_no_progress_guard"

        if not stopped_by_faa:
            result["message"] = (
                f"The FAA selected continue after {max_steps} steps. The case is "
                "paused at the safety cap; no final RGA report or Detective decision "
                "was generated."
            )
            return result

        if faa_only:
            result["status"] = "completed_faa_only"
            result["message"] = (
                "FAA-only evaluation completed. RGA and Detective were skipped "
                "by configuration; STOP is not a fraud or legitimacy conclusion."
            )
            self._apply_no_progress_human_review(result)
            return result

        reports = self.report_generator.generate_reports(
            alert=alert,
            transaction=transaction,
            investigation_steps=steps,
        )
        result["reports"] = reports
        result["detective_decision"] = self._assess_with_detective(reports)
        decision_obj = result["detective_decision"]
        if isinstance(decision_obj, dict):
            result["needs_human_review"] = bool(
                decision_obj.get("needs_human_review")
            )
        self._apply_no_progress_human_review(result)
        return result

    def _bootstrap_multi_account_device_context(
        self, *, case_context, schemas, alert_id
    ):
        """Resolve the alert transaction's session and seed its verified row.

        Multi-account/device alerts start from Transactions.Session_ID. The
        actual Device_ID lives on Network_Sessions, not Transactions. Resolve
        that FK deterministically so the LLMs never need to invent a device ID.
        The result is produced by the same trusted read-only executor used by
        normal retrieval, including live-PK verification and the alert cutoff.
        """
        transaction = case_context.get("transaction") or {}
        session_id = transaction.get("Session_ID")
        if not isinstance(session_id, str) or not session_id.strip():
            case_context["relationship_resolution"] = {
                "status": "unavailable",
                "reason": "The alerted transaction has no Session_ID.",
            }
            return

        session_schema = schemas.get("Network_Sessions")
        if not session_schema:
            case_context["relationship_resolution"] = {
                "status": "unavailable",
                "reason": "Network_Sessions is absent from the live schema.",
            }
            return

        available = {
            item.get("name") for item in session_schema.get("columns", [])
            if isinstance(item, dict)
        }
        primary_key = session_schema.get("primary_key") or [
            item.get("name") for item in session_schema.get("columns", [])
            if isinstance(item, dict) and item.get("primary_key")
        ]
        if "Session_ID" not in available or "Device_ID" not in available:
            case_context["relationship_resolution"] = {
                "status": "unavailable",
                "reason": (
                    "The live Network_Sessions schema does not expose both "
                    "Session_ID and Device_ID."
                ),
            }
            return
        if primary_key and "Session_ID" not in primary_key:
            raise code_execution_tool.RetrievalIntegrityError(
                "Network_Sessions.Session_ID is not a verified primary key; "
                "the alert session cannot be used as a trusted source record."
            )

        preferred_columns = [
            "Session_ID", "Device_ID", "Customer_ID", "Session_start",
            "Session_end", "IP_address", "City",
        ]
        columns = [column for column in preferred_columns if column in available]
        cutoff = require_cutoff(
            (case_context.get("alert") or {}).get("Alert_timestamp")
        )
        request = {
            "queries": [{
                "name": "alert_transaction_session",
                "operation": "query",
                "table": "Network_Sessions",
                "columns": columns,
                "filters": [{
                    "column": "Session_ID",
                    "operator": "=",
                    "value": session_id,
                }],
                "order_by": "Session_start" if "Session_start" in columns else None,
                "descending": False,
                "limit": 2,
            }]
        }
        # Remove optional order_by when the live schema lacks Session_start.
        if request["queries"][0]["order_by"] is None:
            request["queries"][0].pop("order_by")

        safe_alert_id = re.sub(r"[^A-Za-z0-9_.-]", "_", str(alert_id))
        output_dir = (
            self.step_output_dir / self.run_id / safe_alert_id / "case_bootstrap"
        )
        execute = getattr(self.tool, "execute_retrieval_request", None)
        if not callable(execute):
            # Custom evidence tools used by integrations may not expose the
            # structured trusted executor. Do not synthesize an unverified ID.
            case_context["relationship_resolution"] = {
                "status": "unavailable",
                "reason": "The evidence tool has no structured trusted executor.",
            }
            return

        execute_kwargs = {
            "output_dir": output_dir,
            "allowed_tables": ["Network_Sessions"],
            "allowed_columns": {"Network_Sessions": columns},
            "evidence_cutoff": cutoff.isoformat(sep=" "),
            "case_time_anchor": case_context.get("case_time_anchor") or {},
        }
        try:
            import inspect
            execute_parameters = inspect.signature(execute).parameters
            accepts_kwargs = any(
                item.kind == inspect.Parameter.VAR_KEYWORD
                for item in execute_parameters.values()
            )
        except (TypeError, ValueError):
            execute_parameters, accepts_kwargs = {}, False
        if "query_cache" in execute_parameters or accepts_kwargs:
            execute_kwargs["query_cache"] = self._retrieval_cache
        result = execute(request, **execute_kwargs)
        evidence = (result.get("evidence_results") or {}).get(
            "alert_transaction_session",
            {"table": "Network_Sessions", "rows": []},
        )
        rows = evidence.get("rows", []) if isinstance(evidence, dict) else []
        if len(rows) > 1:
            raise code_execution_tool.RetrievalIntegrityError(
                "The alerted transaction Session_ID resolved to multiple "
                "Network_Sessions rows; refusing ambiguous device linkage."
            )
        if rows:
            row = rows[0]
            if row.get("Session_ID") != session_id:
                raise code_execution_tool.RetrievalIntegrityError(
                    "The resolved Network_Sessions row does not match the "
                    "alerted transaction's Session_ID."
                )
            if row.get("Customer_ID") and row.get("Customer_ID") != transaction.get("Customer_ID"):
                raise code_execution_tool.RetrievalIntegrityError(
                    "The alert transaction and resolved session have different "
                    "Customer_ID values."
                )
            if not row.get("Device_ID"):
                raise code_execution_tool.RetrievalIntegrityError(
                    "The alert session row has no Device_ID; device linkage "
                    "cannot be safely inferred."
                )

        case_context["resolved_relationships"] = {
            "alert_transaction_session": evidence,
        }
        case_context["relationship_resolution"] = {
            "status": "resolved" if rows else "executed_empty",
            "path": (
                "Transactions.Session_ID -> "
                "Network_Sessions.Session_ID -> Network_Sessions.Device_ID"
            ),
            "session_id": session_id,
            "resolved_device_id": rows[0].get("Device_ID") if rows else None,
            "source_record_ids": evidence.get("source_record_ids", []),
            "execution_log": result.get("retrieval_execution_log", []),
            "evidence_boundary": result.get("evidence_boundary", {}),
        }

    @staticmethod
    def _discard_uncited_findings(analysis):
        """Drop structurally valid findings that carry no source citation.

        The combined FAA call runs before the next retrieval. It may report
        findings only when it can cite a source record already present in the
        case snapshot or an earlier step. If Qwen emits a finding with a
        missing/empty evidence_refs list, do not invent a citation and do not
        let that unsupported finding block an otherwise valid retrieval plan.
        Non-empty but unknown IDs are deliberately left for the strict
        validator/repair loop to reject.
        """
        if not isinstance(analysis, dict):
            return analysis, []

        findings = analysis.get("new_findings")
        if not isinstance(findings, list):
            return analysis, []

        retained = []
        discarded = []
        allowed_directions = {
            "fraud_supporting", "legitimate_supporting", "neutral_unresolved"
        }
        for index, finding in enumerate(findings, start=1):
            if not isinstance(finding, dict):
                retained.append(finding)
                continue

            description = finding.get("finding")
            direction = finding.get("direction")
            refs = finding.get("evidence_refs")
            has_nonempty_refs = (
                isinstance(refs, list)
                and any(isinstance(ref, str) and ref.strip() for ref in refs)
            )

            # Preserve malformed descriptions/directions for the normal
            # validator. Only remove an otherwise valid finding whose citation
            # is absent; fabricated non-empty IDs must still fail validation.
            structurally_valid = (
                isinstance(description, str)
                and bool(description.strip())
                and direction in allowed_directions
            )
            if structurally_valid and not has_nonempty_refs:
                discarded.append(index)
            else:
                retained.append(finding)

        if not discarded:
            return analysis, []

        analysis["new_findings"] = retained
        limitation = (
            f"Omitted {len(discarded)} finding(s) at position(s) "
            f"{discarded} because no evidence_refs were supplied. "
            "No source ID was inferred or fabricated; the uncited claims "
            "were not retained as findings."
        )
        limitations = analysis.setdefault("limitations", [])
        if not isinstance(limitations, list):
            limitations = [str(limitations)] if limitations else []
            analysis["limitations"] = limitations
        if limitation not in limitations:
            limitations.append(limitation)
        return analysis, [limitation]

    def _failure_step(self, step_number, failure, generation_info):
        failure_stage = failure.get("stage")
        faa_validation_failure = (
            failure_stage == "faa_combined_assessment_planning_validation"
        )
        model_execution_failure = failure_stage in {
            "faa_context_window_compaction", "model_inference",
            "trusted_case_relationship_resolution",
        }
        if faa_validation_failure:
            assessment = (
                "The FAA assessment/planning response failed schema/evidence "
                "validation before retrieval. No retrieval was executed in this step."
            )
            unresolved = [
                "Can the FAA produce a valid source-cited assessment and retrieval plan?"
            ]
            decision_reason = (
                "Stop for human review because the FAA output did not satisfy "
                "the evidence contract; no unsupported finding was accepted."
            )
            decision_source = "deterministic_faa_contract_failure"
        elif model_execution_failure:
            assessment = (
                "The step could not be completed because a model-generation or "
                "trusted case-relationship resolution stage failed. No unsupported "
                "finding or alert-level decision was accepted."
            )
            unresolved = [
                "Can the model or trusted relationship-resolution stage complete "
                "with the required context and verified evidence?"
            ]
            decision_reason = (
                "The system stopped for human review and preserved prior verified "
                "evidence rather than continuing with an incomplete model step."
            )
            decision_source = "deterministic_model_execution_failure"
        else:
            assessment = (
                "The step could not be completed because trusted evidence "
                "retrieval or its validation failed."
            )
            unresolved = [
                "Can the requested evidence be retrieved and source-verified?"
            ]
            decision_reason = (
                "The system stopped for human review rather than treating "
                "a failed retrieval as an empty result."
            )
            decision_source = "deterministic_retrieval_failure"
        return {
            "step_number": step_number,
            "planning": {},
            "analysis": {
                "integrated_assessment": assessment,
                "new_findings": [],
                "decision_evidence_refs": [],
                "unresolved_questions": unresolved,
                "limitations": [str(failure.get("error", "Retrieval failed."))],
                "investigation_decision": "stop",
                "decision_reason": decision_reason,
                "next_investigative_lead": None,
                "decision_source": decision_source,
            },
            "evidence": {},
            "source_record_ids": [],
            "source_records": {},
            "retrieval_request": None,
            "retrieval_generation": generation_info or {},
            "retrieval_execution_log": [],
            "retrieval_failure": failure,
            "query_cache_hits": 0,
            "query_cache_misses": 0,
            "generated_code": "",
            "information_gathering_execution_seconds": 0.0,
        }

    def _combined_step(
        self, *, case_context, schemas, previous_steps, step_number,
        playbook, output_dir, execution_holder,
    ):
        source_records = _source_records_for(case_context, previous_steps)
        allowed_refs = list(source_records)
        relationship_ids = extract_relationship_identifiers({
            "case": case_context,
            "steps": [step.get("evidence", {}) for step in previous_steps],
        })
        recent_steps = previous_steps[-4:]
        prior_evidence = {
            f"step_{step.get('step_number', index + 1)}": step.get("evidence", {})
            for index, step in enumerate(recent_steps)
        }
        bounded_evidence, _ = summarize_for_prompt(
            prior_evidence,
            subjects=subject_ids(
                case_context.get("alert"), case_context.get("transaction")
            ),
        )
        deterministic_facts = compute_deterministic_facts(previous_steps)
        history = _compact_history(previous_steps)
        requested_next_lead = (
            (previous_steps[-1].get("analysis") or {}).get(
                "next_investigative_lead"
            )
            if previous_steps else None
        )
        time_columns = {
            table: TIME_COLUMNS[table]
            for table in schemas if table in TIME_COLUMNS
        }
        cutoff = require_cutoff(
            (case_context.get("alert") or {}).get("Alert_timestamp")
        )
        if playbook.get("alert_family") == "multi_account_device":
            registry_tables = [
                table for table in (
                    "Fraud_Alerts", "Transactions", "Network_Sessions",
                    "Customer_Device", "Devices",
                ) if table in schemas
            ]
        else:
            registry_tables = list(schemas)
        registry_context = (
            self.schema_registry.prompt_context(registry_tables)
            if self.schema_registry is not None
            else {
                "tables": _compact_schemas({
                    table: schemas[table] for table in registry_tables
                }),
                "relationships": [],
            }
        )

        contract = """
Return exactly one JSON object with this structure:
{
  "analysis": {
    "integrated_assessment": "Evidence-grounded assessment",
    "new_findings": [
      {
        "finding": "Short statement",
        "kind": "observation or interpretation",
        "direction": "fraud_supporting, legitimate_supporting, or neutral_unresolved",
        "evidence_refs": ["source record IDs"]
      }
    ],
    "decision_evidence_refs": ["1-5 source record IDs; may be [] when continuing to retrieve"],
    "unresolved_questions": ["Specific open question"],
    "limitations": ["Evidence limitation"],
    "investigation_decision": "continue or stop",
    "decision_reason": "Why another source can or cannot materially change the assessment",
    "next_investigative_lead": "Exact next lead when continuing; null when stopping"
  },
  "next_action": {
    "action": "retrieve or stop",
    "plan": {
      "selected_lead": "Same text as analysis.next_investigative_lead",
      "reason": "Why this lead matters",
      "evidence_refs": ["1-5 source record IDs"],
      "tables_to_inspect": ["ExactTableName"],
      "columns_to_retrieve": {"ExactTableName": ["ExactColumnName"]},
      "expected_insight": "What this may establish or disprove"
    }
  }
}

When action is "stop", analysis.investigation_decision MUST be "stop",
analysis.next_investigative_lead MUST be null, and next_action MUST be
{"action":"stop","plan":null}.
When action is "retrieve", analysis.investigation_decision MUST be "continue",
analysis.next_investigative_lead MUST exactly match plan.selected_lead.
A CONTINUE decision is a workflow instruction to retrieve more evidence, NOT
an alert-level fraud/legitimacy conclusion. At this pre-retrieval stage,
analysis.decision_evidence_refs MAY be [] and must not be fabricated merely to
satisfy a citation rule. However, next_action.plan.evidence_refs MUST cite at
least one valid source ID supplied in the source registry. Every actual
new_finding still requires 1-5 valid evidence_refs. A STOP decision must cite
1-5 valid decision_evidence_refs because it asserts that no more retrieval is
needed. The initial step may not STOP before at least one retrieval.
Do NOT generate retrieval JSON; the dedicated coding model does that next.

Analysis rules:
- Review the alert, linked transaction, ALL previous retrieved evidence and
  the Python-computed facts. Report only what the available evidence supports.
{_EVIDENCE_REFERENCE_RULES}
- Every new_finding must cite 1-5 directly relevant IDs from the supplied
  CITABLE SOURCE RECORD IDS BY TABLE. If no directly relevant source ID is
  available, omit that finding and describe the evidence gap under limitations.
  Never return a finding with a missing or empty evidence_refs list.
- Do not copy a relationship/filter ID into evidence_refs. Cite the primary-key
  ID of the retrieved row that establishes the relationship.
- Label each finding observation or interpretation.
- Authentication/OTP/MPIN/biometric success alone is neutral, not legitimacy.
- Missing/empty/unavailable records are limitations, never directional evidence.
- Say a query returned zero rows only if its execution log says executed_empty
  or reused_cached_empty. Failed/absent queries are not empty.
- Keep unresolved questions open until evidence resolves them.
- For velocity, rely on the supplied Python-computed counts, totals and exact
  intervals. Do not calculate durations, totals, maxima or rates mentally.
- New findings must cite 1-5 source record IDs in the supplied source registry.
- For CONTINUE, keep decision_evidence_refs empty if no current evidence-based
  assessment is being made; the retrieval plan must cite its source IDs.
- For STOP, decision_evidence_refs must cite 1-5 supplied source record IDs.
- STOP is not a fraud or legitimacy decision. It only means no further useful
  evidence source is expected to materially change the assessment.

Planning rules:
- Select ONE actionable lead specific to the alert. Do not repeat an adequately
  investigated lead. Pursue the previous next-lead hand-off unless resolved.
- If no previous retrieval has been performed and a useful schema source exists,
  choose retrieve; do not stop on the initial case snapshot alone.
- Use only exact tables and columns listed in the verified schema registry.
- A column belongs only to its registered table. Never put Device_ID in
  Transactions; the registered path is Transactions.Session_ID ->
  Network_Sessions.Session_ID, where Network_Sessions.Device_ID is stored.
- If the lead requires a field from a related table, include that table and its
  join-key columns in the plan. The coding model will create separate queries.
- Every selected table must include the columns needed for display, filtering,
  sorting, time restriction, primary-key citation and relationship correlation.
- Every table explicitly named in the selected lead must be included.
- Do not write retrieval JSON, Python, SQL, joins, pseudocode or code.
- Do not invent identifiers or relationships. Use only registry relationships.
- Customer_Device is a relationship table: include all matching pre-alert
  links, not only links created in the behavioural 24-hour window.
- Network_Sessions defaults to a 24-hour pre-alert window unless the lead
  explicitly requests all sessions/device history or another duration.
- Never request charts or vision tools in this text-only release.
- Be concise: <=5 findings, <=35 words each; assessment <=70 words.
""".replace("{_EVIDENCE_REFERENCE_RULES}", _EVIDENCE_REFERENCE_RULES).strip()

        deterministic_prompt_facts = compact_deterministic_facts(deterministic_facts)
        alert_guidance = {
            key: playbook[key]
            for key in ("focus", "candidate_questions", "useful_columns", "cautions")
        }

        def build_prompt(
            history_value, evidence_value, source_ids_value, registry_value,
            time_columns_value,
        ):
            return f"""
You are CyFinX, a fraud-investigation assistant operating under the FAA
framework. This is STEP {step_number}. You perform evidence assessment and
investigative planning. A separate code-specialised model will create the
retrieval JSON after your plan has passed deterministic schema validation.

{contract}

CASE:
{_compact_json(case_context)}

ALERT GUIDANCE ({playbook["alert_family"]}):
{_compact_json(alert_guidance)}

PREVIOUS NEXT-LEAD HAND-OFF:
{_compact_json(requested_next_lead)}

PREVIOUS FINDINGS / STEPS:
{_compact_json(history_value)}

ALL PRIOR EVIDENCE (bounded rows, complete counts/statistics where summarised):
{_compact_json(evidence_value)}

PYTHON-COMPUTED FACTS (authoritative for numeric calculations):
{_compact_json(deterministic_prompt_facts)}

CITABLE SOURCE RECORD IDS BY TABLE (primary keys of actual case/prior-evidence rows):
{_compact_json(source_ids_value)}

RELATIONSHIP/FILTER IDS (not citable):
{_compact_json(dict(relationship_ids))}

PERSISTENT LIVE SCHEMA + RELATIONSHIP REGISTRY:
{_compact_json(registry_value)}

TABLE TIME COLUMNS:
{_compact_json(time_columns_value)}

ALERT-TIME CUTOFF:
{cutoff.isoformat(sep=" ")}

Return the JSON object only. No Markdown, no explanation outside JSON.
""".strip()

        prompt = build_prompt(
            history, bounded_evidence, _ids_by_table(source_records),
            registry_context, time_columns,
        )
        prompt_compaction = {"level": 0, "input_tokens": None, "target_tokens": None}
        token_counter = getattr(self.model_client, "count_prompt_tokens", None)
        load_metrics = getattr(self.model_client, "load_metrics", {}) or {}
        context_limit = load_metrics.get("max_model_len")
        if callable(token_counter) and context_limit:
            context_limit = int(context_limit)
            target_tokens = max(
                256,
                context_limit
                - self.STEP_MIN_OUTPUT_TOKENS
                - self.STEP_CONTEXT_SAFETY_MARGIN,
            )
            initial_tokens = int(token_counter(prompt))
            prompt_compaction.update({
                "input_tokens_before": initial_tokens,
                "target_tokens": target_tokens,
            })
            if initial_tokens > target_tokens:
                evidence_variants = [
                    summarize_for_prompt(
                        prior_evidence,
                        subjects=subject_ids(
                            case_context.get("alert"), case_context.get("transaction")
                        ),
                        max_rows=8, representative=6,
                        max_scalars=20, max_string=180,
                    )[0],
                    summarize_for_prompt(
                        prior_evidence,
                        subjects=subject_ids(
                            case_context.get("alert"), case_context.get("transaction")
                        ),
                        max_rows=3, representative=3,
                        max_scalars=12, max_string=120,
                    )[0],
                    summarize_for_prompt(
                        prior_evidence,
                        subjects=subject_ids(
                            case_context.get("alert"), case_context.get("transaction")
                        ),
                        max_rows=0, representative=1,
                        max_scalars=8, max_string=80,
                    )[0],
                ]
                history_variants = [
                    history[-2:] if len(history) > 2 else history,
                    history[-1:] if history else [],
                    [
                        {
                            "step": step.get("step_number"),
                            "lead": (step.get("planning") or {}).get("selected_lead"),
                            "source_record_ids": list(step.get("source_record_ids", []))[:6],
                            "evidence_summary": {
                                key: (
                                    f"{value.get('table', 'rows')}: "
                                    f"{len(value.get('rows', []))} rows"
                                )
                                for key, value in (step.get("evidence") or {}).items()
                                if isinstance(value, dict) and isinstance(value.get("rows"), list)
                            },
                            "decision": (step.get("analysis") or {}).get("investigation_decision"),
                            "next_lead": (step.get("analysis") or {}).get("next_investigative_lead"),
                        }
                        for step in previous_steps[-2:]
                    ],
                ]
                source_id_variants = [
                    _ids_by_table(source_records, max_per_table=12),
                    _ids_by_table(source_records, max_per_table=6),
                    _ids_by_table(source_records, max_per_table=4),
                ]
                variants = [
                    (history_variants[0], evidence_variants[0], source_id_variants[0]),
                    (history_variants[1], evidence_variants[1], source_id_variants[1]),
                    (history_variants[2], evidence_variants[2], source_id_variants[2]),
                ]
                for level, (history_value, evidence_value, source_ids_value) in enumerate(variants, start=1):
                    candidate = build_prompt(
                        history_value, evidence_value, source_ids_value,
                        registry_context, time_columns,
                    )
                    candidate_tokens = int(token_counter(candidate))
                    prompt = candidate
                    prompt_compaction.update({
                        "level": level,
                        "input_tokens_after": candidate_tokens,
                        "history_items": len(history_value),
                        "evidence_mode": ("moderate", "compact", "summary_only")[level - 1],
                        "source_ids_per_table": (12, 6, 4)[level - 1],
                    })
                    if candidate_tokens <= target_tokens:
                        break
                if prompt_compaction.get("input_tokens_after", initial_tokens) > target_tokens:
                    raise RuntimeError(
                        "FAA prompt remains above the safe context budget after "
                        f"adaptive compaction: {prompt_compaction.get('input_tokens_after')} "
                        f"tokens (target {target_tokens}, context {context_limit})."
                    )
            else:
                prompt_compaction["input_tokens_after"] = initial_tokens

        def normalize(value):
            notes = []
            if not isinstance(value, dict) or set(value) != {"analysis", "next_action"}:
                raise ValueError(
                    "Combined FAA output must contain exactly analysis and next_action."
                )

            analysis, analysis_notes = self._normalize_analysis_result(
                value.get("analysis"),
                source_records,
                relationship_ids,
                subjects=subject_ids(
                    case_context.get("alert"), case_context.get("transaction")
                ),
                require_identity=(
                    playbook["alert_family"] == "identity_reverification"
                ),
            )
            notes.extend(analysis_notes)
            analysis, citation_notes = self._discard_uncited_findings(analysis)
            notes.extend(citation_notes)
            self._validate_analysis_result(
                analysis,
                allowed_refs,
                relationship_ids,
                require_decision_refs=(
                    analysis.get("investigation_decision") == "stop"
                ),
            )
            value["analysis"] = analysis

            action = value.get("next_action")
            if not isinstance(action, dict):
                raise ValueError("next_action must be a JSON object.")
            decision = analysis["investigation_decision"]

            if decision == "stop":
                if action.get("action") != "stop":
                    raise ValueError(
                        "Analysis selected stop; next_action.action must be stop."
                    )
                if action.get("plan") not in (None, {}):
                    raise ValueError("A stop action must not contain a plan.")
                if not previous_steps:
                    raise ValueError(
                        "The FAA cannot stop on the initial case snapshot alone; "
                        "retrieve at least one useful evidence source first."
                    )
                value["next_action"] = {"action": "stop", "plan": None}
                return value, notes

            if action.get("action") != "retrieve":
                raise ValueError(
                    "Analysis selected continue; next_action.action must be retrieve."
                )
            requested_lead = analysis.get("next_investigative_lead")
            if not isinstance(requested_lead, str) or not requested_lead.strip():
                raise ValueError("Continuing Analysis must provide the next lead.")

            raw_plan = action.get("plan")
            if not isinstance(raw_plan, dict):
                raise ValueError("A retrieve action must contain a plan object.")
            plan, plan_notes = self._normalize_plan(raw_plan, schemas, allowed_refs)
            notes.extend(plan_notes)
            plan = self._enforce_next_lead_handoff(
                plan, requested_lead, schemas, playbook
            )
            plan = self._enforce_lead_table_closure(plan, schemas, playbook)
            if plan.get("selected_lead") != requested_lead:
                plan["selected_lead"] = requested_lead
                plan["analysis_lead_alignment"] = (
                    "Selected lead aligned to Analysis hand-off."
                )
                notes.append("Aligned selected lead to the Analysis hand-off.")
            plan, second_notes = self._normalize_plan(plan, schemas, allowed_refs)
            notes.extend(second_notes)

            if self.schema_registry is not None:
                plan, relationship_notes = self.schema_registry.repair_plan_columns(
                    plan,
                    case_context=case_context,
                    previous_steps=previous_steps,
                    time_columns=TIME_COLUMNS,
                )
                notes.extend(relationship_notes)

            if playbook.get("alert_family") == "multi_account_device":
                device_structural_columns = {
                    "Customer_Device": [
                        "Customer_Device_ID", "Customer_ID", "Device_ID",
                        "First_seen", "Last_seen", "Link_status",
                    ],
                    "Network_Sessions": [
                        "Session_ID", "Customer_ID", "Device_ID",
                        "Session_start", "Session_end", "IP_address", "City",
                    ],
                    "Transactions": [
                        "Transaction_ID", "Customer_ID", "Session_ID",
                        "Timestamp", "Receiver_ID", "Beneficiary_ID",
                    ],
                }
                for table in plan.get("tables_to_inspect", []):
                    available_columns = {
                        item.get("name") for item in schemas.get(table, {}).get("columns", [])
                        if isinstance(item, dict)
                    }
                    selected_columns = plan.setdefault("columns_to_retrieve", {}).setdefault(table, [])
                    for column in device_structural_columns.get(table, []):
                        if column in available_columns and column not in selected_columns:
                            selected_columns.append(column)
                            notes.append(
                                f"Added {table}.{column} as a structural join/filter "
                                "field for multi-account/device evidence correlation."
                            )

            self._validate_plan(plan, schemas, allowed_refs)
            plan["schema_registry"] = self.schema_registry_info or {
                "schema_hash": getattr(self.schema_registry, "schema_hash", None)
            }
            plan["schema_normalization_notes"] = notes[-8:]
            value["next_action"] = {"action": "retrieve", "plan": plan}
            return value, notes

        def validate(value):
            if not isinstance(value, dict):
                raise ValueError("Combined FAA result must be a JSON object.")
            analysis = value.get("analysis")
            action = value.get("next_action") or {}
            if analysis.get("investigation_decision") == "stop":
                if action.get("action") != "stop":
                    raise ValueError("Stop decision/action mismatch.")
                return
            if action.get("action") != "retrieve":
                raise ValueError("Continue decision requires a retrieve action.")
            if action["plan"].get("selected_lead") != analysis.get(
                "next_investigative_lead"
            ):
                raise ValueError(
                    "Plan selected_lead must exactly match Analysis next_investigative_lead."
                )

        repair_context = (
            "CASE SNAPSHOT: " + _compact_json(case_context)
            + "\nPREVIOUS NEXT-LEAD HAND-OFF: " + _compact_json(requested_next_lead)
            + "\nCASE TIME ANCHOR: "
            + _compact_json(case_context.get("case_time_anchor") or {})
            + "\nPERSISTENT VERIFIED SCHEMA REGISTRY: "
            + _compact_json(registry_context)
            + "\nSOURCE IDS: " + _compact_json(_ids_by_table(source_records))
            + "\nRULE: Do not invent identifiers, tables, columns or relationships."
        )

        combined, info = generate_validated_json(
            self.model_client,
            f"FAA Assessment and Planning Step {step_number}",
            prompt,
            max_new_tokens=self.STEP_MAX_TOKENS,
            normalizer=normalize,
            validator=validate,
            output_contract=contract,
            repair_context=repair_context,
            concise_hint=(
                "Use one lead, 1-4 tables, <=3 findings, and short free-text fields."
            ),
            max_repair_attempts=2,
            min_output_tokens=self.STEP_MIN_OUTPUT_TOKENS,
            repair_min_output_tokens=512,
            context_safety_margin=self.STEP_CONTEXT_SAFETY_MARGIN,
        )

        if info.get("generation_budgets"):
            first_budget = info["generation_budgets"][0]
            prompt_compaction["effective_max_new_tokens"] = first_budget.get(
                "effective_max_new_tokens"
            )
            prompt_compaction["generation_prompt_tokens"] = first_budget.get(
                "prompt_tokens"
            )
        info["prompt_compaction"] = prompt_compaction
        combined["analysis"]["combined_step_generation"] = info
        if combined["next_action"]["action"] == "stop":
            return combined, info

        plan = combined["next_action"]["plan"]
        retrieval_result = self._structured_information_gathering_phase(
            case_context=case_context,
            schemas=schemas,
            previous_steps=previous_steps,
            plan=plan,
            step_number=step_number,
            playbook=playbook,
        )
        execution_holder["result"] = retrieval_result
        execution_holder["seconds"] = float(
            retrieval_result.get("execution_seconds", 0.0) or 0.0
        )
        combined["next_action"]["retrieval_request"] = retrieval_result.get(
            "retrieval_request"
        )
        combined["next_action"]["retrieval_generation"] = retrieval_result.get(
            "retrieval_generation", {}
        )
        plan["combined_step_generation"] = info
        return combined, info



class StagedFraudAnalystAssistant(SingleCallFraudAnalystAssistant):
    """Production staged FAA orchestration built on the v3.2.x safeguards.

    The legacy SingleCallFraudAnalystAssistant remains available for regression
    comparisons. This class deliberately invokes the inherited three-stage
    Planning -> Information Gathering -> Analysis orchestration.
    """

    def _preflight_case_context(self, case_context, schemas, alert_id):
        playbook = playbook_for_alert(
            (case_context.get("alert") or {}).get("Alert_type"), schemas.keys()
        )
        if playbook.get("alert_family") != "multi_account_device":
            return None
        try:
            self._bootstrap_multi_account_device_context(
                case_context=case_context,
                schemas=schemas,
                alert_id=alert_id,
            )
        except Exception as error:
            return {
                "status": "case_relationship_resolution_failure",
                "stage": "trusted_case_relationship_resolution",
                "error": f"{type(error).__name__}: {error}",
                "human_review_required": True,
            }
        resolution = case_context.get("relationship_resolution") or {}
        if resolution.get("status") == "unavailable":
            return {
                "status": "case_relationship_resolution_unavailable",
                "stage": "trusted_case_relationship_resolution",
                "error": resolution.get("reason") or "Required session/device linkage could not be resolved.",
                "human_review_required": True,
            }
        return None

    def investigate(self, alert_id, max_steps=12, faa_only=False):
        # Bypass the legacy combined Qwen assessment/planning implementation.
        if self.code_model_client is None:
            raise RuntimeError(
                "Staged production mode requires a dedicated DeepSeek retrieval client; "
                "Qwen is not used as a retrieval fallback."
            )
        return FraudAnalystAssistant.investigate(
            self,
            alert_id=alert_id,
            max_steps=max_steps,
            faa_only=faa_only,
        )
