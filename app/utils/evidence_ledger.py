"""Append-only, hash-chained evidence ledger and investigation audit trace."""

from __future__ import annotations

import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path

from app.utils.evidence_boundary import BOUNDARY_COLUMNS
from app.utils.evidence_references import TABLE_PRIMARY_KEYS


class EvidenceLedgerIntegrityError(RuntimeError):
    """Raised when an existing append-only JSONL chain has been altered."""


def _canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), default=str)


def _read_chain(path):
    previous = "0" * 64
    sequence = 0
    if not path.exists():
        return sequence, previous
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                item = json.loads(line)
            except json.JSONDecodeError as error:
                raise EvidenceLedgerIntegrityError(
                    f"Invalid JSONL at {path}:{line_number}: {error}"
                ) from error
            supplied_hash = item.pop("entry_hash", None)
            supplied_previous = item.get("previous_hash")
            if supplied_previous != previous:
                raise EvidenceLedgerIntegrityError(
                    f"Hash-chain predecessor mismatch at {path}:{line_number}."
                )
            expected = hashlib.sha256((previous + _canonical(item)).encode("utf-8")).hexdigest()
            if supplied_hash != expected:
                raise EvidenceLedgerIntegrityError(
                    f"Hash-chain digest mismatch at {path}:{line_number}."
                )
            previous = supplied_hash
            sequence = int(item.get("sequence", sequence + 1))
    return sequence, previous


class EvidenceLedger:
    """Write immutable source/fact records and a separate stage trace.

    The JSONL files are append-only. Each entry commits to the previous entry,
    making accidental edits, truncation and reordering detectable.
    """

    def __init__(self, ledger_path, trace_path=None):
        self.ledger_path = Path(ledger_path)
        self.trace_path = Path(trace_path) if trace_path else self.ledger_path.with_name("investigation_trace.jsonl")
        self.ledger_path.parent.mkdir(parents=True, exist_ok=True)
        self.trace_path.parent.mkdir(parents=True, exist_ok=True)
        self._ledger_sequence, self._ledger_hash = _read_chain(self.ledger_path)
        self._trace_sequence, self._trace_hash = _read_chain(self.trace_path)
        self._registered_source_ids = set()
        self._raw_record_count = 0
        self._derived_fact_count = 0
        if self.ledger_path.exists():
            with self.ledger_path.open("r", encoding="utf-8") as handle:
                for line in handle:
                    if not line.strip():
                        continue
                    item = json.loads(line)
                    if item.get("record_type") == "raw_source_record":
                        self._raw_record_count += 1
                        source_id = item.get("source_record_id")
                        if source_id not in (None, ""):
                            self._registered_source_ids.add(str(source_id))
                    elif item.get("record_type") == "derived_fact":
                        self._derived_fact_count += 1

    @staticmethod
    def _append(path, sequence, previous_hash, payload):
        entry = {
            "sequence": sequence + 1,
            "recorded_at_utc": datetime.now(timezone.utc).isoformat(timespec="microseconds"),
            "previous_hash": previous_hash,
            **payload,
        }
        digest = hashlib.sha256((previous_hash + _canonical(entry)).encode("utf-8")).hexdigest()
        stored = dict(entry)
        stored["entry_hash"] = digest
        with path.open("a", encoding="utf-8") as handle:
            handle.write(_canonical(stored) + "\n")
            handle.flush()
            os.fsync(handle.fileno())
        return sequence + 1, digest, digest

    def append_record(self, record_type, **payload):
        self._ledger_sequence, self._ledger_hash, digest = self._append(
            self.ledger_path,
            self._ledger_sequence,
            self._ledger_hash,
            {"record_type": record_type, **payload},
        )
        if record_type == "raw_source_record":
            self._raw_record_count += 1
        elif record_type == "derived_fact":
            self._derived_fact_count += 1
        return digest

    def append_trace(self, stage, **payload):
        self._trace_sequence, self._trace_hash, digest = self._append(
            self.trace_path,
            self._trace_sequence,
            self._trace_hash,
            {"stage": stage, **payload},
        )
        return digest

    def register_case_snapshot(self, alert, transaction, *, alert_cutoff):
        """Register the uniquely resolved alert and linked transaction snapshots."""
        registered = []
        for table, row, pk, query_name in (
            ("Fraud_Alerts", alert or {}, "Alert_ID", "case_intake_alert_lookup"),
            ("Transactions", transaction or {}, "Transaction_ID", "case_intake_transaction_lookup"),
        ):
            if not pk or not isinstance(row, dict):
                continue
            source_id = row.get(pk)
            if source_id in (None, ""):
                continue
            source_id = str(source_id)
            if source_id in self._registered_source_ids:
                continue
            time_column = BOUNDARY_COLUMNS.get(table)
            record_hash = hashlib.sha256(_canonical(row).encode("utf-8")).hexdigest()
            digest = self.append_record(
                "raw_source_record",
                source_record_id=source_id,
                source_table=table,
                primary_key_field=pk,
                record_hash=record_hash,
                event_timestamp=row.get(time_column) if time_column else None,
                time_column=time_column,
                alert_cutoff=alert_cutoff,
                step_number=0,
                query_name=query_name,
                query_spec_hash=None,
                execution_status="unique_case_lookup",
                cache_hit=False,
                retrieval_log_status="trusted_case_intake",
                source_verification="unique alert/transaction lookup with alert-transaction customer linkage validation",
            )
            self._registered_source_ids.add(source_id)
            registered.append({"source_record_id": source_id, "ledger_hash": digest})
        return registered

    def register_raw_records(
        self, evidence, *, step_number, alert_cutoff, retrieval_request=None,
        execution_log=None,
    ):
        """Register only source IDs verified by the trusted SQL executor."""
        query_by_name = {
            item.get("name"): item for item in (retrieval_request or {}).get("queries", [])
            if isinstance(item, dict)
        }
        log_by_name = {
            item.get("query_name"): item for item in (execution_log or [])
            if isinstance(item, dict)
        }
        registered = []

        def visit(item):
            if isinstance(item, dict):
                table = item.get("table")
                rows = item.get("rows")
                if isinstance(table, str) and isinstance(rows, list):
                    query_name = item.get("query_name")
                    query = query_by_name.get(query_name, {})
                    log = log_by_name.get(query_name, {})
                    ids = item.get("source_record_ids")
                    trusted = (
                        item.get("execution_status") in {"executed_with_rows", "reused_cached_rows"}
                        and isinstance(ids, list)
                        and len(ids) == len(rows)
                    )
                    if trusted:
                        pk = TABLE_PRIMARY_KEYS.get(table, "verified_source_record_id")
                        time_column = BOUNDARY_COLUMNS.get(table)
                        for index, row in enumerate(rows):
                            if not isinstance(row, dict):
                                continue
                            source_id = str(ids[index])
                            if not source_id or source_id in self._registered_source_ids:
                                continue
                            record_hash = hashlib.sha256(_canonical(row).encode("utf-8")).hexdigest()
                            entry = {
                                "record_type": "raw_source_record",
                                "source_record_id": source_id,
                                "source_table": table,
                                "primary_key_field": pk,
                                "record_hash": record_hash,
                                "event_timestamp": row.get(time_column) if time_column else None,
                                "time_column": time_column,
                                "alert_cutoff": alert_cutoff,
                                "step_number": step_number,
                                "query_name": query_name,
                                "query_spec_hash": hashlib.sha256(_canonical(query).encode("utf-8")).hexdigest() if query else None,
                                "execution_status": item.get("execution_status"),
                                "cache_hit": bool(item.get("cache_hit")),
                                "retrieval_log_status": log.get("status"),
                            }
                            digest = self.append_record(**entry)
                            self._registered_source_ids.add(source_id)
                            registered.append({"source_record_id": source_id, "ledger_hash": digest})
                for key, child in item.items():
                    if key not in {"rows", "source_record_ids"} and isinstance(child, (dict, list, tuple)):
                        visit(child)
            elif isinstance(item, (list, tuple)):
                for child in item:
                    visit(child)

        visit(evidence)
        return registered

    def register_derived_facts(self, facts, *, step_number, source_records_by_table, alert_cutoff):
        """Register reproducible Python-derived metrics with source lineage."""
        registered = []
        for table, summary in (facts or {}).get("tables", {}).items():
            source_ids = sorted(set(source_records_by_table.get(table, [])))
            if not source_ids:
                continue
            metrics = {
                "row_count": summary.get("row_count"),
                "interval_count": summary.get("interval_count"),
                "interval_minutes_summary": summary.get("interval_minutes_summary"),
                "amount_facts": summary.get("amount_facts"),
            }
            for metric_name, value in metrics.items():
                if value is None:
                    continue
                fact_payload = {
                    "source_table": table,
                    "metric_name": metric_name,
                    "value": value,
                    "method": "app.utils.fact_calculations.compute_deterministic_facts",
                    "contributing_source_record_ids": source_ids,
                    "step_number": step_number,
                    "alert_cutoff": alert_cutoff,
                    "scope_warning": (facts or {}).get("warning"),
                }
                fact_id = "FACT_" + hashlib.sha256(_canonical(fact_payload).encode("utf-8")).hexdigest()[:20]
                digest = self.append_record(
                    "derived_fact",
                    fact_id=fact_id,
                    **fact_payload,
                )
                registered.append({"fact_id": fact_id, "ledger_hash": digest})

        query_status_by_name = {
            item.get("query_name"): item.get("status")
            for item in (facts or {}).get("query_status", []) or []
            if isinstance(item, dict)
        }
        for metric in (facts or {}).get("transaction_velocity", []) or []:
            source_ids = sorted(set(metric.get("source_record_ids") or []))
            query_status = query_status_by_name.get(metric.get("query_name"))
            verified_empty = query_status in {"executed_empty", "reused_cached_empty"}
            if not source_ids and not verified_empty:
                continue
            fact_payload = {
                "source_table": "Transactions",
                "metric_name": "transaction_velocity",
                "value": metric,
                "method": "unique Transaction_ID count divided by exact window duration in hours",
                "contributing_source_record_ids": source_ids,
                "supporting_query_name": metric.get("query_name"),
                "supporting_query_status": query_status,
                "step_number": step_number,
                "alert_cutoff": alert_cutoff,
            }
            fact_id = "FACT_" + hashlib.sha256(_canonical(fact_payload).encode("utf-8")).hexdigest()[:20]
            digest = self.append_record("derived_fact", fact_id=fact_id, **fact_payload)
            registered.append({"fact_id": fact_id, "ledger_hash": digest})
        return registered

    def paths(self):
        return {
            "evidence_ledger_path": str(self.ledger_path),
            "diagnostic_trace_path": str(self.trace_path),
            "evidence_ledger_record_count": self._ledger_sequence,
            "evidence_ledger_raw_record_count": self._raw_record_count,
            "evidence_ledger_derived_fact_count": self._derived_fact_count,
            "investigation_trace_event_count": self._trace_sequence,
        }
