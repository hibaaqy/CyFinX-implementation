"""Structured evidence provenance for legitimacy support.

Every citable identifier is classified by WHERE it came from, never by how a
finding is worded:

* ``authentication`` - a record of Authentication_Logs or Biometric_Logs.
  It shows that a credential/biometric was presented, not who presented it.
* ``subject`` - the alert itself or the alerted transaction. A record cannot
  vouch for its own legitimacy.
* ``independent`` - any other retrieved source record (prior transactions,
  device links, sessions, beneficiaries, KYC records, complaints, ...).
* ``unknown`` - not a retrieved source record (cannot support anything).

Rule: legitimacy support requires at least one ``independent`` citation.
Mixed citations such as ``[AUTH..., <alerted Transaction_ID>]`` therefore do
not qualify. For identity-reverification alerts, identity legitimacy also
requires a ``KYC_records`` citation, because only KYC records show a
re-verification outcome.
"""

import re

from app.utils.evidence_references import AUTHENTICATION_TABLES, extract_source_records

IDENTITY_TABLES = frozenset({"KYC_records"})

AUTHENTICATION = "authentication"
SUBJECT = "subject"
INDEPENDENT = "independent"
UNKNOWN = "unknown"

_TOKEN = re.compile(r"[A-Za-z0-9][A-Za-z0-9_\-]*")


def subject_ids(alert=None, transaction=None):
    ids = set()
    for row, field in ((alert, "Alert_ID"), (alert, "Transaction_ID"),
                       (transaction, "Transaction_ID")):
        value = (row or {}).get(field) if isinstance(row, dict) else None
        if value not in (None, ""):
            ids.add(str(value))
    return ids


def requires_identity_provenance(alert_type):
    from app.agents.investigation_playbooks import classify_alert_type

    return classify_alert_type(alert_type) == "identity_reverification"


def classify_reference(ref, source_records, subjects=()):
    if ref in subjects:
        return SUBJECT
    info = source_records.get(ref)
    if not info:
        return UNKNOWN
    if info.get("table") in AUTHENTICATION_TABLES:
        return AUTHENTICATION
    return INDEPENDENT


def legitimacy_support(refs, source_records, subjects=(), require_identity=False):
    """Return a provenance dict saying whether ``refs`` can support legitimacy."""
    categories = {ref: classify_reference(ref, source_records, subjects) for ref in refs}
    tables = sorted({
        (source_records.get(ref) or {}).get("table")
        for ref in refs if source_records.get(ref)
    } - {None})
    independent = [r for r, c in categories.items() if c == INDEPENDENT]
    supported = bool(independent)
    reason = None
    if not supported:
        present = sorted(set(categories.values()))
        reason = (
            "No independent (non-authentication, non-subject) source record; "
            f"citations are only: {', '.join(present) or 'none'}."
        )
    elif require_identity and not (set(tables) & IDENTITY_TABLES):
        supported = False
        reason = (
            "Identity legitimacy requires a KYC_records source record; "
            "authentication or transaction records do not show re-verification."
        )
    return {
        "categories": categories,
        "tables": tables,
        "independent_refs": independent,
        "supports_legitimacy": supported,
        "reason": reason,
    }


def build_provenance_index(evidence_manifest, alert=None, transaction=None,
                           case_context=None):
    """Index every citable ID (source records and STEP evidence IDs)."""
    subjects = subject_ids(alert, transaction)
    records = {}
    if case_context is not None:
        records.update(extract_source_records(case_context))
    for row in (alert, transaction):
        if isinstance(row, dict):
            records.update(extract_source_records(row))
    index = {}
    for item in evidence_manifest or []:
        item_records = extract_source_records(item.get("payload"))
        records.update(item_records)
        categories = sorted({
            classify_reference(ref, item_records, subjects) for ref in item_records
        })
        index[item["evidence_id"]] = {
            "kind": "evidence_item",
            "source_record_ids": list(item_records),
            "tables": sorted({info["table"] for info in item_records.values()}),
            "categories": categories,
        }
    for ref, info in records.items():
        index[ref] = {
            "kind": "source_record",
            "tables": [info.get("table")],
            "categories": [classify_reference(ref, records, subjects)],
        }
    return {
        "subjects": sorted(subjects),
        "requires_identity_provenance": requires_identity_provenance(
            (alert or {}).get("Alert_type") if isinstance(alert, dict) else None
        ),
        "index": index,
    }


def cited_ids(text, provenance):
    """Exact identifier tokens in ``text`` that exist in the provenance index."""
    index = (provenance or {}).get("index", {})
    seen = []
    for token in _TOKEN.findall(str(text)):
        if token in index and token not in seen:
            seen.append(token)
    return seen


def item_support(text, provenance, require_identity=False):
    """Structured support assessment for one Detective evidence entry."""
    index = (provenance or {}).get("index", {})
    ids = cited_ids(text, provenance)
    categories, tables = set(), set()
    for identifier in ids:
        entry = index[identifier]
        categories.update(entry.get("categories", []))
        tables.update(t for t in entry.get("tables", []) if t)
    independent = INDEPENDENT in categories
    identity_ok = (not require_identity) or bool(tables & IDENTITY_TABLES)
    return {
        "cited_ids": ids,
        "categories": sorted(categories),
        "tables": sorted(tables),
        "verifiable": bool(ids),
        "independent": independent,
        "supports_legitimacy": independent and identity_ok,
    }
