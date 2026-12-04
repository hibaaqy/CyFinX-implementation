"""Table-aware, source-grounded evidence references for CyFinX.

A *source record ID* is the primary-key value of a row that was actually
retrieved from an operational table (for example ``Transaction_ID`` in a
``Transactions`` row, or ``Biometric_event_ID`` in a ``Biometric_Logs`` row).

Every other ``*_ID`` value is treated as a *relationship/filter identifier*:
a foreign key (``Transaction_ID`` inside a ``Biometric_Logs`` row), an entity
identifier used to join or filter (``Device_ID``, ``Session_ID``), or a
customer identifier. Relationship identifiers are preserved so agents can use
them for joins and filters, but they are not evidence citations unless the
referenced row itself was retrieved.

``Customer_ID``, ``Case_ID``, ``Receiver_ID`` and ``Beneficiary_customer_ID``
are never evidence references.

For live structured-query results, the trusted executor's
``source_record_ids`` are authoritative because it verifies primary keys
against the current SQLite schema. Older/untyped evidence objects fall back to
the SQLAlchemy operational schema in :mod:`app.database.models`.
"""

from collections import OrderedDict
from collections.abc import Mapping
import re

from app.database.models import Base

# Identifiers that are entity/customer/case identifiers, never source records.
EXCLUDED_REFERENCE_FIELDS = frozenset({
    "Case_ID", "Customer_ID", "Receiver_ID", "Beneficiary_customer_ID",
})


def _schema_maps():
    primary_keys, columns, foreign_keys = {}, {}, {}
    for table in Base.metadata.sorted_tables:
        pk_columns = [column.name for column in table.primary_key.columns]
        if len(pk_columns) == 1:
            primary_keys[table.name] = pk_columns[0]
        columns[table.name] = frozenset(column.name for column in table.columns)
        foreign_keys[table.name] = frozenset(
            column.name for column in table.columns if column.foreign_keys
        )
    return primary_keys, columns, foreign_keys


TABLE_PRIMARY_KEYS, TABLE_COLUMNS, TABLE_FOREIGN_KEYS = _schema_maps()

# Tables whose primary key is excluded from citation entirely.
_EXCLUDED_TABLES = frozenset(
    table for table, pk in TABLE_PRIMARY_KEYS.items()
    if pk in EXCLUDED_REFERENCE_FIELDS
)

# Entity tables: their identifiers are routinely used as join/filter values
# (Device_ID, Session_ID, Agent_ID, Beneficiary_ID). Outside a typed query
# result, a bare identifier from these tables is only treated as a source
# record when the row also carries a descriptive column of that table.
ENTITY_TABLES = frozenset({
    "Devices", "Network_Sessions", "Agent_Retailers", "Beneficiaries",
})

# Event/record tables: their primary keys identify one recorded event.
EVENT_TABLES = frozenset(
    table for table in TABLE_PRIMARY_KEYS
    if table not in ENTITY_TABLES and table not in _EXCLUDED_TABLES
)

_PK_TO_TABLE = {pk: table for table, pk in TABLE_PRIMARY_KEYS.items()}

# Derived summaries sometimes store lists of event IDs under keys such as
# "transaction_ids" or "Auth_event_IDs". Accept these only for event tables.
_EVENT_LIST_KEYS = {
    re.sub(r"_id$", "", TABLE_PRIMARY_KEYS[table].lower()): table
    for table in EVENT_TABLES
}
_LIST_KEY_PATTERN = re.compile(r"^(?P<stem>[a-z_]+?)_?ids?(?:_list)?$")

AUTHENTICATION_TABLES = frozenset({"Authentication_Logs", "Biometric_Logs"})


def _scalar_identifier(value):
    if isinstance(value, bool) or not isinstance(value, (str, int)):
        return None
    text = str(value).strip()
    return text or None


def _descriptive_columns(table):
    pk = TABLE_PRIMARY_KEYS.get(table)
    return TABLE_COLUMNS[table] - TABLE_FOREIGN_KEYS[table] - {pk}


def infer_row_tables(row):
    """Infer which table(s) an untyped row is a record of.

    Candidates are tables whose primary-key column is present. A candidate is
    dropped when its key is merely a foreign key of another candidate (for
    example Transaction_ID inside a Biometric_Logs row). Entity tables also
    need at least one descriptive column of that table.
    """
    keys = set(row)
    candidates = [
        table for table, pk in TABLE_PRIMARY_KEYS.items()
        if pk in keys and table not in _EXCLUDED_TABLES
    ]
    resolved = []
    for table in candidates:
        pk = TABLE_PRIMARY_KEYS[table]
        is_foreign_elsewhere = any(
            other != table and pk in TABLE_FOREIGN_KEYS[other]
            for other in candidates
        )
        if is_foreign_elsewhere:
            continue
        if table in ENTITY_TABLES and not (keys & _descriptive_columns(table)):
            continue
        resolved.append(table)
    return resolved


def extract_source_records(value, *, max_items=None):
    """Return source IDs from trusted live query results or legacy typed rows."""
    found = OrderedDict()

    def add(identifier, table, field):
        if identifier and identifier not in found:
            found[identifier] = {"table": table, "field": field}

    def visit_row(row, table):
        pk = TABLE_PRIMARY_KEYS.get(table)
        if pk and table not in _EXCLUDED_TABLES:
            add(_scalar_identifier(row.get(pk)), table, pk)

    def visit(item, typed_table=None):
        if isinstance(item, Mapping):
            table = item.get("table")
            records = item.get("rows") if isinstance(table, str) else None
            if isinstance(records, list):
                # The trusted executor verifies row primary keys against the
                # live SQLite schema and publishes the resulting IDs here.
                # Prefer those IDs over static ORM metadata: v3.2.x can run
                # against a live schema whose PK definition differs from the
                # original SQLAlchemy model metadata.
                verified_ids = item.get("source_record_ids")
                verified_status = item.get("execution_status")
                verified_source_ids = (
                    isinstance(verified_ids, list)
                    and verified_status in {
                        "executed_with_rows", "reused_cached_rows"
                    }
                    and len(verified_ids) == len(records)
                    and all(_scalar_identifier(value) for value in verified_ids)
                )
                if verified_source_ids:
                    pk_fields = item.get("source_primary_key_fields")
                    if isinstance(pk_fields, list) and len(pk_fields) == 1:
                        field = str(pk_fields[0])
                    elif isinstance(pk_fields, list) and len(pk_fields) > 1:
                        field = "composite:" + "+".join(str(value) for value in pk_fields)
                    else:
                        field = TABLE_PRIMARY_KEYS.get(
                            table, "verified_source_record_id"
                        )
                    for identifier in verified_ids:
                        add(_scalar_identifier(identifier), table, field)
                elif table in TABLE_COLUMNS:
                    # Compatibility path for older evidence objects and tests
                    # that do not include executor verification metadata.
                    for row in records:
                        if isinstance(row, Mapping):
                            visit_row(row, table)

                for row in records:
                    if isinstance(row, Mapping):
                        for child in row.values():
                            if isinstance(child, (Mapping, list, tuple)):
                                visit(child)
                for key, child in item.items():
                    if key not in ("rows", "results"):
                        # source_record_ids are already handled above and are
                        # not recursively interpreted as arbitrary identifiers.
                        if key == "source_record_ids":
                            continue
                        visit(child)
                return

            # Aggregate result sets do not represent source records.
            if isinstance(table, str) and table in TABLE_COLUMNS:
                aggregate_results = item.get("results")
                if isinstance(aggregate_results, list):
                    for row in aggregate_results:
                        if isinstance(row, Mapping):
                            for child in row.values():
                                if isinstance(child, (Mapping, list, tuple)):
                                    visit(child)
                    for key, child in item.items():
                        if key not in ("rows", "results", "source_record_ids"):
                            visit(child)
                    return

            for table_name in infer_row_tables(item):
                visit_row(item, table_name)
            for key, child in item.items():
                key_text = str(key)
                match = _LIST_KEY_PATTERN.match(key_text.lower())
                if match and isinstance(child, (list, tuple)):
                    stem = match.group("stem").rstrip("_")
                    table_name = _EVENT_LIST_KEYS.get(stem)
                    if table_name:
                        for element in child:
                            add(
                                _scalar_identifier(element),
                                table_name,
                                TABLE_PRIMARY_KEYS[table_name],
                            )
                        continue
                if isinstance(child, (Mapping, list, tuple)):
                    visit(child)
        elif isinstance(item, (list, tuple)):
            for child in item:
                visit(child)

    visit(value)
    if max_items is not None:
        return OrderedDict(list(found.items())[:max_items])
    return found


def extract_record_identifiers(value, *, max_items=None):
    """Return distinct source record IDs (primary keys of retrieved rows).

    Foreign keys, Device/Session filter values, Customer_ID, Case_ID,
    Receiver_ID and Beneficiary_customer_ID are not returned.
    """
    return list(extract_source_records(value, max_items=max_items))


def extract_relationship_identifiers(value, *, max_items_per_field=20):
    """Return ``{field: [ids]}`` for ``*_ID`` values that are not source records.

    Excluded customer/case/receiver identifiers are omitted entirely; they are
    filter values only and are not echoed into prompts as citable values.
    """
    sources = extract_source_records(value)
    relationships = OrderedDict()

    def visit(item):
        if isinstance(item, Mapping):
            for key, child in item.items():
                key_text = str(key)
                if key_text.endswith("_ID") and key_text not in EXCLUDED_REFERENCE_FIELDS:
                    identifier = _scalar_identifier(child)
                    if identifier and identifier not in sources:
                        bucket = relationships.setdefault(key_text, [])
                        if identifier not in bucket and len(bucket) < max_items_per_field:
                            bucket.append(identifier)
                if isinstance(child, (Mapping, list, tuple)):
                    visit(child)
        elif isinstance(item, (list, tuple)):
            for child in item:
                visit(child)

    visit(value)
    return relationships


def explain_invalid_reference(reference, source_records, relationship_ids=None):
    """Return a short, specific reason why ``reference`` is not citable."""
    for field, values in (relationship_ids or {}).items():
        if reference in values:
            return (
                f"{reference} appears only as a {field} relationship/filter value; "
                "it is not a retrieved source record. Cite the primary-key ID of "
                "the retrieved row that shows the relationship."
            )
    if reference in source_records:
        return f"{reference} is a valid source record."
    return f"{reference} does not appear as a source record ID in the retrieved evidence."


def is_authentication_record(reference, source_records):
    """True when the cited source record is an authentication/biometric event."""
    info = source_records.get(reference)
    return bool(info) and info.get("table") in AUTHENTICATION_TABLES
