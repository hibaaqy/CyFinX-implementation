"""Persistent, live-verified schema and relationship registry for CyFinX.

The registry stores the operational table/column/PK/FK catalogue outside the
read-only database mount. Relationships are accepted only when they are
present in SQLite metadata or declared by the project's SQLAlchemy models and
both endpoints exist in the live operational database. No name-only joins are
silently promoted to trusted relationships.
"""

from __future__ import annotations

import hashlib
import json
import os
import sqlite3
from collections import deque
from copy import deepcopy
from datetime import datetime, timezone
from pathlib import Path


REGISTRY_VERSION = 1


class SchemaRegistryError(ValueError):
    """Raised when the live operational schema cannot be safely registered."""


def _quote(name: str) -> str:
    return '"' + str(name).replace('"', '""') + '"'


def _json_hash(value) -> str:
    payload = json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":"),
        default=str,
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _scalar(value):
    return isinstance(value, (str, int, float)) and not isinstance(value, bool)


class SchemaRegistry:
    """Live schema snapshot plus verified relationship graph and plan repair."""

    def __init__(self, payload, *, registry_path=None, cache_hit=False):
        self.payload = payload
        self.registry_path = Path(registry_path) if registry_path else None
        self.cache_hit = bool(cache_hit)
        self.schemas = deepcopy(payload.get("tables", {}))
        self.relationships = deepcopy(payload.get("relationships", []))
        self.schema_hash = payload.get("schema_hash")
        self.persisted = bool(payload.get("persisted", True))

    @classmethod
    def load_or_build(
        cls,
        db_path,
        *,
        allowed_tables,
        model_metadata=None,
        registry_path=None,
    ):
        db_path = Path(db_path).expanduser().resolve()
        if not db_path.is_file():
            raise SchemaRegistryError(f"Operational database not found: {db_path}")

        if registry_path is None:
            explicit = os.getenv("CYFINX_SCHEMA_REGISTRY_PATH")
            if explicit:
                registry_path = Path(explicit).expanduser()
            else:
                data_root = Path(
                    os.getenv("CYFINX_DATA_DIR", str(db_path.parent.parent))
                ).expanduser()
                registry_path = data_root / "schema" / "operational_schema_registry.json"
        registry_path = Path(registry_path).expanduser()
        if not registry_path.is_absolute():
            registry_path = Path.cwd() / registry_path

        signature = cls._database_signature(db_path)
        try:
            if registry_path.is_file():
                cached = json.loads(registry_path.read_text(encoding="utf-8"))
                if (
                    cached.get("registry_version") == REGISTRY_VERSION
                    and cached.get("database_signature") == signature
                    and cached.get("tables")
                    and cached.get("relationships") is not None
                    and cached.get("schema_hash")
                ):
                    return cls(
                        cached, registry_path=registry_path, cache_hit=True
                    )
        except (OSError, ValueError, TypeError):
            pass

        schemas, relationships = cls._introspect(
            db_path,
            allowed_tables=allowed_tables,
            model_metadata=model_metadata,
        )
        schema_core = {
            "tables": schemas,
            "relationships": relationships,
        }
        payload = {
            "registry_version": REGISTRY_VERSION,
            "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "database_signature": signature,
            "database_name": db_path.name,
            "tables": schemas,
            "relationships": relationships,
            "schema_hash": _json_hash(schema_core),
            "relationship_policy": (
                "Only live SQLite foreign keys or validated SQLAlchemy model foreign "
                "keys are trusted. Similar column names alone are not join authority."
            ),
        }

        persisted = False
        payload["persisted"] = True
        try:
            registry_path.parent.mkdir(parents=True, exist_ok=True)
            temporary = registry_path.with_suffix(registry_path.suffix + ".tmp")
            temporary.write_text(
                json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"
            )
            temporary.replace(registry_path)
            persisted = True
        except OSError:
            # The in-memory registry remains usable; persistence is reported.
            pass

        payload["persisted"] = persisted
        return cls(payload, registry_path=registry_path, cache_hit=False)

    @staticmethod
    def _database_signature(db_path):
        stat = db_path.stat()
        uri = db_path.as_uri() + "?mode=ro"
        with sqlite3.connect(uri, uri=True, timeout=30) as connection:
            connection.execute("PRAGMA query_only = ON")
            schema_version = int(connection.execute("PRAGMA schema_version").fetchone()[0])
        return {
            "path": str(db_path),
            "size_bytes": int(stat.st_size),
            "mtime_ns": int(stat.st_mtime_ns),
            "sqlite_schema_version": schema_version,
        }

    @classmethod
    def _introspect(cls, db_path, *, allowed_tables, model_metadata=None):
        allowed = set(allowed_tables or [])
        if not allowed:
            raise SchemaRegistryError("The operational table allowlist is empty.")

        uri = Path(db_path).resolve().as_uri() + "?mode=ro"
        schemas = {}
        relationships = {}
        with sqlite3.connect(uri, uri=True, timeout=30) as connection:
            connection.row_factory = sqlite3.Row
            connection.execute("PRAGMA query_only = ON")
            actual_tables = {
                row[0] for row in connection.execute(
                    "SELECT name FROM sqlite_master WHERE type='table'"
                ).fetchall()
            }
            missing = sorted(allowed - actual_tables)
            if missing:
                raise SchemaRegistryError(
                    "Operational DB is missing registered tables: " + str(missing)
                )

            for table in sorted(allowed):
                info = connection.execute(
                    f"PRAGMA table_info({_quote(table)})"
                ).fetchall()
                if not info:
                    raise SchemaRegistryError(
                        f"Table {table} exists but exposes no columns."
                    )
                columns = [
                    {
                        "name": row["name"],
                        "type": row["type"] or "",
                        "primary_key": bool(row["pk"]),
                        "primary_key_position": int(row["pk"] or 0),
                        "nullable": not bool(row["notnull"]) and not bool(row["pk"]),
                    }
                    for row in info
                ]
                schemas[table] = {
                    "table": table,
                    "columns": columns,
                    "primary_key": [
                        item["name"] for item in sorted(
                            (c for c in columns if c["primary_key"]),
                            key=lambda c: c["primary_key_position"],
                        )
                    ],
                    "foreign_keys": [],
                }
                fk_rows = connection.execute(
                    f"PRAGMA foreign_key_list({_quote(table)})"
                ).fetchall()
                for row in fk_rows:
                    edge = {
                        "from_table": table,
                        "from_column": row["from"],
                        "to_table": row["table"],
                        "to_column": row["to"],
                        "source": "sqlite_foreign_key",
                    }
                    cls._add_relationship(relationships, edge)

        # SQLite files imported through pandas/to_sql sometimes omit physical
        # FK declarations. Use the project's declared model FKs only after
        # checking both endpoints against the actual live DB columns.
        if model_metadata is not None:
            for model_table in model_metadata.tables.values():
                source_table = model_table.name
                if source_table not in schemas:
                    continue
                source_columns = {c["name"] for c in schemas[source_table]["columns"]}
                for column in model_table.columns:
                    if column.name not in source_columns:
                        continue
                    for foreign_key in column.foreign_keys:
                        try:
                            target = foreign_key.column
                            target_table = target.table.name
                            target_column = target.name
                        except Exception:
                            target_fullname = str(foreign_key.target_fullname)
                            if "." not in target_fullname:
                                continue
                            target_table, target_column = target_fullname.rsplit(".", 1)
                        if target_table not in schemas:
                            continue
                        target_columns = {
                            c["name"] for c in schemas[target_table]["columns"]
                        }
                        if target_column not in target_columns:
                            continue
                        cls._add_relationship(relationships, {
                            "from_table": source_table,
                            "from_column": column.name,
                            "to_table": target_table,
                            "to_column": target_column,
                            "source": "validated_sqlalchemy_model_fk",
                        })

        relationship_list = sorted(
            relationships.values(),
            key=lambda edge: (
                edge["from_table"], edge["from_column"],
                edge["to_table"], edge["to_column"], edge["source"],
            ),
        )
        for table, schema in schemas.items():
            schema["foreign_keys"] = [
                {
                    "column": edge["from_column"],
                    "referenced_table": edge["to_table"],
                    "referenced_column": edge["to_column"],
                    "source": edge["source"],
                }
                for edge in relationship_list
                if edge["from_table"] == table
            ]
        return schemas, relationship_list

    @staticmethod
    def _add_relationship(target, edge):
        key = (
            edge["from_table"], edge["from_column"],
            edge["to_table"], edge["to_column"],
        )
        current = target.get(key)
        if current is None or (
            current.get("source") != "sqlite_foreign_key"
            and edge.get("source") == "sqlite_foreign_key"
        ):
            target[key] = dict(edge)

    def registry_info(self):
        signature = self.payload.get("database_signature", {})
        return {
            "registry_version": self.payload.get("registry_version"),
            "schema_hash": self.schema_hash,
            "table_count": len(self.schemas),
            "relationship_count": len(self.relationships),
            "cache_hit": self.cache_hit,
            "persisted": bool(self.payload.get("persisted", True)),
            "registry_path": str(self.registry_path) if self.registry_path else None,
            "database_name": self.payload.get("database_name"),
            "database_schema_version": signature.get("sqlite_schema_version"),
            "relationship_policy": self.payload.get("relationship_policy"),
        }

    def prompt_context(self, tables=None):
        selected = set(tables or self.schemas.keys())
        table_context = {}
        for table in sorted(selected):
            schema = self.schemas.get(table)
            if not schema:
                continue
            table_context[table] = {
                "columns": [c["name"] for c in schema.get("columns", [])],
                "primary_key": list(schema.get("primary_key", [])),
                "foreign_keys": list(schema.get("foreign_keys", [])),
            }
        relationships = [
            edge for edge in self.relationships
            if edge["from_table"] in selected or edge["to_table"] in selected
        ]
        return {
            "registry_version": self.payload.get("registry_version"),
            "schema_hash": self.schema_hash,
            "tables": table_context,
            "relationships": relationships,
            "rule": (
                "A column belongs only to the table listed in the registry. "
                "Use an explicit relationship path and separate table queries; "
                "never invent a join from similarly named fields."
            ),
        }

    def relationship_paths(self, source_table, target_table, *, max_hops=3):
        """Return shortest verified FK paths, in source-to-target direction."""
        if source_table == target_table:
            return [[]]
        adjacency = {table: [] for table in self.schemas}
        for edge in self.relationships:
            adjacency.setdefault(edge["from_table"], []).append((
                edge["to_table"], edge["from_column"], edge["to_column"], edge
            ))
            adjacency.setdefault(edge["to_table"], []).append((
                edge["from_table"], edge["to_column"], edge["from_column"], edge
            ))
        queue = deque([(source_table, [])])
        shortest = None
        paths = []
        visited_depth = {source_table: 0}
        while queue:
            table, path = queue.popleft()
            depth = len(path)
            if shortest is not None and depth >= shortest:
                continue
            if depth >= max_hops:
                continue
            for next_table, from_column, to_column, original in adjacency.get(table, []):
                step = {
                    "from_table": table,
                    "from_column": from_column,
                    "to_table": next_table,
                    "to_column": to_column,
                    "relationship_source": original.get("source"),
                }
                new_path = path + [step]
                if next_table == target_table:
                    shortest = len(new_path) if shortest is None else min(shortest, len(new_path))
                    if len(new_path) == shortest:
                        paths.append(new_path)
                    continue
                next_depth = len(new_path)
                if next_depth <= visited_depth.get(next_table, max_hops + 1):
                    visited_depth[next_table] = next_depth
                    queue.append((next_table, new_path))
        # Deduplicate equivalent paths reached from duplicate FK declarations.
        unique = {}
        for path in paths:
            key = json.dumps(path, sort_keys=True)
            unique[key] = path
        return list(unique.values())

    @staticmethod
    def _known_values(case_context, previous_steps, column):
        found = []

        def visit(item):
            if isinstance(item, dict):
                for key, value in item.items():
                    if key == column and _scalar(value):
                        text = str(value).strip()
                        if text and text not in found:
                            found.append(value)
                    if isinstance(value, (dict, list, tuple)):
                        visit(value)
            elif isinstance(item, (list, tuple)):
                for child in item:
                    visit(child)

        visit(case_context or {})
        visit(previous_steps or [])
        return found

    def repair_plan_columns(
        self,
        plan,
        *,
        case_context=None,
        previous_steps=None,
        time_columns=None,
        max_relationship_hops=3,
    ):
        """Move a misplaced requested field to its unique nearest related table.

        The repair is permitted only when a unique shortest FK path exists and
        the first join key is already known from the case or earlier evidence.
        It adds every intermediate table and join column to the plan allowlist.
        """
        plan = deepcopy(plan)
        tables = list(plan.get("tables_to_inspect") or [])
        columns = deepcopy(plan.get("columns_to_retrieve") or {})
        if not isinstance(columns, dict):
            return plan, []
        time_columns = time_columns or {}
        notes = []
        repairs = list(plan.get("schema_relationship_repairs") or [])

        for source_table in list(tables):
            if source_table not in self.schemas:
                continue
            requested = columns.get(source_table, [])
            if isinstance(requested, str):
                requested = [requested]
            if not isinstance(requested, list):
                requested = []
            valid_source_columns = {c["name"] for c in self.schemas[source_table]["columns"]}
            for column in list(requested):
                if column in valid_source_columns:
                    continue
                candidates = []
                for target_table, target_schema in self.schemas.items():
                    if target_table == source_table:
                        continue
                    target_columns = {c["name"] for c in target_schema["columns"]}
                    if column not in target_columns:
                        continue
                    paths = self.relationship_paths(
                        source_table, target_table, max_hops=max_relationship_hops
                    )
                    if paths:
                        candidates.append((len(paths[0]), target_table, paths))
                if not candidates:
                    raise SchemaRegistryError(
                        f"{source_table}.{column} is not a live column and no "
                        "verified related table contains that field."
                    )
                nearest_distance = min(item[0] for item in candidates)
                nearest = [item for item in candidates if item[0] == nearest_distance]
                if len(nearest) != 1 or len(nearest[0][2]) != 1:
                    raise SchemaRegistryError(
                        f"Cannot uniquely resolve {source_table}.{column}; "
                        f"nearest related candidates: {[item[1] for item in nearest]}."
                    )
                _, target_table, paths = nearest[0]
                path = paths[0]
                first_join = path[0]
                known_values = self._known_values(
                    case_context, previous_steps, first_join["from_column"]
                )
                if not known_values:
                    raise SchemaRegistryError(
                        f"Cannot safely move {source_table}.{column} to {target_table}.{column}: "
                        f"no known value for join key {source_table}.{first_join['from_column']}."
                    )

                requested.remove(column)
                columns[source_table] = requested

                path_tables = [source_table] + [edge["to_table"] for edge in path]
                for table in path_tables:
                    if table not in tables:
                        tables.append(table)
                    columns.setdefault(table, [])
                    if not isinstance(columns[table], list):
                        columns[table] = [columns[table]] if columns[table] else []

                target_columns = columns[target_table]
                target_available = {
                    c["name"] for c in self.schemas[target_table]["columns"]
                }
                structural = list(self.schemas[target_table].get("primary_key", []))
                if time_columns.get(target_table) in target_available:
                    structural.append(time_columns[target_table])
                for fk in self.schemas[target_table].get("foreign_keys", []):
                    structural.append(fk["column"])
                for edge in path:
                    if edge["from_table"] == target_table:
                        structural.append(edge["from_column"])
                    if edge["to_table"] == target_table:
                        structural.append(edge["to_column"])
                for candidate_column in structural + [column]:
                    if candidate_column in target_available and candidate_column not in target_columns:
                        target_columns.append(candidate_column)

                # Ensure every edge column is present at both ends of the path.
                for edge in path:
                    for table, join_column in (
                        (edge["from_table"], edge["from_column"]),
                        (edge["to_table"], edge["to_column"]),
                    ):
                        available = {
                            c["name"] for c in self.schemas[table]["columns"]
                        }
                        if join_column in available and join_column not in columns[table]:
                            columns[table].append(join_column)

                repair = {
                    "requested_field": f"{source_table}.{column}",
                    "resolved_field": f"{target_table}.{column}",
                    "relationship_path": path,
                    "filter_join_column": first_join["from_column"],
                    "filter_join_value_available": True,
                    "known_join_value_count": len(known_values),
                    "instruction": (
                        f"Query {target_table}.{column} separately; filter "
                        f"{target_table}.{first_join['to_column']} using known "
                        f"{source_table}.{first_join['from_column']} values."
                    ),
                }
                repairs.append(repair)
                notes.append(
                    f"Resolved invalid {source_table}.{column} to "
                    f"{target_table}.{column} through "
                    + " -> ".join(
                        f"{edge['from_table']}.{edge['from_column']}="
                        f"{edge['to_table']}.{edge['to_column']}"
                        for edge in path
                    )
                )

        plan["tables_to_inspect"] = tables
        plan["columns_to_retrieve"] = columns
        if repairs:
            plan["schema_relationship_repairs"] = repairs
        plan["schema_registry_hash"] = self.schema_hash
        return plan, notes
