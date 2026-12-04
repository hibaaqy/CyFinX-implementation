import sqlite3
from pathlib import Path

import pytest

from app.database.models import Base
from app.database.schema_registry import SchemaRegistry
from app.tools import code_execution_tool


@pytest.fixture
def operational_db(tmp_path):
    path = tmp_path / "operational.db"
    connection = sqlite3.connect(path)
    connection.executescript(
        """
        CREATE TABLE Devices (
            Device_ID TEXT PRIMARY KEY,
            Device_type TEXT
        );
        CREATE TABLE Network_Sessions (
            Session_ID TEXT PRIMARY KEY,
            Customer_ID TEXT,
            Device_ID TEXT,
            Session_start TEXT,
            FOREIGN KEY(Device_ID) REFERENCES Devices(Device_ID)
        );
        CREATE TABLE Transactions (
            Transaction_ID TEXT PRIMARY KEY,
            Customer_ID TEXT,
            Session_ID TEXT,
            Timestamp TEXT,
            Amount REAL,
            FOREIGN KEY(Session_ID) REFERENCES Network_Sessions(Session_ID)
        );
        """
    )
    connection.commit()
    connection.close()
    return path


def _build_registry(db_path, registry_path):
    return SchemaRegistry.load_or_build(
        db_path,
        allowed_tables=["Transactions", "Network_Sessions", "Devices"],
        model_metadata=Base.metadata,
        registry_path=registry_path,
    )


def test_schema_catalog_is_persisted_and_reused(operational_db, tmp_path):
    registry_path = tmp_path / "schema" / "operational_schema_registry.json"
    first = _build_registry(operational_db, registry_path)
    assert registry_path.is_file()
    assert first.cache_hit is False
    assert "Device_ID" in {
        column["name"] for column in first.schemas["Network_Sessions"]["columns"]
    }
    assert any(
        edge["from_table"] == "Transactions"
        and edge["from_column"] == "Session_ID"
        and edge["to_table"] == "Network_Sessions"
        and edge["to_column"] == "Session_ID"
        for edge in first.relationships
    )

    second = _build_registry(operational_db, registry_path)
    assert second.cache_hit is True
    assert second.registry_info()["registry_path"] == str(registry_path)


def test_invalid_transactions_device_id_is_mapped_via_session_relationship(
    operational_db, tmp_path
):
    registry = _build_registry(
        operational_db, tmp_path / "schema" / "registry.json"
    )
    plan = {
        "tables_to_inspect": ["Transactions"],
        "columns_to_retrieve": {
            "Transactions": ["Transaction_ID", "Session_ID", "Device_ID"]
        },
        "selected_lead": "Review the device associated with the transaction.",
    }

    repaired, notes = registry.repair_plan_columns(
        plan,
        case_context={"transaction": {"Session_ID": "S-100"}},
        previous_steps=[],
    )

    assert "Device_ID" not in repaired["columns_to_retrieve"]["Transactions"]
    assert "Network_Sessions" in repaired["tables_to_inspect"]
    assert "Device_ID" in repaired["columns_to_retrieve"]["Network_Sessions"]
    assert "Session_ID" in repaired["columns_to_retrieve"]["Network_Sessions"]
    assert repaired["schema_relationship_repairs"]
    assert any("Network_Sessions.Device_ID" in note for note in notes)


def test_live_registry_becomes_authoritative_for_query_validation(
    operational_db, tmp_path
):
    registry = _build_registry(
        operational_db, tmp_path / "schema" / "registry.json"
    )
    code_execution_tool.set_live_schema_registry(registry)
    try:
        code_execution_tool.validate_column("Network_Sessions", "Device_ID")
        with pytest.raises(ValueError, match="does not exist"):
            code_execution_tool.validate_column("Transactions", "Device_ID")
        assert code_execution_tool._primary_key_columns("Transactions") == [
            "Transaction_ID"
        ]
        assert set(code_execution_tool.list_tables()) == {
            "Transactions", "Network_Sessions", "Devices"
        }
    finally:
        code_execution_tool.clear_live_schema_registry()


def test_registry_prompt_contains_columns_and_relationships(
    operational_db, tmp_path
):
    registry = _build_registry(
        operational_db, tmp_path / "schema" / "registry.json"
    )
    import json
    context = json.dumps(
        registry.prompt_context(["Transactions", "Network_Sessions"]),
        ensure_ascii=False,
    )
    assert "Transactions" in context
    assert "Session_ID" in context
    assert "Network_Sessions" in context
    assert "Device_ID" in context


def test_schema_change_invalidates_persisted_catalog(operational_db, tmp_path):
    registry_path = tmp_path / "schema" / "registry.json"
    first = _build_registry(operational_db, registry_path)
    assert first.cache_hit is False

    connection = sqlite3.connect(operational_db)
    connection.execute("ALTER TABLE Transactions ADD COLUMN Channel TEXT")
    connection.commit()
    connection.close()

    refreshed = _build_registry(operational_db, registry_path)
    assert refreshed.cache_hit is False
    assert "Channel" in {
        column["name"] for column in refreshed.schemas["Transactions"]["columns"]
    }


def test_ambiguous_relationship_path_fails_closed(tmp_path):
    path = tmp_path / "ambiguous.db"
    connection = sqlite3.connect(path)
    connection.executescript(
        """
        CREATE TABLE Devices (Device_ID TEXT PRIMARY KEY);
        CREATE TABLE Network_Sessions (
            Session_ID TEXT PRIMARY KEY,
            Device_ID TEXT,
            FOREIGN KEY(Device_ID) REFERENCES Devices(Device_ID)
        );
        CREATE TABLE Other_Sessions (
            Session_ID TEXT PRIMARY KEY,
            Device_ID TEXT
        );
        CREATE TABLE Transactions (
            Transaction_ID TEXT PRIMARY KEY,
            Session_ID TEXT,
            FOREIGN KEY(Session_ID) REFERENCES Network_Sessions(Session_ID),
            FOREIGN KEY(Session_ID) REFERENCES Other_Sessions(Session_ID)
        );
        """
    )
    connection.commit()
    connection.close()

    registry = SchemaRegistry.load_or_build(
        path,
        allowed_tables=[
            "Transactions", "Network_Sessions", "Other_Sessions", "Devices"
        ],
        model_metadata=Base.metadata,
        registry_path=tmp_path / "schema" / "ambiguous_registry.json",
    )
    plan = {
        "tables_to_inspect": ["Transactions"],
        "columns_to_retrieve": {
            "Transactions": ["Transaction_ID", "Session_ID", "Device_ID"]
        },
        "selected_lead": "Review the associated device",
    }
    with pytest.raises(Exception, match="Cannot uniquely resolve"):
        registry.repair_plan_columns(
            plan,
            case_context={"transaction": {"Session_ID": "S-100"}},
            previous_steps=[],
        )


def test_model_relationship_hints_are_used_only_when_live_endpoints_exist(tmp_path):
    path = tmp_path / "no_physical_foreign_keys.db"
    connection = sqlite3.connect(path)
    connection.executescript(
        """
        CREATE TABLE Devices (Device_ID TEXT PRIMARY KEY);
        CREATE TABLE Network_Sessions (
            Session_ID TEXT PRIMARY KEY,
            Customer_ID TEXT,
            Device_ID TEXT,
            Session_start TEXT
        );
        CREATE TABLE Transactions (
            Transaction_ID TEXT PRIMARY KEY,
            Customer_ID TEXT,
            Session_ID TEXT,
            Timestamp TEXT
        );
        """
    )
    connection.commit()
    connection.close()

    registry = SchemaRegistry.load_or_build(
        path,
        allowed_tables=["Transactions", "Network_Sessions", "Devices"],
        model_metadata=Base.metadata,
        registry_path=tmp_path / "schema" / "no_fk_registry.json",
    )
    assert any(
        edge["from_table"] == "Transactions"
        and edge["from_column"] == "Session_ID"
        and edge["to_table"] == "Network_Sessions"
        and edge["to_column"] == "Session_ID"
        and edge["source"] == "validated_sqlalchemy_model_fk"
        for edge in registry.relationships
    )
