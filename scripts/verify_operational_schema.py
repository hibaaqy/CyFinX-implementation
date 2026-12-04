"""Read-only verification of the mounted operational database schema."""

from app.database.connection import OPERATIONAL_DB_PATH
from app.tools.code_execution_tool import validate_operational_schema


def main():
    print("Operational database:", OPERATIONAL_DB_PATH)
    result = validate_operational_schema()
    print("Schema validation:", result["status"])
    print("Allowed operational tables:", result["table_count"])
    print("Ground_Truth is not part of the allowlist.")


if __name__ == "__main__":
    main()
