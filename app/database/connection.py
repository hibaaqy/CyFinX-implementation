"""Central operational-database configuration for CyFinX.

Set CYFINX_OPERATIONAL_DB before importing app modules when the database is
mounted outside the project directory. Investigation queries use a separate
SQLite read-only connection in app.tools.code_execution_tool.
"""

import os
from pathlib import Path

from sqlalchemy import create_engine, event
from sqlalchemy.orm import sessionmaker

ROOT = Path(__file__).resolve().parents[2]

# Keep mutable runtime data outside the source tree when requested (e.g. Kaggle
# mounts /kaggle/input read-only). CYFINX_DATA_DIR is the data root; the default
# remains ROOT/data for backwards compatibility in local deployments.
_data_root = Path(os.getenv("CYFINX_DATA_DIR", str(ROOT / "data"))).expanduser()
if not _data_root.is_absolute():
    _data_root = ROOT / _data_root
DB_DIR = _data_root / "database"

_configured_db_path = os.getenv("CYFINX_OPERATIONAL_DB")
if _configured_db_path:
    OPERATIONAL_DB_PATH = Path(_configured_db_path).expanduser()
    if not OPERATIONAL_DB_PATH.is_absolute():
        OPERATIONAL_DB_PATH = ROOT / OPERATIONAL_DB_PATH
else:
    OPERATIONAL_DB_PATH = DB_DIR / "cyfinx_operational_v1.db"

OPERATIONAL_DB_PATH = OPERATIONAL_DB_PATH.resolve()
DB_DIR.mkdir(parents=True, exist_ok=True)
DATABASE_URL = f"sqlite:///{OPERATIONAL_DB_PATH.as_posix()}"

engine = create_engine(
    DATABASE_URL,
    connect_args={"check_same_thread": False},
    future=True,
)


@event.listens_for(engine, "connect")
def _enable_sqlite_foreign_keys(dbapi_connection, connection_record):
    """Enable declared foreign-key constraints on SQLAlchemy connections."""
    cursor = dbapi_connection.cursor()
    cursor.execute("PRAGMA foreign_keys=ON")
    cursor.close()


SessionLocal = sessionmaker(
    autocommit=False,
    autoflush=False,
    bind=engine,
    future=True,
)
