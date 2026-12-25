"""Apply migrations 001-019, then verify the 020 upgrade on a fresh test DB.

This script refuses any database with an existing migration ledger. It does not
drop, truncate, or rebuild a database. Only a task-specific empty test database
may be used.
"""

from __future__ import annotations

from pathlib import Path
import os
import shutil
import sys
import tempfile

from dotenv import dotenv_values
from psycopg.conninfo import conninfo_to_dict

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from storage import database  # noqa: E402
from tests.db_safety import verify_isolated_test_database  # noqa: E402

EXPECTED_DATABASE = "whu_agent_route_upgrade_20261224_test"
MIGRATION_020 = "020_conditional_branch_uses.sql"


def run():
    url = os.environ.get("TEST_DATABASE_URL")
    if not url:
        raise RuntimeError("TEST_DATABASE_URL must point to the dedicated upgrade test database")
    if conninfo_to_dict(url).get("dbname") != EXPECTED_DATABASE:
        raise RuntimeError("refusing to use a database other than the fresh upgrade test database")
    dotenv_url = dotenv_values(ROOT / ".env").get("DATABASE_URL")
    verify_isolated_test_database(
        url,
        business_urls=(os.environ.get("DATABASE_URL"), dotenv_url),
    )

    with database.connect(url) as connection:
        existing = connection.execute(
            "SELECT to_regclass('public.agent_schema_migration') AS ledger"
        ).fetchone()["ledger"]
    if existing is not None:
        raise RuntimeError("refusing to modify a database that already has a migration ledger")

    original_migrations = database._MIGRATIONS
    prior_migrations = [
        path for path in sorted(original_migrations.glob("*.sql"))
        if path.name < MIGRATION_020
    ]
    if len(prior_migrations) != 19 or prior_migrations[-1].name >= MIGRATION_020:
        raise RuntimeError("expected the repository's 019 migrations before migration 020")

    with tempfile.TemporaryDirectory(
        prefix="pg020_prior_migrations_",
        dir=Path(__file__).resolve().parent,
    ) as temporary_directory:
        temporary_migrations = Path(temporary_directory)
        for migration in prior_migrations:
            shutil.copyfile(migration, temporary_migrations / migration.name)
        try:
            database._MIGRATIONS = temporary_migrations
            database._INITIALIZED_URLS.discard(url)
            database.initialize(url)
            with database.connect(url) as connection:
                before = connection.execute(
                    "SELECT count(*) AS count FROM agent_schema_migration"
                ).fetchone()["count"]
                has_020_before = connection.execute(
                    "SELECT EXISTS (SELECT 1 FROM agent_schema_migration WHERE version = %s) AS found",
                    (MIGRATION_020,),
                ).fetchone()["found"]
                relation_before = connection.execute(
                    "SELECT to_regclass('public.conditional_branch_use') AS relation"
                ).fetchone()["relation"]
            if before != 19 or has_020_before or relation_before is not None:
                raise AssertionError({
                    "prior_migration_rows": before,
                    "020_marked_before": has_020_before,
                    "table_exists_before": relation_before is not None,
                })
        finally:
            database._MIGRATIONS = original_migrations
            database._INITIALIZED_URLS.discard(url)

    database.initialize(url)
    with database.connect(url) as connection:
        after = connection.execute(
            "SELECT count(*) AS count FROM agent_schema_migration"
        ).fetchone()["count"]
        has_020_after = connection.execute(
            "SELECT EXISTS (SELECT 1 FROM agent_schema_migration WHERE version = %s) AS found",
            (MIGRATION_020,),
        ).fetchone()["found"]
        columns = {
            row["column_name"] for row in connection.execute(
                "SELECT column_name FROM information_schema.columns "
                "WHERE table_schema = 'public' AND table_name = 'conditional_branch_use'"
            ).fetchall()
        }
    expected_columns = {"policy_id", "owner_id", "expires_at", "consumed_at"}
    if after != 20 or not has_020_after or not expected_columns <= columns:
        raise AssertionError({
            "migration_rows_after": after,
            "020_marked_after": has_020_after,
            "columns": sorted(columns),
        })
    return {
        "target_database_verified_as_fresh_test_db": True,
        "migration_rows_before_020": before,
        "migration_020_applied": has_020_after,
        "migration_rows_after_020": after,
        "conditional_branch_use_columns": sorted(columns),
        "database_deleted_or_rebuilt": False,
    }


if __name__ == "__main__":
    import json

    print(json.dumps(run(), ensure_ascii=False, indent=2))
