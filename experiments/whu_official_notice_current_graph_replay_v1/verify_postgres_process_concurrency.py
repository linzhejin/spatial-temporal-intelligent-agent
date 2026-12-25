"""Verify PostgreSQL one-use consumption across Windows-spawned processes.

The script only connects to the exact task-specific test database named below.
It adds one uniquely named test row and never drops, truncates, or clears data.
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import multiprocessing
import os
import time
import uuid
from pathlib import Path
import sys

from dotenv import dotenv_values
from psycopg.conninfo import conninfo_to_dict

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from storage import database  # noqa: E402
from storage.conditional_branch_repository import consume_policy_once  # noqa: E402
from tests.db_safety import verify_isolated_test_database  # noqa: E402

EXPECTED_DATABASE = "whu_agent_route_test"


def _consume(payload):
    return consume_policy_once(
        payload["url"],
        policy_id=payload["policy_id"],
        owner_id=payload["owner_id"],
        expires_at_epoch=payload["expires_at_epoch"],
    )


def run():
    url = os.environ.get("TEST_DATABASE_URL")
    if not url:
        raise RuntimeError("TEST_DATABASE_URL must point to the task test database")
    if conninfo_to_dict(url).get("dbname") != EXPECTED_DATABASE:
        raise RuntimeError("refusing to use a database other than the task test database")
    dotenv_url = dotenv_values(ROOT / ".env").get("DATABASE_URL")
    verify_isolated_test_database(
        url,
        business_urls=(os.environ.get("DATABASE_URL"), dotenv_url),
    )
    database.initialize(url)

    policy_id = "conditional-process-test-" + uuid.uuid4().hex
    payload = {
        "url": url,
        "policy_id": policy_id,
        "owner_id": "owner-process-test",
        "expires_at_epoch": time.time() + 180,
    }
    requests = [dict(payload) for _ in range(16)]
    with ProcessPoolExecutor(
        max_workers=8,
        mp_context=multiprocessing.get_context("spawn"),
    ) as pool:
        results = list(pool.map(_consume, requests))

    with database.connect(url) as connection:
        persisted = connection.execute(
            "SELECT count(*) AS count FROM conditional_branch_use WHERE policy_id = %s",
            (policy_id,),
        ).fetchone()["count"]
    outcome = {
        "process_start_method": "spawn",
        "process_workers": 8,
        "independent_requests": len(requests),
        "accepted": results.count(True),
        "rejected": results.count(False),
        "persisted_policy_rows": persisted,
    }
    if outcome["accepted"] != 1 or outcome["rejected"] != 15 or persisted != 1:
        raise AssertionError(outcome)
    return outcome


if __name__ == "__main__":
    import json

    print(json.dumps(run(), ensure_ascii=False, indent=2))
