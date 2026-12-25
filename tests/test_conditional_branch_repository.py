from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
import multiprocessing
import time
import uuid

import pytest

from storage import database
from storage.conditional_branch_repository import consume_policy_once


DATABASE_URL = None
pytestmark = pytest.mark.usefixtures("isolated_test_database")


def _consume_from_process(args):
    url, policy_id, owner_id, expires_at = args
    return consume_policy_once(
        url, policy_id=policy_id, owner_id=owner_id,
        expires_at_epoch=expires_at,
    )


def test_policy_use_is_atomic_owner_bound_and_single_use():
    database.initialize(DATABASE_URL)
    policy_id = f"conditional-test-{uuid.uuid4().hex}"
    expiry = time.time() + 180

    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(
            lambda _index: consume_policy_once(
                DATABASE_URL, policy_id=policy_id, owner_id="owner-a",
                expires_at_epoch=expiry,
            ),
            range(16),
        ))

    assert results.count(True) == 1
    assert results.count(False) == 15
    assert consume_policy_once(
        DATABASE_URL, policy_id=policy_id, owner_id="owner-b",
        expires_at_epoch=expiry,
    ) is False


def test_policy_use_is_single_across_spawned_processes():
    database.initialize(DATABASE_URL)
    policy_id = f"conditional-process-test-{uuid.uuid4().hex}"
    expiry = time.time() + 180
    args = [
        (DATABASE_URL, policy_id, "owner-process", expiry)
        for _index in range(16)
    ]

    with ProcessPoolExecutor(
            max_workers=8, mp_context=multiprocessing.get_context("spawn")) as pool:
        results = list(pool.map(_consume_from_process, args))

    assert results.count(True) == 1
    assert results.count(False) == 15


def test_expired_policy_cannot_be_consumed():
    database.initialize(DATABASE_URL)
    assert consume_policy_once(
        DATABASE_URL, policy_id=f"conditional-expired-{uuid.uuid4().hex}",
        owner_id="owner-a", expires_at_epoch=time.time() - 1,
    ) is False


def test_policy_expiring_during_database_initialization_is_not_consumed(monkeypatch):
    original_initialize = database.initialize

    def delayed_initialize(url):
        time.sleep(1.1)
        original_initialize(url)

    monkeypatch.setattr(database, "initialize", delayed_initialize)
    assert consume_policy_once(
        DATABASE_URL,
        policy_id=f"conditional-expiring-{uuid.uuid4().hex}",
        owner_id="owner-a",
        expires_at_epoch=time.time() + 1.0,
    ) is False
