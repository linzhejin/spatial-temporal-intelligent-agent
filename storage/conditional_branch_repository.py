"""Atomic one-use consumption for session-bound conditional route policies."""

from __future__ import annotations

import math
import time

from storage import database


def consume_policy_once(
    url: str | None,
    *,
    policy_id: str,
    owner_id: str,
    expires_at_epoch: float,
) -> bool:
    """Atomically allow one branch choice across all workers for this owner."""
    if isinstance(expires_at_epoch, bool):
        return False
    try:
        expiry = float(expires_at_epoch)
    except (TypeError, ValueError):
        return False
    if not policy_id or not owner_id or not math.isfinite(expiry) or expiry <= time.time():
        return False
    database.initialize(url)
    with database.connect(url) as conn:
        conn.execute(
            "DELETE FROM conditional_branch_use WHERE expires_at < now()"
        )
        row = conn.execute(
            "INSERT INTO conditional_branch_use(policy_id, owner_id, expires_at) "
            "SELECT %s, %s, to_timestamp(%s) "
            "WHERE clock_timestamp() < to_timestamp(%s) "
            "ON CONFLICT (policy_id) DO NOTHING RETURNING policy_id",
            (policy_id, owner_id, expiry, expiry),
        ).fetchone()
    return row is not None
