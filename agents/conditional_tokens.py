"""Session-bound signatures for server-authored conditional route branches."""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import time
import uuid

from itsdangerous import BadSignature, SignatureExpired, URLSafeTimedSerializer

from agents.route_state import validate_route_state


_SALT = "whu-conditional-route-branch-v1"
_MAX_TOKEN_AGE_S = 24 * 60 * 60
_ALLOWED_OUTCOMES = {"verified_open", "verified_closed"}
_EVIDENCE_FINGERPRINT = re.compile(r"[0-9a-f]{64}")


def new_policy_id() -> str:
    """Create a server-only one-use identity shared by sibling branch tokens."""
    return uuid.uuid4().hex


def _serializer():
    """Reuse Flask's signing key and itsdangerous session signing primitive."""
    secret = None
    try:
        from flask import current_app, has_app_context
        if has_app_context():
            secret = current_app.config.get("SECRET_KEY")
    except RuntimeError:
        pass
    secret = secret or os.getenv("SECRET_KEY")
    if not isinstance(secret, str) or len(secret) < 32:
        return None
    return URLSafeTimedSerializer(secret, salt=_SALT)


def _digest(value: dict) -> str:
    canonical = json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


def _owner_binding(proof_identity: dict) -> str | None:
    if (not isinstance(proof_identity, dict)
            or not proof_identity.get("database_url")
            or not proof_identity.get("owner_id")):
        return None
    return _digest({
        "database_url": str(proof_identity["database_url"]),
        "owner_id": str(proof_identity["owner_id"]),
    })


def _normalize_evidence_bindings(bindings) -> list[dict] | None:
    """Validate the signed, content-free pending-clue snapshot list."""
    if not isinstance(bindings, list) or len(bindings) > 5:
        return None
    normalized = []
    seen = set()
    for item in bindings:
        if not isinstance(item, dict) or set(item) != {
            "clue_id", "fingerprint", "valid_from_epoch", "valid_to_epoch",
        }:
            return None
        clue_id = item.get("clue_id")
        fingerprint = item.get("fingerprint")
        if (not isinstance(clue_id, str) or not clue_id or clue_id in seen
                or not isinstance(fingerprint, str)
                or not _EVIDENCE_FINGERPRINT.fullmatch(fingerprint)):
            return None
        times = []
        for field in ("valid_from_epoch", "valid_to_epoch"):
            value = item.get(field)
            if value is not None:
                if isinstance(value, bool):
                    return None
                try:
                    value = float(value)
                except (TypeError, ValueError):
                    return None
                if not math.isfinite(value) or value < 0:
                    return None
            times.append(value)
        start, end = times
        if start is not None and end is not None and end <= start:
            return None
        normalized.append({
            "clue_id": clue_id,
            "fingerprint": fingerprint,
            "valid_from_epoch": start,
            "valid_to_epoch": end,
        })
        seen.add(clue_id)
    return sorted(normalized, key=lambda item: item["clue_id"])


def issue_branch_token(
    route_state: dict,
    outcome: str,
    base_route_id: str,
    *,
    proof_identity: dict,
    policy_id: str,
    expires_at_epoch: float,
    evidence_bindings: list[dict] | None = None,
) -> str | None:
    """Sign the exact route state, owner binding, outcome, and check deadline."""
    serializer = _serializer()
    owner_binding = _owner_binding(proof_identity)
    normalized_bindings = _normalize_evidence_bindings(
        [] if evidence_bindings is None else evidence_bindings,
    )
    if (serializer is None or owner_binding is None or outcome not in _ALLOWED_OUTCOMES
            or normalized_bindings is None
            or not isinstance(policy_id, str) or not policy_id
            or not isinstance(base_route_id, str) or not base_route_id):
        return None
    state = validate_route_state(route_state)
    if isinstance(expires_at_epoch, bool):
        return None
    try:
        expiry = float(expires_at_epoch)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(expiry) or expiry <= time.time():
        return None
    return serializer.dumps({
        "purpose": _SALT,
        "outcome": outcome,
        "base_route_id": base_route_id,
        "route_state_digest": _digest(state),
        "owner_binding": owner_binding,
        "policy_id": policy_id,
        "expires_at_epoch": expiry,
        "evidence_bindings": normalized_bindings,
    })


def verify_branch_token(
    token: str,
    route_state: dict,
    outcome: str,
    base_route_id: str,
    *,
    proof_identity: dict,
    now_epoch: float | None = None,
) -> dict | None:
    """Return signed policy identity only for an exact, unexpired owner match."""
    serializer = _serializer()
    owner_binding = _owner_binding(proof_identity)
    if (serializer is None or owner_binding is None or not isinstance(token, str)
            or outcome not in _ALLOWED_OUTCOMES):
        return None
    try:
        payload = serializer.loads(token, max_age=_MAX_TOKEN_AGE_S)
        state = validate_route_state(route_state)
    except (BadSignature, SignatureExpired, TypeError, ValueError):
        return None
    try:
        now = time.time() if now_epoch is None else float(now_epoch)
    except (TypeError, ValueError):
        return None
    if (not isinstance(payload, dict)
            or payload.get("purpose") != _SALT
            or payload.get("outcome") != outcome
            or payload.get("base_route_id") != base_route_id
            or payload.get("owner_binding") != owner_binding
            or payload.get("route_state_digest") != _digest(state)
            or _normalize_evidence_bindings(payload.get("evidence_bindings")) is None
            or not isinstance(payload.get("policy_id"), str)
            or not payload["policy_id"]
            or isinstance(payload.get("expires_at_epoch"), bool)
            or not isinstance(payload.get("expires_at_epoch"), (int, float))
            or not math.isfinite(now)
            or not math.isfinite(float(payload["expires_at_epoch"]))
            or now >= float(payload["expires_at_epoch"])):
        return None
    return {"policy_id": payload["policy_id"],
            "expires_at_epoch": float(payload["expires_at_epoch"]),
            "evidence_bindings": _normalize_evidence_bindings(
                payload["evidence_bindings"],
            )}
