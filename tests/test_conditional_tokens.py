import math
import time

from flask import Flask

from agents import conditional_tokens


def _state():
    return {
        "schema_version": 1,
        "route_id": "open-route",
        "route_kind": "direct",
        "original_query": "去图书馆",
        "start": {"name": "起点", "type": "poi"},
        "end": {"name": "图书馆", "type": "poi"},
        "via": None,
        "itinerary": None,
        "tour": None,
        "legs": [],
        "travel_mode": "walk",
        "hard_constraints": {"excluded_edge_ids": []},
        "strategy": {"name": "shortest", "source": "button"},
        "data_version": "data-v1",
        "road_condition_version": "roads-v1",
    }


def test_branch_token_binds_signed_route_outcome_and_owner():
    app = Flask(__name__)
    app.config["SECRET_KEY"] = "conditional-branch-test-key-with-enough-entropy"
    owner = {"database_url": "postgresql://test", "owner_id": "owner-a"}
    expires = time.time() + 120
    with app.app_context():
        token = conditional_tokens.issue_branch_token(
            _state(), "verified_open", "fallback-route",
            proof_identity=owner, policy_id="policy-a", expires_at_epoch=expires,
        )
        assert token
        assert conditional_tokens.verify_branch_token(
            token, _state(), "verified_open", "fallback-route",
            proof_identity=owner,
        ) == {
            "policy_id": "policy-a", "expires_at_epoch": expires,
            "evidence_bindings": [],
        }

        tampered = _state()
        tampered["hard_constraints"]["excluded_edge_ids"] = [[2, 3, 0]]
        assert conditional_tokens.verify_branch_token(
            token, tampered, "verified_open", "fallback-route", proof_identity=owner,
        ) is None
        assert conditional_tokens.verify_branch_token(
            token, _state(), "verified_closed", "fallback-route", proof_identity=owner,
        ) is None
        assert conditional_tokens.verify_branch_token(
            token, _state(), "verified_open", "fallback-route",
            proof_identity={"database_url": "postgresql://test", "owner_id": "owner-b"},
        ) is None
        assert conditional_tokens.verify_branch_token(
            token, _state(), "verified_open", "fallback-route",
            proof_identity=owner, now_epoch=expires + 1,
        ) is None
        assert conditional_tokens.verify_branch_token(
            token, _state(), "verified_open", "fallback-route",
            proof_identity=owner, now_epoch="invalid",
        ) is None
        assert conditional_tokens.verify_branch_token(
            token, _state(), "verified_open", "fallback-route",
            proof_identity=owner, now_epoch=math.inf,
        ) is None


def test_branch_token_binds_sorted_content_free_evidence_snapshot():
    app = Flask(__name__)
    app.config["SECRET_KEY"] = "conditional-branch-test-key-with-enough-entropy"
    owner = {"database_url": "postgresql://test", "owner_id": "owner-a"}
    bindings = [
        {"clue_id": "clue-b", "fingerprint": "b" * 64,
         "valid_from_epoch": 100.0, "valid_to_epoch": 300.0},
        {"clue_id": "clue-a", "fingerprint": "a" * 64,
         "valid_from_epoch": None, "valid_to_epoch": None},
    ]
    with app.app_context():
        token = conditional_tokens.issue_branch_token(
            _state(), "verified_open", "fallback-route", proof_identity=owner,
            policy_id="policy-evidence", expires_at_epoch=time.time() + 120,
            evidence_bindings=bindings,
        )
        claims = conditional_tokens.verify_branch_token(
            token, _state(), "verified_open", "fallback-route", proof_identity=owner,
        )
    assert [item["clue_id"] for item in claims["evidence_bindings"]] == [
        "clue-a", "clue-b",
    ]
    assert claims["evidence_bindings"][1] == bindings[0]
    assert "summary" not in claims["evidence_bindings"][0]


def test_branch_token_fails_closed_for_legacy_payload_without_evidence_claim():
    app = Flask(__name__)
    app.config["SECRET_KEY"] = "conditional-branch-test-key-with-enough-entropy"
    owner = {"database_url": "postgresql://test", "owner_id": "owner-a"}
    state = _state()
    expiry = time.time() + 120
    with app.app_context():
        serializer = conditional_tokens._serializer()
        legacy_token = serializer.dumps({
            "purpose": conditional_tokens._SALT,
            "outcome": "verified_open",
            "base_route_id": "fallback-route",
            "route_state_digest": conditional_tokens._digest(state),
            "owner_binding": conditional_tokens._owner_binding(owner),
            "policy_id": "legacy-policy",
            "expires_at_epoch": expiry,
        })
        assert conditional_tokens.verify_branch_token(
            legacy_token, state, "verified_open", "fallback-route", proof_identity=owner,
        ) is None


def test_branch_token_rejects_non_finite_or_already_expired_deadlines():
    app = Flask(__name__)
    app.config["SECRET_KEY"] = "conditional-branch-test-key-with-enough-entropy"
    owner = {"database_url": "postgresql://test", "owner_id": "owner-a"}
    with app.app_context():
        for expiry in (time.time() - 1, math.nan, math.inf):
            assert conditional_tokens.issue_branch_token(
                _state(), "verified_open", "fallback-route",
                proof_identity=owner, policy_id="policy-a", expires_at_epoch=expiry,
            ) is None


def test_branch_token_rejects_malformed_evidence_bindings():
    app = Flask(__name__)
    app.config["SECRET_KEY"] = "conditional-branch-test-key-with-enough-entropy"
    owner = {"database_url": "postgresql://test", "owner_id": "owner-a"}
    with app.app_context():
        for bindings in (
            [{"clue_id": "x", "fingerprint": "bad",
              "valid_from_epoch": None, "valid_to_epoch": None}],
            [{"clue_id": "x", "fingerprint": "a" * 64,
              "valid_from_epoch": 30, "valid_to_epoch": 20}],
            [{"clue_id": "x", "fingerprint": "a" * 64,
              "valid_from_epoch": True, "valid_to_epoch": None}],
        ):
            assert conditional_tokens.issue_branch_token(
                _state(), "verified_open", "fallback-route", proof_identity=owner,
                policy_id="policy-bad-evidence", expires_at_epoch=time.time() + 60,
                evidence_bindings=bindings,
            ) is None


def test_branch_token_fails_closed_without_a_strong_existing_app_key(monkeypatch):
    app = Flask(__name__)
    app.config["SECRET_KEY"] = "short"
    monkeypatch.delenv("SECRET_KEY", raising=False)
    with app.app_context():
        assert conditional_tokens.issue_branch_token(
            _state(), "verified_open", "fallback-route",
            proof_identity={"database_url": "postgresql://test", "owner_id": "owner-a"},
            policy_id="policy-a", expires_at_epoch=time.time() + 60,
        ) is None
