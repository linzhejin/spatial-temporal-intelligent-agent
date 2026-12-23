"""Tests for verifying road-clue candidate edits against the current graph."""

from __future__ import annotations

from api.road_clue_candidate_update import (
    RoadClueCandidateUpdateDependencies,
    update_manager_clue_candidates,
)


class _Graph:
    def has_edge(self, u, v, key):
        return (u, v, key) == (1, 2, 0)


def _dependencies(**overrides):
    values = {
        "get_clue": lambda _clue_id: {"location": {"lng": 114.36, "lat": 30.54}},
        "ensure_network": lambda: (_Graph(), None),
        "parse_edge_ref": lambda value: (value["u"], value["v"], value["key"]),
        "snap_to_edge": lambda *_args, **_kwargs: {"edges": [[1, 2, 0]], "road_name": "樱园路"},
        "snap_max_dist_m": 8,
        "candidate_from_snap": lambda snap: {"edges": snap["edges"], "road_name": snap["road_name"]},
        "update_clue": lambda clue_id, body, **_kwargs: {"clue_id": clue_id, **body},
        "clue_public": lambda clue, **_kwargs: clue,
        "clue_failure": lambda error: {"code": "store_error", "message": str(error)},
        "clue_store_unavailable_error": RuntimeError,
        "error_response": lambda code, message, status: {
            "code": code, "message": message, "status": status,
        },
        "success_response": lambda data: {"data": data},
    }
    values.update(overrides)
    return RoadClueCandidateUpdateDependencies(**values)


def test_update_manager_clue_candidates_persists_verified_edge_candidates():
    calls = []
    dependencies = _dependencies(
        update_clue=lambda clue_id, body, **kwargs: calls.append((clue_id, body, kwargs)) or {
            "clue_id": clue_id,
        },
    )

    response = update_manager_clue_candidates(
        "clue-1", {"edge_candidates": [{"u": 1, "v": 2, "key": 0}]},
        "manager", dependencies=dependencies,
    )

    assert calls[0][0] == "clue-1"
    assert calls[0][1]["edge_candidates"] == [{
        "edges": [[1, 2, 0]], "road_name": "樱园路",
    }]
    assert calls[0][2] == {"actor": "manager", "add_candidate": None}
    assert response["data"]["clue"]["clue_id"] == "clue-1"


def test_update_manager_clue_candidates_does_not_write_unmatched_edges():
    writes = []
    dependencies = _dependencies(
        update_clue=lambda *args, **kwargs: writes.append((args, kwargs)),
    )

    response = update_manager_clue_candidates(
        "clue-1", {"edge_candidates": [{"u": 8, "v": 9, "key": 0}]},
        "manager", dependencies=dependencies,
    )

    assert response["code"] == "road_binding_changed"
    assert response["status"] == 409
    assert writes == []
