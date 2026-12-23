"""Refresh a saved place-candidate selection after its evidence becomes stale."""

from collections.abc import Callable
from copy import deepcopy
from dataclasses import dataclass


@dataclass(frozen=True)
class PlaceCandidateRefreshRequest:
    query: str
    uid: str | None
    place_request: dict | None
    selected_poi_id: str | None
    fresh_named_choice: bool


@dataclass(frozen=True)
class PlaceCandidateRefreshHooks:
    place_candidate_constraints: Callable[..., dict]
    place_candidate_radius_m: Callable[[str, list], int]
    place_candidate_limit: Callable[..., int]
    candidate_snapshot_rows: Callable[[list[dict]], list[dict]]
    execute_tool: Callable[..., tuple]


def _response(
    kind: str,
    message: str,
    pending: dict,
    *,
    candidates=None,
    clarification_options: tuple[str, ...] = (),
) -> dict:
    return {
        "response_kind": kind,
        "message": message,
        "route": None,
        "route_kind": None,
        "candidates": candidates,
        "needs_input": True,
        "clarify": ({"question": message, "options": list(clarification_options)}
                    if kind == "clarify" else None),
        "place_request": pending,
        "suggestions": None,
        "turns": 0,
    }


def refresh_stale_candidates(
    request: PlaceCandidateRefreshRequest,
    hooks: PlaceCandidateRefreshHooks,
) -> dict | None:
    """Return an updated choice or clarification when saved choices are stale."""
    place_request = request.place_request
    if not (
        request.selected_poi_id
        and place_request
        and (
            isinstance(place_request.get("search_anchor"), dict)
            or isinstance(place_request.get("start"), dict)
        )
        and (place_request.get("activities") or place_request.get("subcategories"))
        and place_request.get("pending_slot") == "selection"
    ):
        return None

    if request.fresh_named_choice:
        return None

    from agents.result_maintenance import candidate_snapshot_is_current, record_candidate_snapshot

    if candidate_snapshot_is_current(place_request.get("result_dependencies")):
        return None

    pending = deepcopy(place_request)
    pending.update({
        "pending_slot": "follow_up",
        "candidate_poi_ids": [],
        "candidate_places": [],
        "candidate_pool": [],
        "selected_poi_id": None,
    })
    start = pending.get("search_anchor") or pending.get("start")
    activities = pending.get("activities") or []
    categories = pending.get("subcategories") or []
    original_query = pending.get("original_query") or request.query
    try:
        if not isinstance(start, dict) or not (activities or categories):
            raise ValueError("旧候选的地点需求或起点无法确认，请重新说明下一站。")
        constraints = hooks.place_candidate_constraints(
            pending.get("constraints") or {},
            pending.get("completed_legs") or [],
            dependencies=pending.get("result_dependencies"),
            search_anchor=pending.get("search_anchor"),
            start=pending.get("start"),
        )
    except (TypeError, ValueError) as exc:
        return _response(
            "clarify",
            str(exc) or "旧候选的地点需求或起点无法确认，请重新说明下一站。",
            pending,
        )

    args = {
        "start": start,
        "activities": activities,
        "subcategories": categories,
        "mode": pending.get("mode") or "walk",
        "max_distance_m": hooks.place_candidate_radius_m(original_query, categories),
        "limit": hooks.place_candidate_limit(original_query, activities, catalog=False),
    }
    if constraints:
        args["constraints"] = constraints
    result, artifact = hooks.execute_tool(
        "search_poi_candidates", args, {"query": original_query, "uid": request.uid},
    )
    candidates = (artifact or {}).get("candidates") if isinstance(artifact, dict) else None
    if isinstance(result, dict):
        record_candidate_snapshot(pending, result)
    valid_candidates = (
        isinstance(result, dict)
        and not result.get("error")
        and isinstance(candidates, list)
        and bool(candidates)
        and candidate_snapshot_is_current(pending.get("result_dependencies"))
        and all(isinstance(item, dict) and item.get("poi_id") for item in candidates)
    )
    if not valid_candidates:
        return _response(
            "clarify", "旧候选已失效，当前无法可靠更新；请稍后重新查询。", pending,
            clarification_options=("重新查询",),
        )

    candidates = deepcopy(candidates)
    for candidate in candidates:
        candidate["place_id"] = candidate["poi_id"]
        candidate["recommendation_start_name"] = (pending.get("start") or {}).get("name") or ""
    pending.update({
        "pending_slot": "selection",
        "candidate_poi_ids": [item["poi_id"] for item in candidates],
        "candidate_places": hooks.candidate_snapshot_rows(candidates),
    })
    return _response(
        "candidates",
        "路网或路况已变化，旧候选已失效；请从更新后的选项重新选择。",
        pending,
        candidates=candidates,
    )
