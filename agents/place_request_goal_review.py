"""Review route-goal changes before resuming a saved multi-stop request."""

from collections.abc import Callable
from copy import deepcopy
from dataclasses import dataclass

from agents.place_request import (
    _PLACE_STEP_CONSTRAINT,
    _PLACE_STRATEGY_MENTION,
    _PLACE_UNSCOPED_SLOPE,
    _explicit_global_place_strategy,
    _has_unhandled_place_goal_clause,
    _place_goal_clauses,
    _place_has_scoped_goal,
)
from agents.place_route_validation import _place_tool_constraints


@dataclass(frozen=True)
class PlaceRequestGoalReview:
    place_request: dict | None
    confirmed_goal: str | None
    response: dict | None


@dataclass(frozen=True)
class PlaceRequestGoalReviewHooks:
    apply_place_request_correction: Callable[[dict, str], dict]
    selected_candidate_from_text: Callable[[str, list[str], list[dict]], str | None]


def _clarification(message: str, place_request: dict) -> dict:
    return {
        "response_kind": "clarify",
        "message": message,
        "route": None,
        "route_kind": None,
        "candidates": None,
        "needs_input": True,
        "place_request": place_request,
        "clarify": {"question": message, "options": []},
        "suggestions": None,
        "turns": 0,
    }


def review_pending_place_goal(
    query: str,
    place_request: dict | None,
    selected_poi_id: str | None,
    hooks: PlaceRequestGoalReviewHooks,
) -> PlaceRequestGoalReview:
    """Reject ambiguous or inconsistent whole-trip edits before place lookup."""
    has_pending_selection = (
        isinstance(place_request, dict)
        and place_request.get("pending_slot") == "selection"
        and bool(place_request.get("completed_legs"))
    )
    goal_clauses = _place_goal_clauses(query, place_request) if has_pending_selection else []
    goal_text = "，".join(goal_clauses) if has_pending_selection else str(query or "")
    confirmed_goal = _explicit_global_place_strategy(goal_text)
    unhandled_goal_clause = has_pending_selection and _has_unhandled_place_goal_clause(goal_clauses)
    changed_constraints = False
    if has_pending_selection and confirmed_goal:
        try:
            original = _place_tool_constraints(place_request.get("constraints") or {})
            corrected = hooks.apply_place_request_correction(place_request, query)
            changed_constraints = (
                _place_tool_constraints(corrected.get("constraints") or {}) != original
            )
        except (TypeError, ValueError):
            changed_constraints = True

    unresolved = place_request.get("unresolved_route_requirements") if isinstance(place_request, dict) else None
    if unresolved:
        pending = deepcopy(place_request)
        if confirmed_goal and not _place_has_scoped_goal(pending):
            pending["strategy"] = confirmed_goal
            pending["confirmed_strategy_override"] = confirmed_goal
        if _PLACE_UNSCOPED_SLOPE.search(unresolved):
            question = (
                "上一轮避坡要求的范围或前序段约束尚未确认，不能安全改写前序路线，"
                "目前也不支持分段避坡。原话和已选地点保留在当前记录供查看；"
                "刷新会开始新对话，不会自动继承，请重新输入完整行程、地点、避坡范围和路线目标。"
            )
        elif _PLACE_STEP_CONSTRAINT.search(unresolved):
            question = (
                "上一轮通行约束与前序段记录不同，尚未重新核验，不能直接交付路线。"
                "原话和已选地点保留在当前记录供查看；刷新会开始新对话，不会自动继承，"
                "请重新输入完整行程、地点、通行约束和路线目标。"
            )
        else:
            question = (
                "上一轮仍有无法可靠处理的附加要求，不能忽略后生成路线。原话和已选地点保留在当前记录供查看；"
                "刷新会开始新对话，不会自动继承，请重新输入完整行程、地点、全部条件和路线目标。"
            )
        return PlaceRequestGoalReview(
            pending, confirmed_goal, _clarification(question, pending),
        )

    if (
        has_pending_selection
        and _PLACE_STRATEGY_MENTION.search(goal_text)
        and (unhandled_goal_clause or changed_constraints or not confirmed_goal
             or _place_has_scoped_goal(place_request))
    ):
        pending = deepcopy(place_request)
        selected = selected_poi_id
        if not selected and pending.get("pending_slot") == "selection":
            selected = hooks.selected_candidate_from_text(
                query,
                pending.get("candidate_poi_ids") or [],
                pending.get("candidate_places") or [],
            )
        if selected in (pending.get("candidate_poi_ids") or []):
            pending["selected_poi_id"] = selected
        if _PLACE_UNSCOPED_SLOPE.search(goal_text) or unhandled_goal_clause or changed_constraints:
            pending["unresolved_route_requirements"] = str(query or "")[:2000]
            if confirmed_goal and not _place_has_scoped_goal(pending):
                pending["strategy"] = confirmed_goal
                pending["confirmed_strategy_override"] = confirmed_goal
            if _PLACE_UNSCOPED_SLOPE.search(goal_text):
                question = (
                    "避坡要求的范围或前序段约束尚未确认，不能安全改写前序路线，"
                    "目前也不支持分段避坡。原话和已选地点保留在当前记录供查看；"
                    "刷新会开始新对话，不会自动继承，请重新输入完整行程、地点、避坡范围和路线目标。"
                )
            elif changed_constraints:
                question = (
                    "新通行约束与前序段记录不同，尚未重新核验，不能直接交付路线。"
                    "原话和已选地点保留在当前记录供查看；刷新会开始新对话，不会自动继承，"
                    "请重新输入完整行程、地点、通行约束和路线目标。"
                )
            else:
                question = (
                    "这次修改包含无法可靠处理的附加要求，未忽略条件生成路线。"
                    "原话和已选地点保留在当前记录供查看；刷新会开始新对话，不会自动继承，"
                    "请重新输入完整行程、地点、全部条件和路线目标。"
                )
        elif _place_has_scoped_goal(pending):
            question = (
                "原行程包含分段策略，暂不能自动覆盖。请保留原策略并重新选择，"
                "或点击刷新后重新说明完整行程。"
            )
        else:
            question = (
                "路线目标的适用范围或含义不明确。请明确回复“全程风景优先”、"
                "“全程最短路线”或“全程平坦优先”；当前行程和已选地点已保留。"
            )
        return PlaceRequestGoalReview(
            pending, confirmed_goal, _clarification(question, pending),
        )

    return PlaceRequestGoalReview(place_request, confirmed_goal, None)
