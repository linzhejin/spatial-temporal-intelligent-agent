"""Resolve named POI choices and explicit activity changes for saved requests."""

from collections.abc import Callable
from copy import deepcopy
from dataclasses import dataclass
import re

from agents import tools as agent_tools


@dataclass(frozen=True)
class PlaceRequestChoiceRequest:
    query: str
    place_request: dict | None
    external_selection: str | None
    context_is_dict: bool
    confirmed_goal: str | None


@dataclass(frozen=True)
class PlaceRequestChoiceHooks:
    explicit_named_place_choice: Callable[[str], str | None]
    place_activity_revision: Callable[[dict | None, str], tuple[str, dict | None] | None]
    selected_candidate_from_text: Callable[[str, list[str], list[dict]], str | None]
    exact_local_place_choices: Callable[[str], list[dict]]
    apply_place_request_correction: Callable[[dict, str], dict]


@dataclass(frozen=True)
class PlaceRequestChoiceResult:
    place_request: dict | None
    selected_poi_id: str | None
    fresh_named_choice: bool
    activity_revision: tuple[str, dict | None] | None
    response: dict | None


def _clarification(message: str, place_request: dict | None) -> dict:
    return {
        "response_kind": "clarify",
        "message": message,
        "route": None,
        "route_kind": None,
        "candidates": None,
        "needs_input": True,
        "clarify": {"question": message, "options": []},
        "place_request": place_request,
        "suggestions": None,
        "turns": 0,
    }


def resolve_place_request_choice(
    request: PlaceRequestChoiceRequest,
    hooks: PlaceRequestChoiceHooks,
) -> PlaceRequestChoiceResult:
    """Apply an activity revision or resolve a choice against its saved list."""
    query = request.query or ""
    place_request = request.place_request
    named_choice = (
        hooks.explicit_named_place_choice(query)
        if isinstance(place_request, dict)
        and place_request.get("pending_slot") == "selection"
        and not request.external_selection
        else None
    )
    activity_revision = hooks.place_activity_revision(place_request, query)
    if named_choice and activity_revision:
        known_candidate = hooks.selected_candidate_from_text(
            query,
            place_request.get("candidate_poi_ids") or [],
            place_request.get("candidate_places") or [],
        )
        exact_local = hooks.exact_local_place_choices(named_choice)
        if not known_candidate and not exact_local:
            named_choice = None
    if named_choice:
        activity_revision = None
    if (
        request.confirmed_goal
        and activity_revision
        and len(re.findall(r"改成|改为|换成|换为|换去", str(query))) == 1
        and re.search(
            r"(?:改成|改为|换成|换为)\s*(?:全程)?(?:风景优先|景观优先|平坦优先|最短)",
            str(query),
        )
    ):
        activity_revision = None

    if (
        isinstance(place_request, dict)
        and place_request.get("unresolved_revision")
        and not re.fullmatch(
            r"\s*(?:只|仅)(?:把)?(?:当前)?(?:用餐|餐饮|吃饭)?"
            r"(?:改成|改为|换成|换为)(?:食堂|餐厅|快餐)\s*[。！!]?\s*",
            query,
        )
    ):
        pending = deepcopy(place_request)
        question = (
            "上一轮还有未确认的修改，暂不能选择旧候选。请回复“只改成食堂”“只改成餐厅”或“只改成快餐”；"
            "其他修改请点击页面“刷新”，重新输入完整行程。"
        )
        return PlaceRequestChoiceResult(
            pending, None, False, activity_revision, _clarification(question, pending),
        )

    place_request = (
        deepcopy(place_request)
        if activity_revision and not activity_revision[1]
        else hooks.apply_place_request_correction(place_request, query)
        if isinstance(place_request, dict)
        else None
    )
    if (
        isinstance(place_request, dict)
        and place_request.get("pending_slot") == "selection"
        and place_request.get("completed_legs")
        and request.confirmed_goal
        and not activity_revision
    ):
        place_request["confirmed_strategy_override"] = request.confirmed_goal
    if activity_revision:
        replacement, intent = activity_revision
        place_request.update({
            "selected_poi_id": None,
            "candidate_poi_ids": [],
            "candidate_places": [],
            "candidate_pool": [],
        })
        if not intent:
            place_request["unresolved_revision"] = str(query)
            question = (
                "这次修改包含暂不能可靠处理的阶段或条件，尚未应用。"
                "请回复“只改成食堂”“只改成餐厅”或“只改成快餐”；"
                "其他修改请点击页面“刷新”，重新输入完整行程。"
            )
            return PlaceRequestChoiceResult(
                place_request, None, False, activity_revision,
                _clarification(question, place_request),
            )
        place_request.update({
            "original_query": replacement,
            "activities": list(intent.get("activities") or []),
            "subcategories": list(intent.get("subcategories") or []),
            "pending_slot": "follow_up",
            "unresolved_revision": None,
        })

    external_selection = request.external_selection
    if (
        external_selection
        and not activity_revision
        and (
            not place_request
            or place_request.get("pending_slot") != "selection"
            or external_selection not in (place_request.get("candidate_poi_ids") or [])
        )
    ):
        question = "这个候选已不属于当前列表，请按最新结果重新选择。"
        return PlaceRequestChoiceResult(
            place_request, None, False, activity_revision,
            _clarification(question, place_request),
        )

    selected_poi_id = (
        None
        if activity_revision
        else (external_selection or (place_request or {}).get("selected_poi_id"))
        if request.context_is_dict
        else None
    )
    fresh_named_choice = False
    if named_choice and place_request and not external_selection:
        listed = hooks.selected_candidate_from_text(
            query,
            place_request.get("candidate_poi_ids") or [],
            place_request.get("candidate_places") or [],
        )
        exact = hooks.exact_local_place_choices(named_choice)
        if listed and (str(listed).startswith("amap:") or not exact):
            selected_poi_id = listed
        elif len(exact) != 1:
            question = (
                f"“{named_choice}”对应多个地点，请说出更完整的名称。"
                if exact else f"无法确认“{named_choice}”是哪个地点，请补充完整名称或从候选中选择。"
            )
            return PlaceRequestChoiceResult(
                place_request, selected_poi_id, False, activity_revision,
                _clarification(question, place_request),
            )
        else:
            place = exact[0]
            activities = place_request.get("activities") or []
            if activities and not agent_tools.matches_activities(place, activities):
                labels = "、".join(
                    agent_tools.ACTIVITY_LABELS.get(item, item) for item in activities
                )
                question = (
                    f"你指定了{place.get('name')}，但当前资料无法确认它满足“{labels}”需求。"
                    "请另选地点，或重新说明只需前往该地点。"
                )
                return PlaceRequestChoiceResult(
                    place_request, selected_poi_id, False, activity_revision,
                    _clarification(question, place_request),
                )
            selected_poi_id = place.get("id")
            fresh_named_choice = bool(selected_poi_id)
            if selected_poi_id and selected_poi_id not in (place_request.get("candidate_poi_ids") or []):
                previous_ids = list(place_request.get("candidate_poi_ids") or [])[:19]
                place_request["candidate_poi_ids"] = [*previous_ids, selected_poi_id]
                place_request["candidate_places"] = [
                    item for item in (place_request.get("candidate_places") or [])
                    if isinstance(item, dict) and item.get("poi_id") in previous_ids
                ]

    if (
        not selected_poi_id
        and place_request
        and place_request.get("pending_slot") == "selection"
    ):
        selected_poi_id = hooks.selected_candidate_from_text(
            query,
            place_request.get("candidate_poi_ids") or [],
            place_request.get("candidate_places") or [],
        )
    return PlaceRequestChoiceResult(
        place_request, selected_poi_id, fresh_named_choice, activity_revision, None,
    )
