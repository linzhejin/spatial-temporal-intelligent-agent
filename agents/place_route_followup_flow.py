"""处理补充起点或目的地后继续规划的多轮请求。"""

import re
from dataclasses import dataclass
from typing import Callable


@dataclass(frozen=True)
class PlaceRouteFollowupRequest:
    query: str
    active_request: object
    place_request: object
    previous_route_state: object
    coord_start: object
    travel_mode: str | None
    uid: str | None


@dataclass(frozen=True)
class PlaceRouteFollowupHooks:
    named_destination_followup: Callable[[str], bool]
    explicit_start_name: Callable[[str], str | None]
    recommendation_near_reference_from_text: Callable[[str], object]
    ordered_via_request: Callable[[str], bool]
    named_via_request: Callable[[str], bool]
    find_poi_ambiguous: Callable[[str], tuple]
    detect_travel_mode: Callable[[str], tuple]
    detect_strategy_hint: Callable[[str], str | None]
    place_request_state: Callable[..., dict]
    execute_tool: Callable[..., tuple]
    normalize_timings: Callable[..., dict]
    build_route_message: Callable[[dict], str]
    road_condition_feedback: Callable[[dict, str], str]


def handle(request: PlaceRouteFollowupRequest, hooks: PlaceRouteFollowupHooks) -> dict | None:
    """识别尚未给出起点或目的地的续接请求并完成确定性处理。"""
    query = request.query
    active_request = request.active_request
    place_request = request.place_request
    coord_start = request.coord_start

    if (
        not isinstance(coord_start, dict)
        and not hooks.explicit_start_name(query)
        and not isinstance(place_request, dict)
        and not (
            request.previous_route_state and hooks.named_destination_followup(query)
        )
        and not hooks.recommendation_near_reference_from_text(query)
        and not hooks.ordered_via_request(query)
        and not hooks.named_via_request(query)
        and not re.search(r"先.+(?:然后|再|接着|最后)", query)
    ):
        destination_match = re.match(
            r"^(?:我想|我要|请|帮我|麻烦)?\s*(?:带我去|导航到|前往|去|到)\s*([^，,。；;]+)",
            query.strip(),
        )
        destination_name = (
            re.split(
                r"(?=不走|避开|不要走|查天气|顺便|同时|起点)",
                destination_match.group(1),
                maxsplit=1,
            )[0].strip()
            if destination_match
            else ""
        )
        destination, alternatives = (
            hooks.find_poi_ambiguous(destination_name)
            if destination_name
            else (None, [])
        )
        if destination and not alternatives:
            mode = (
                request.travel_mode
                if request.travel_mode in {"walk", "bike", "drive"}
                else "walk"
            )
            detected_mode, explicit_mode = hooks.detect_travel_mode(query)
            if explicit_mode:
                mode = detected_mode
            constraints = {}
            if re.search(r"(?:不走|避开|不要走|绕开)(?:楼梯|台阶)", query):
                constraints["avoid_steps"] = True
            if re.search(r"避坡|少爬坡|不想爬坡|避开陡坡", query):
                constraints["avoid_slope"] = True
            pending = hooks.place_request_state(
                query,
                pending_slot="start",
                selected_poi_id=destination["id"],
                constraints=constraints,
                mode=mode,
            )
            question = "你从哪里出发？可以点地图起点，或告诉我所在地点。"
            return {
                "response_kind": "clarify",
                "message": question,
                "route": None,
                "route_kind": None,
                "candidates": None,
                "clarify": {
                    "question": question,
                    "options": ["地图上选起点", "告诉我所在地点"],
                },
                "place_request": pending,
                "suggestions": None,
                "turns": 0,
            }

    if (
        isinstance(active_request, str)
        and not place_request
        and not (
            hooks.ordered_via_request(active_request)
            or hooks.named_via_request(active_request)
            or re.search(r"先.+(?:然后|再|接着|最后)", active_request)
        )
        and re.search(r"带我过去|带我去那(?:里|儿)|去那(?:里|儿)|到那(?:里|儿)", query)
    ):
        destination_match = re.search(
            r"(?:目的地(?:是|为|设为|[:：])|导航到|前往|去|到)\s*([^，,。；;]+)",
            active_request,
        )
        destination_name = (
            re.split(r"(?:不走|避开|查天气|顺便)", destination_match.group(1))[0].strip()
            if destination_match
            else ""
        )
        destination, alternatives = (
            hooks.find_poi_ambiguous(destination_name)
            if destination_name
            else (None, [])
        )
        if destination and not alternatives:
            start_name = hooks.explicit_start_name(query) or hooks.explicit_start_name(active_request)
            start_ref = (
                {"type": "poi", "name": start_name}
                if start_name
                else {
                    "type": "coord",
                    "name": coord_start.get("name") or "我的位置",
                    "lng": coord_start["lng"],
                    "lat": coord_start["lat"],
                }
                if isinstance(coord_start, dict)
                else None
            )
            if not start_ref:
                question = "目的地已记住。请告诉我从哪里出发，或在地图上设置起点。"
                return {
                    "response_kind": "clarify",
                    "message": question,
                    "route": None,
                    "route_kind": None,
                    "candidates": None,
                    "clarify": {"question": question, "options": []},
                    "suggestions": None,
                    "turns": 0,
                }
            mode = (
                request.travel_mode
                if request.travel_mode in {"walk", "bike", "drive"}
                else "walk"
            )
            for text in (active_request, query):
                detected_mode, explicit_mode = hooks.detect_travel_mode(text)
                if explicit_mode:
                    mode = detected_mode
            route_args = {
                "start": start_ref,
                "end": {
                    "type": "poi",
                    "poi_id": destination["id"],
                    "name": destination["name"],
                },
                "mode": mode,
            }
            full_request = active_request + " " + query
            constraints = {}
            if re.search(r"(?:不走|避开|不要走|绕开)(?:楼梯|台阶)", full_request):
                constraints["avoid_steps"] = True
            if re.search(r"避坡|少爬坡|不想爬坡|避开陡坡", full_request):
                constraints["slope"] = "avoid"
            if re.search(r"(?:可以|允许)(?:走|经过)?(?:楼梯|台阶)|不(?:用|需要)避开(?:楼梯|台阶)", query):
                constraints.pop("avoid_steps", None)
            if re.search(r"不(?:用|需要)(?:再)?避(?:开)?(?:陡坡|坡)|可以(?:爬|走)(?:坡|陡坡)", query):
                constraints.pop("slope", None)
            if constraints:
                route_args["constraints"] = constraints
            explicit_strategy = hooks.detect_strategy_hint(full_request)
            if explicit_strategy == "greenery":
                route_args["strategy"] = "greenery"
            if re.search(r"平坦优先|少爬坡|少走坡", full_request):
                route_args["weights"] = {"distance": 0.2, "slope": 0.6, "scenery": 0.2}
            elif re.search(r"风景优先|景观优先|看风景|风景好", full_request):
                route_args["weights"] = {"distance": 0.15, "slope": 0.15, "scenery": 0.7}
            if explicit_strategy == "greenery":
                route_args.pop("weights", None)
            result, artifact = hooks.execute_tool(
                "plan_route", route_args, {"query": active_request + " " + query, "uid": request.uid}
            )
            route = (artifact or {}).get("route") if isinstance(artifact, dict) else None
            if route:
                route["timings_ms"] = hooks.normalize_timings(route.get("timings_ms"), agent=0.0)
                return {
                    "response_kind": "route",
                    "message": hooks.build_route_message(route)
                    + hooks.road_condition_feedback(route, full_request),
                    "route": route,
                    "route_kind": "direct",
                    "candidates": None,
                    "clarify": None,
                    "suggestions": None,
                    "turns": 0,
                }
            return {
                "response_kind": "chat",
                "message": (result or {}).get("message") or "路线暂时无法核验，没有显示路线。",
                "route": None,
                "route_kind": None,
                "candidates": None,
                "clarify": None,
                "suggestions": None,
                "turns": 0,
            }

    if (
        not place_request
        and re.search(r"天气|气温|下雨|降雨", query)
        and not (
            isinstance(active_request, str)
            and (
                hooks.ordered_via_request(active_request)
                or hooks.named_via_request(active_request)
            )
        )
        and re.search(r"带我过去|带我去那(?:里|儿)|去那(?:里|儿)|到那(?:里|儿)", query)
    ):
        start_name = hooks.explicit_start_name(query)
        start_ref = (
            {"type": "poi", "name": start_name}
            if start_name
            else {
                "type": "coord",
                "name": coord_start.get("name") or "我的位置",
                "lng": coord_start["lng"],
                "lat": coord_start["lat"],
            }
            if isinstance(coord_start, dict)
            else None
        )
        question = "你想去哪个地点？目的地明确后，我会从你说的起点规划路线。"
        pending = hooks.place_request_state(
            query,
            pending_slot="destination",
            start=start_ref,
            mode=request.travel_mode
            if request.travel_mode in {"walk", "bike", "drive"}
            else "walk",
        )
        return {
            "response_kind": "clarify",
            "message": question,
            "route": None,
            "route_kind": None,
            "candidates": None,
            "clarify": {"question": question, "options": []},
            "place_request": pending,
            "suggestions": None,
            "turns": 0,
        }

    return None
