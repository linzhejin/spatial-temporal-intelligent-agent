"""多段路线的核验、重算与合并。"""

import logging
import math
from collections.abc import Callable
from copy import deepcopy
from dataclasses import dataclass

from agents import tools as agent_tools
from agents.place_request import _PLACE_STRATEGY_MENTION, _has_stage_scoped_place_goal
from agents.place_route_validation import (
    _place_route_constraint_issue,
    _place_route_join_issue,
    _place_strategy_signature,
    _place_tool_constraints,
)
from agents.route_messages import _build_route_message, _detour_feedback
from spatial.route_constraints import positive_budget

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class PlaceFlowHooks:
    """Callbacks resolved by the planner at call time so tests and adapters can override them."""

    route_join_issue: Callable
    route_constraint_issue: Callable
    route_snapshot_issue: Callable
    replan_changed: Callable


def _route_message_with_detour(route: dict, request: str) -> str:
    message = _build_route_message(route)
    feedback = _detour_feedback(route, request)
    return message if not feedback or feedback in message else message + feedback


def _add_combined_direct_reference(
    route: dict, legs: list[dict], request: str, uid, *, hooks: PlaceFlowHooks | None = None
) -> None:
    """Add a verified comparison only if the current snapshot still matches both legs."""
    if not _detour_feedback(route, request):
        return
    route.pop("direct_reference_length_m", None)
    route.pop("direct_reference_verified", None)
    try:
        from agents.route_state import current_road_condition_version

        first, last = legs[0]["route_state"], legs[-1]["route_state"]
        route_join_issue = hooks.route_join_issue if hooks else _place_route_join_issue
        route_constraint_issue = (
            hooks.route_constraint_issue if hooks else _place_route_constraint_issue
        )
        if route_join_issue(legs) or route_constraint_issue(
            legs, first.get("hard_constraints") or {}
        ):
            return
        fresh, error = agent_tools._prepare_route_context({"query": request, "uid": uid})
        if error:
            return
        graph = fresh["_route_graph_snapshot"]
        conditions = fresh["_route_conditions_snapshot"]
        data_version = agent_tools._data_version_for_graph(graph)
        event_version = current_road_condition_version(conditions)
        if any(
            state.get("data_version") != data_version
            or state.get("road_condition_version") != event_version
            for state in (first, last)
        ):
            return
        strategy = first["strategy"]
        args = {
            "start": deepcopy(first["start"]),
            "end": deepcopy(last["end"]),
            "mode": first["travel_mode"],
            "constraints": deepcopy(first["hard_constraints"]),
            "strategy": strategy["name"],
            "strategy_source": strategy.get("source", "explicit_nl"),
        }
        if strategy.get("weights") is not None:
            args["weights"] = deepcopy(strategy["weights"])
        result, artifact = agent_tools.execute_tool("plan_route", args, fresh)
        direct = artifact.get("route") if isinstance(artifact, dict) else None
        if (
            not isinstance(direct, dict)
            or (direct.get("route_verification") or {}).get("status") != "pass"
        ):
            return
        state = direct.get("route_state") or {}
        if (
            state.get("data_version") != data_version
            or state.get("road_condition_version") != event_version
            or state.get("travel_mode") != first["travel_mode"]
            or state.get("hard_constraints") != first["hard_constraints"]
            or _place_strategy_signature(state.get("strategy"))
            != _place_strategy_signature(strategy)
            or current_road_condition_version(agent_tools.list_conditions(strict=True))
            != event_version
            or agent_tools._data_version_for_graph(graph) != data_version
        ):
            return
        route["direct_reference_length_m"] = direct.get("recommended_length_m")
        route["direct_reference_verified"] = True
    except Exception:
        logger.warning("无法核实全程绕行比较", exc_info=True)


def _join_leg_paths(legs: list[dict], field: str) -> list:
    joined = []
    for leg in legs:
        part = leg.get(field) or []
        if joined and part and joined[-1] == part[0]:
            part = part[1:]
        joined.extend(part)
    return joined


def _place_replan_notice(reason: str | None) -> str:
    """Name an environmental change only when the snapshot check observed it."""
    if reason == "当前路况已更新":
        return "路况发生变化，已按当前数据重新规划全程。"
    if reason == "当前路网或地点数据已更新":
        return "路网或地点数据发生变化，已按当前数据重新规划全程。"
    return "已按当前数据重新规划全程。"


def _replan_changed_place_route(legs: list[dict], context: dict) -> tuple:
    """Replan equivalent ordered legs using one fresh snapshot, or fail closed."""
    from agents.route_state import (
        current_data_version,
        current_road_condition_version,
        validate_route_state,
    )

    try:
        states = [validate_route_state(leg.get("route_state")) for leg in legs]
        if len(states) < 2 or any(state["route_kind"] not in {"direct", "via"} for state in states):
            raise ValueError("暂不支持自动重算这种行程")
        first = states[0]
        if any(
            state["travel_mode"] != first["travel_mode"]
            or state["hard_constraints"] != first["hard_constraints"]
            for state in states
        ):
            raise ValueError("各段方式或约束不同，无法安全合并重算")
        override = context.get("confirmed_strategy_override")
        if override is None:
            if any(
                _place_strategy_signature(state["strategy"])
                != _place_strategy_signature(first["strategy"])
                for state in states
            ):
                raise ValueError("各段路线策略不同，尚未确认整程策略")
            strategy = first["strategy"]
        else:
            if (
                override not in {"shortest", "recommended", "scenery", "flat", "greenery"}
                or states[-1]["strategy"].get("name") != override
                or _has_stage_scoped_place_goal(context.get("task_root_query") or "")
                or any(
                    _has_stage_scoped_place_goal(state.get("original_query") or "")
                    for state in states
                )
                or any(
                    isinstance(item, dict)
                    and _PLACE_STRATEGY_MENTION.search(str(item.get("query") or ""))
                    for item in context.get("follow_up_requests") or []
                )
            ):
                raise ValueError("整程策略或分段需求无法确认")
            strategy = states[-1]["strategy"]
        if "task_constraints" in context:
            requested = context["task_constraints"]
            expected_constraints = _place_tool_constraints(requested)
            actual_constraints = {
                key: value for key, value in first["hard_constraints"].items() if value
            }
            if expected_constraints != actual_constraints:
                raise ValueError("路线没有保留全部任务约束")
        pois = agent_tools.load_pois()

        def endpoint(value):
            if not isinstance(value, dict):
                raise ValueError("地点信息不完整")
            if value.get("type") == "coord":
                point = value.get("coordinates") or value
                lng, lat = float(point["lng"]), float(point["lat"])
                if not (
                    math.isfinite(lng)
                    and math.isfinite(lat)
                    and -180 <= lng <= 180
                    and -90 <= lat <= 90
                ):
                    raise ValueError("地点坐标无效")
                return {
                    "type": "coord",
                    "name": value.get("name") or "地图选点",
                    "coordinates": {"lng": lng, "lat": lat},
                }, ("coord", lng, lat)
            selected = value.get("poi_id")
            if selected:
                found = [poi for poi in pois if poi.get("id") == selected]
            else:
                name = value.get("name")
                found = [
                    poi
                    for poi in pois
                    if isinstance(name, str)
                    and name
                    and name in [poi.get("name"), *(poi.get("aliases") or [])]
                ]
            if len(found) != 1 or not found[0].get("id"):
                raise ValueError("已选地点无法唯一确认，请重新选择")
            poi = found[0]
            return {"type": "poi", "name": poi["name"], "poi_id": poi["id"]}, ("poi", poi["id"])

        ordered, identities = [], []
        for index, state in enumerate(states):
            start, start_id = endpoint(state["start"])
            if index and start_id != identities[-1]:
                raise ValueError("各段地点衔接无法确认")
            if not index:
                ordered.append(start)
                identities.append(start_id)
            if state["route_kind"] == "via":
                via = state.get("via") or {}
                points = via.get("points") if via.get("type") == "multi" else [via]
                if not isinstance(points, list) or not points:
                    raise ValueError("途经点信息不完整")
                for point in points:
                    item, identity = endpoint(point)
                    ordered.append(item)
                    identities.append(identity)
            item, identity = endpoint(state["end"])
            ordered.append(item)
            identities.append(identity)
        if any(a == b for a, b in zip(identities, identities[1:])):
            raise ValueError("相邻地点重复，暂不能安全自动重算")
        if len(ordered) - 2 > agent_tools._MAX_VIA_POINTS:
            raise ValueError("途经点数量超过自动重算上限")

        fresh, error = agent_tools._prepare_route_context(
            {key: context[key] for key in ("query", "uid") if key in context}
        )
        if error:
            return None, error.get("message") or "暂时无法获取当前路况"
        snapshot = fresh["_route_conditions_snapshot"]
        version = current_road_condition_version(snapshot)
        data_version = agent_tools._data_version_for_graph(fresh["_route_graph_snapshot"])
        if data_version == "unavailable":
            raise ValueError("当前路网版本无法确认")
        args = {
            "start": ordered[0],
            "end": ordered[-1],
            "via_points": ordered[1:-1],
            "mode": first["travel_mode"],
            "constraints": deepcopy(first["hard_constraints"]),
            "strategy": strategy["name"],
            "strategy_source": strategy.get("source", "explicit_nl"),
        }
        if strategy.get("weights") is not None:
            args["weights"] = deepcopy(strategy["weights"])
        result, artifact = agent_tools.execute_tool("plan_via_route", args, fresh)
        route = artifact.get("route") if isinstance(artifact, dict) else None
        if (
            not isinstance(route, dict)
            or (route.get("route_verification") or {}).get("status") != "pass"
        ):
            return None, (result or {}).get("message") or "当前条件下无法核验完整路线"
        new_state = validate_route_state(route.get("route_state"))
        actual_via = new_state.get("via") or {}
        actual_points = (
            actual_via.get("points") if actual_via.get("type") == "multi" else [actual_via]
        )
        actual_refs = [new_state["start"], *actual_points, new_state["end"]]
        actual_ids = [endpoint(item)[1] for item in actual_refs]
        if (
            actual_ids != identities
            or new_state.get("travel_mode") != first["travel_mode"]
            or new_state.get("hard_constraints") != first["hard_constraints"]
            or _place_strategy_signature(new_state["strategy"])
            != _place_strategy_signature(strategy)
            or new_state.get("data_version") != data_version
            or new_state.get("road_condition_version") != version
        ):
            raise ValueError("重算结果与原行程或快照不一致")
        if (
            current_road_condition_version(agent_tools.list_conditions(strict=True)) != version
            or current_data_version() != data_version
        ):
            raise ValueError("路况或路网再次变化，请重试")
        return route, None
    except (KeyError, TypeError, ValueError, OverflowError):
        return None, "无法确认各段地点、约束或最新路况，请保留原需求后重试。"
    except Exception:
        logger.exception("按最新快照重算完整行程失败")
        return None, "当前无法可靠重算完整行程，请稍后重试。"


def _combine_route_paths_and_metrics(legs: list[dict], combined: dict) -> None:
    """Merge leg geometry, distances, steps and endpoint details."""
    combined["start_name"] = legs[0].get("start_name", "")
    combined["recommended"] = _join_leg_paths(legs, "recommended")
    if all(leg.get("shortest") for leg in legs):
        combined["shortest"] = _join_leg_paths(legs, "shortest")
    else:
        combined.pop("shortest", None)
    for field in ("recommended_edge_ids", "shortest_edge_ids"):
        if all(isinstance(leg.get(field), list) for leg in legs):
            combined[field] = [edge for leg in legs for edge in leg[field]]
        else:
            combined.pop(field, None)
    for field in (
        "recommended_length_m",
        "shortest_length_m",
        "distance_m",
        "duration_min",
        "shortest_duration_min",
    ):
        if all(isinstance(leg.get(field), (int, float)) for leg in legs):
            combined[field] = round(sum(leg[field] for leg in legs), 2)
        elif field == "distance_m" and all(
            isinstance(leg.get("recommended_length_m"), (int, float)) for leg in legs
        ):
            combined[field] = round(sum(leg["recommended_length_m"] for leg in legs), 2)
        else:
            combined.pop(field, None)
    combined["legs"] = deepcopy(legs)
    combined["steps"] = agent_tools._merge_leg_steps(legs)
    combined["pois"] = [poi for leg in legs for poi in leg.get("pois") or []]
    combined["via"] = {
        "type": "multi",
        "points": [{"name": leg.get("end_name", "")} for leg in legs[:-1]],
    }
    combined["degraded"] = any(bool(leg.get("degraded")) for leg in legs)


def _combine_route_verification(legs: list[dict], combined: dict) -> None:
    """Mark the assembled route verified only when every leg and join passes."""
    leg_proofs = [leg.get("route_verification") for leg in legs]
    first_state = legs[0].get("route_state") or {}
    combined_constraints = deepcopy(first_state.get("hard_constraints") or {})
    if combined_constraints.get("slope") == "avoid":
        combined_constraints.pop("slope")
        combined_constraints["avoid_slope"] = True
    if (
        all(isinstance(proof, dict) and proof.get("status") == "pass" for proof in leg_proofs)
        and _place_route_join_issue(legs) is None
        and _place_route_constraint_issue(legs, combined_constraints) is None
    ):
        combined["route_verification"] = {
            "status": "pass",
            "scope": "verified_legs_and_checked_join",
            "field_truth_verified": False,
            "leg_count": len(legs),
        }
    else:
        combined.pop("route_verification", None)
    combined["length_capped"] = any(bool(leg.get("length_capped")) for leg in legs)
    combined["hard_budget_fallback"] = any(bool(leg.get("hard_budget_fallback")) for leg in legs)
    combined["shortest_baseline_feasible"] = all(
        leg.get("shortest_baseline_feasible") is True for leg in legs
    )
    statuses = [leg.get("filter_status") for leg in legs if leg.get("filter_status")]
    if statuses:
        combined["filter_status"] = ";".join(dict.fromkeys(statuses))
    if all(isinstance(leg.get("endpoint_access"), dict) for leg in legs):
        combined["endpoint_access"] = {
            "start": legs[0]["endpoint_access"].get("start"),
            "via": [leg["endpoint_access"].get("end") for leg in legs[:-1]],
            "end": legs[-1]["endpoint_access"].get("end"),
            "max_snap_m": legs[-1]["endpoint_access"].get("max_snap_m"),
        }


def _combine_route_event_summaries(legs: list[dict], combined: dict) -> None:
    """Merge road-event evidence only when all legs use the same snapshot."""
    states = [leg.get("route_state") for leg in legs]
    event_versions = [
        (state.get("data_version"), state.get("road_condition_version"))
        for state in states
        if isinstance(state, dict)
    ]
    if (
        len(event_versions) == len(legs)
        and len(set(event_versions)) == 1
        and all(isinstance(value, str) and value for value in event_versions[0])
        and all(isinstance(leg.get("route_events"), list) for leg in legs)
    ):
        notices, seen = [], {}
        for leg_index, leg in enumerate(legs, 1):
            for event in leg["route_events"]:
                if not isinstance(event, dict):
                    continue
                identifier = event.get("id")
                if isinstance(identifier, (str, int)) and not isinstance(identifier, bool):
                    if identifier in seen:
                        existing = seen[identifier]
                        mode = leg.get("mode")
                        if (
                            mode in {"walk", "bike", "drive"}
                            and mode not in existing["travel_modes"]
                        ):
                            existing["travel_modes"].append(mode)
                        if leg_index not in existing["leg_indices"]:
                            existing["leg_indices"].append(leg_index)
                        continue
                entry = deepcopy(event)
                entry["travel_modes"] = (
                    [leg["mode"]] if leg.get("mode") in {"walk", "bike", "drive"} else []
                )
                entry["leg_indices"] = [leg_index]
                if isinstance(identifier, (str, int)) and not isinstance(identifier, bool):
                    seen[identifier] = entry
                notices.append(entry)
        combined["route_events"] = notices
        combined["route_events_status"] = "complete"
        if all(isinstance(leg.get("road_condition_overview"), list) for leg in legs):
            overview = {}
            for leg in legs:
                for event in leg["road_condition_overview"]:
                    if not isinstance(event, dict):
                        continue
                    key = event.get("id")
                    if not isinstance(key, (str, int)) or isinstance(key, bool):
                        key = (event.get("name"), event.get("road_name"), event.get("action"))
                    if key not in overview:
                        overview[key] = {**deepcopy(event), "travel_modes": []}
                    mode = leg.get("mode")
                    if (
                        mode in {"walk", "bike", "drive"}
                        and mode not in overview[key]["travel_modes"]
                    ):
                        overview[key]["travel_modes"].append(mode)
            combined["road_condition_overview"] = list(overview.values())
            combined["road_conditions_applied"] = len(overview)
            if len({leg.get("mode") for leg in legs}) > 1:
                combined["road_condition_scope"] = "multi_mode"
        else:
            combined.pop("road_condition_overview", None)
            combined["road_conditions_applied"] = None
    else:
        combined.pop("route_events", None)
        combined["route_events_status"] = "unknown"
        combined.pop("road_condition_overview", None)
        combined["road_conditions_applied"] = None


def _combine_route_state(legs: list[dict], combined: dict) -> None:
    """Create a reusable whole-route state when leg constraints agree."""
    from agents.route_state import build_route_state

    states = [leg.get("route_state") for leg in legs]
    if all(isinstance(state, dict) for state in states):
        data_versions = {state.get("data_version") for state in states}
        road_versions = {state.get("road_condition_version") for state in states}
        same_modes = len({state.get("travel_mode") for state in states}) == 1
        same_constraints = all(
            state.get("hard_constraints") == states[0].get("hard_constraints") for state in states
        )
        if (
            len(data_versions) == len(road_versions) == 1
            and same_modes
            and same_constraints
            and all(state.get("route_kind") in {"direct", "via"} for state in states)
        ):
            constraints = states[0].get("hard_constraints") or {}
            try:
                max_distance = positive_budget(constraints, "max_distance_m")
                max_duration = positive_budget(constraints, "max_duration_s")
                if max_distance is not None:
                    shortest_distance = combined.get("shortest_length_m")
                    combined["shortest_baseline_feasible"] &= (
                        isinstance(shortest_distance, (int, float))
                        and shortest_distance <= max_distance + 0.15
                    )
                if max_duration is not None:
                    shortest_duration = combined.get("shortest_duration_min")
                    combined["shortest_baseline_feasible"] &= (
                        isinstance(shortest_duration, (int, float))
                        and shortest_duration * 60 <= max_duration + 3
                    )
            except ValueError:
                combined["shortest_baseline_feasible"] = False
            via_points = []
            for index, state in enumerate(states):
                if state.get("route_kind") == "via":
                    via = state.get("via") or {}
                    via_points.extend(
                        via.get("points", []) if via.get("type") == "multi" else [via]
                    )
                if index < len(states) - 1:
                    via_points.append(state["end"])
            if not via_points or len(via_points) > agent_tools._MAX_VIA_POINTS:
                combined.pop("route_state", None)
                combined["route_state_unavailable"] = "完整途经点超过可重算范围"
                return
            first, last = states[0], states[-1]
            combined["route_state"] = build_route_state(
                route_kind="via",
                original_query=" → ".join(
                    [combined["start_name"]] + [leg.get("end_name", "") for leg in legs]
                ),
                start=first["start"],
                end=last["end"],
                via=(
                    via_points[0]
                    if len(via_points) == 1
                    else {"type": "multi", "points": via_points}
                ),
                legs=[],
                travel_mode=last["travel_mode"],
                hard_constraints=last["hard_constraints"],
                strategy=last["strategy"],
                data_version=last["data_version"],
                road_condition_version=last["road_condition_version"],
            )
        else:
            combined.pop("route_state", None)
            combined["route_state_unavailable"] = "各段方式或约束不同，不能统一重算"
    else:
        combined.pop("route_state", None)


def _combined_place_route(legs: list[dict]) -> dict:
    """Assemble a multi-stage route by responsibility-specific field groups."""
    combined = deepcopy(legs[-1])
    _combine_route_paths_and_metrics(legs, combined)
    _combine_route_verification(legs, combined)
    _combine_route_event_summaries(legs, combined)
    _combine_route_state(legs, combined)
    return combined
