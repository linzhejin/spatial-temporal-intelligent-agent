"""多段行程的约束、衔接和数据快照校验。"""

import math
import re
from copy import deepcopy

from agents import tools as agent_tools
from spatial.route_constraints import positive_budget

def _place_route_join_issue(legs: list[dict]) -> str | None:
    states = [leg.get("route_state") for leg in legs]
    if not all(isinstance(state, dict)
               and all(isinstance(state.get(key), str) and state.get(key)
                       for key in ("data_version", "road_condition_version")) for state in states):
        return "各段缺少可核实的路网或路况版本"
    if len({state["data_version"] for state in states}) > 1 or len({
        state["road_condition_version"] for state in states
    }) > 1:
        return "两段路线使用的路网或路况版本不同"
    for first, second in zip(legs, legs[1:]):
        if not all(isinstance(leg.get("recommended_edge_ids"), list)
                   and leg["recommended_edge_ids"] for leg in (first, second)):
            return "路段缺少可核对的实际边序列"
        last_edge = first["recommended_edge_ids"][-1]
        first_edge = second["recommended_edge_ids"][0]
        if (not isinstance(last_edge, (list, tuple)) or len(last_edge) != 3
                or not isinstance(first_edge, (list, tuple)) or len(first_edge) != 3):
            return "路段缺少可核对的实际边序列"
        try:
            if any(not (type(value) is int or (isinstance(value, str) and re.fullmatch(r"-?\d+", value)))
                   for value in (*last_edge, *first_edge)):
                raise ValueError("invalid edge component")
            last_end, next_start = int(last_edge[1]), int(first_edge[0])
        except (TypeError, ValueError, OverflowError):
            return "路段缺少可核对的实际边序列"
        if last_end != next_start:
            return "相邻路段的路网节点没有接通"
        first_path, second_path = first.get("recommended"), second.get("recommended")
        if not first_path or not second_path:
            return "路段缺少可核对的路线几何"
        try:
            def lon_lat(point):
                if isinstance(point, dict):
                    return float(point.get("lng", point.get("lon"))), float(point["lat"])
                return float(point[0]), float(point[1])

            lon1, lat1 = lon_lat(first_path[-1])
            lon2, lat2 = lon_lat(second_path[0])
            if not all(math.isfinite(value) for value in (lon1, lat1, lon2, lat2)):
                return "路段衔接坐标无效"
            gap_m = math.hypot((lon2 - lon1) * 96000, (lat2 - lat1) * 111000)
        except (IndexError, KeyError, TypeError, ValueError):
            return "路段衔接坐标无效"
        if gap_m > 3:
            return "相邻路段尚未在同一位置接通"
    return None


def _place_tool_constraints(requested: dict) -> dict:
    if not isinstance(requested, dict):
        raise ValueError("任务约束无法确认")
    allowed = {"avoid_slope", "avoid_steps", "require_verified_accessibility", "max_distance_m",
               "max_duration_s", "excluded_edge_ids"}
    if any(key not in allowed and value for key, value in requested.items()):
        raise ValueError("存在无法表达的任务约束")
    result = {key: deepcopy(value) for key, value in requested.items()
              if key in allowed and key != "avoid_slope" and value}
    if requested.get("avoid_slope"):
        result["slope"] = "avoid"
    return result


def _place_strategy_signature(strategy: dict):
    if not isinstance(strategy, dict) or not strategy.get("name"):
        raise ValueError("路线策略无法确认")
    name = strategy["name"]
    weights, cap = strategy.get("weights"), strategy.get("detour_cap")
    if name == "shortest":
        weights = weights if weights is not None else {"distance": 1.0, "slope": 0.0, "scenery": 0.0}
        cap = cap if cap is not None else 1.0
    return name, deepcopy(weights), cap


def _place_route_constraint_issue(legs: list[dict], requested: dict) -> str | None:
    try:
        expected = _place_tool_constraints(requested)
        states = [leg["route_state"] for leg in legs]
        if any({key: value for key, value in state["hard_constraints"].items() if value} != expected
               for state in states):
            return "各段没有保留全部任务约束"
        signature = _place_strategy_signature(states[0].get("strategy"))
        if any(_place_strategy_signature(state.get("strategy")) != signature for state in states[1:]):
            return "各段路线策略不同，无法确认全程策略"
        distance_limit = positive_budget(expected, "max_distance_m")
        time_limit = positive_budget(expected, "max_duration_s")
        for limit, field, factor in ((distance_limit, "recommended_length_m", 1),
                                     (time_limit, "duration_min", 60)):
            if limit is not None:
                values = [leg.get(field) for leg in legs]
                if any(isinstance(value, bool) or not isinstance(value, (int, float))
                       or not math.isfinite(value) or value < 0 for value in values):
                    return "整程距离或时间约束无法核验"
                if sum(values) * factor > limit + (0.15 if factor == 1 else 3):
                    return "整程超过你设定的距离或时间上限"
        return None
    except (KeyError, TypeError, ValueError, IndexError):
        return "整程约束或策略无法核验"


def _place_route_snapshot_issue(legs: list[dict]) -> str | None:
    from agents.route_state import current_data_version, current_road_condition_version

    try:
        version = current_road_condition_version(agent_tools.list_conditions(strict=True))
        data_version = current_data_version()
    except Exception:
        return "当前路网或路况暂时无法确认"
    if not isinstance(data_version, str) or not data_version or data_version == "unavailable":
        return "当前路网或路况暂时无法确认"
    if any(leg["route_state"].get("data_version") != data_version for leg in legs):
        return "当前路网或地点数据已更新"
    if any(leg["route_state"].get("road_condition_version") != version for leg in legs):
        return "当前路况已更新"
    return None


def _place_candidate_constraints(requested: dict, legs: list[dict], *, dependencies=None,
                                 search_anchor=None, start=None, tool_constraints=None,
                                 snapshot_issue=None, route_constraint_issue=None) -> dict:
    """Use the remaining whole-trip budget for a candidate's next leg."""
    constraints = (tool_constraints or _place_tool_constraints)(requested)
    try:
        limits = {key: positive_budget(requested, key) for key in ("max_distance_m", "max_duration_s")}
    except ValueError as exc:
        raise ValueError("路线距离或时间上限无效，请重新说明。") from exc
    if any(value is not None for value in limits.values()) and isinstance(search_anchor, dict):
        same_place = False
        if isinstance(start, dict):
            anchor_id, start_id = search_anchor.get("poi_id"), start.get("poi_id")
            if anchor_id and start_id:
                same_place = anchor_id == start_id
            elif search_anchor.get("type") == start.get("type") == "poi":
                same_place = bool(search_anchor.get("name")) and search_anchor.get("name") == start.get("name")
        if not same_place:
            raise ValueError("附近参照点与实际起点不同，暂不能可靠核验整程距离或时间上限。请调整约束后重试。")
    if not any(value is not None for value in limits.values()):
        return constraints
    if not isinstance(legs, list):
        raise ValueError("前序行程格式无法核验")
    if not legs:
        return constraints
    if any(not isinstance(leg, dict)
            or not isinstance(leg.get("route_state"), dict)
            or not isinstance(leg.get("route_verification"), dict)
            or leg["route_verification"].get("status") != "pass" for leg in legs):
        raise ValueError("前序行程缺少可核验的路线结果")
    from agents.result_maintenance import capture_dependencies

    current = (capture_dependencies(legs, task_revision=dependencies.get("task_revision"))
               if isinstance(dependencies, dict) else None)
    keys = ("schema_version", "prefix_sha256", "data_version", "road_condition_version",
            "travel_mode", "weather_input_sha256", "task_revision", "depends_on")
    if current is None or any(dependencies.get(key) != current[key] for key in keys):
        raise ValueError("前序行程的依赖记录不足或已变化，请先重新规划")
    snapshot_check = snapshot_issue or _place_route_snapshot_issue
    constraint_check = route_constraint_issue or _place_route_constraint_issue
    issue = snapshot_check(legs) or constraint_check(legs, requested)
    if issue:
        raise ValueError("前序行程无法按当前路况核验：" + issue)
    for key, field, factor in (("max_distance_m", "recommended_length_m", 1),
                               ("max_duration_s", "duration_min", 60)):
        limit = limits[key]
        if limit is None:
            continue
        values = [leg.get(field) for leg in legs]
        if any(isinstance(value, bool) or not isinstance(value, (int, float))
               or not math.isfinite(value) or value < 0 for value in values):
            raise ValueError("前序行程的距离或时间无法核验")
        remaining = limit - sum(values) * factor
        if remaining <= 0:
            raise ValueError("前序行程的剩余距离或时间不足，暂无法可靠筛选下一站")
        constraints[key] = remaining
    return constraints
