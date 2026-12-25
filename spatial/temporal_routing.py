"""Conservative route planning against scheduled, edge-bound road events."""
from __future__ import annotations

from copy import deepcopy
from datetime import datetime
import math
import time

from spatial import road_conditions, routing


_MAX_TEMPORAL_ITERATIONS = 12


class TemporalRouteError(ValueError):
    """Raised when a time-dependent route cannot be evaluated safely."""


def parse_departure_time(value: str | None, *, now: float | None = None) -> float:
    """Parse an RFC 3339 departure time; naive local times are rejected."""
    if value is None or value == "":
        return float(time.time() if now is None else now)
    if not isinstance(value, str):
        raise ValueError("出发时间必须是带时区的 ISO 8601 时间")
    raw = value.strip()
    if raw.endswith(("Z", "z")):
        raw = raw[:-1] + "+00:00"
    try:
        parsed = datetime.fromisoformat(raw)
    except ValueError:
        raise ValueError("出发时间格式无效，请使用带时区的 ISO 8601 时间") from None
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        raise ValueError("出发时间必须包含时区，例如 +08:00")
    epoch = parsed.timestamp()
    if not math.isfinite(epoch):
        raise ValueError("出发时间无效")
    return epoch


def is_time_window_event(condition: dict) -> bool:
    """Whether a non-provider event has a finite temporal boundary."""
    if not isinstance(condition, dict):
        return False
    source = condition.get("source") if isinstance(condition.get("source"), dict) else {}
    if source.get("kind") == "amap_live_traffic":
        # A live traffic query is a current observation, not a forecast.
        return False
    start = condition.get("start_time", 0) or 0
    end = condition.get("end_time", 0) or 0
    try:
        return float(start) != 0 or float(end) != 0
    except (TypeError, ValueError):
        return True


def _event_window(condition: dict) -> tuple[float, float]:
    """Return a validated half-open event window; zero end means unbounded."""
    try:
        start = float(condition.get("start_time", 0) or 0)
        end = float(condition.get("end_time", 0) or 0)
    except (TypeError, ValueError):
        raise TemporalRouteError("时间窗路况事件包含无效时间") from None
    if (not math.isfinite(start) or not math.isfinite(end)
            or start < 0 or end < 0 or (start and end and end <= start)):
        raise TemporalRouteError("时间窗路况事件包含无效时间范围")
    return start, end


def _event_overlaps(condition: dict, entry: float, exit: float) -> bool:
    start, end = _event_window(condition)
    return (exit > start) and (end == 0 or entry < end)


def event_active_at(condition: dict, epoch: float) -> bool:
    if not isinstance(condition, dict) or condition.get("revoked_at"):
        return False
    start, end = _event_window(condition)
    return epoch >= start and (end == 0 or epoch < end)


def conditions_active_at(conditions: list[dict], epoch: float) -> list[dict]:
    return [condition for condition in conditions or [] if event_active_at(condition, epoch)]


def _event_bindings(graph, conditions, mode):
    bindings = []
    for condition in conditions:
        if not is_time_window_event(condition) or condition.get("revoked_at"):
            continue
        try:
            _, _, _, details = road_conditions.resolve_condition_effects(
                graph, [condition], mode, strict=True, include_event_details=True,
            )
        except Exception as exc:
            raise TemporalRouteError("时间窗路况事件无法绑定到当前路网") from exc
        if details:
            bound_condition, edges = details[0]
            for edge in edges:
                bindings.append((bound_condition, tuple(edge)))
    return bindings


def _duration_penalties(graph, conditions, mode, weather_info):
    penalties, _, _ = road_conditions.resolve_condition_effects(
        graph, conditions, mode, strict=True,
    ) if conditions else ({}, set(), 0)
    if weather_info:
        try:
            from spatial.weather import weather_slope_penalty

            by_slope = weather_slope_penalty(weather_info)
            if by_slope:
                for u, v, key, attrs in graph.edges(keys=True, data=True):
                    factor = by_slope.get(attrs.get("slope_level", 3))
                    edge = (u, v, key)
                    if factor and factor > 1:
                        penalties[edge] = penalties.get(edge, 1.0) * factor
        except Exception as exc:
            raise TemporalRouteError("无法计算天气对分段估时的影响") from exc
    return penalties


def _edge_duration_seconds(graph, edge, mode, penalty_map):
    u, v, key = edge
    if not graph.has_edge(u, v, key):
        raise TemporalRouteError("路线中的道路边已不在冻结路网中")
    duration_min = routing._edge_duration_min(
        graph[u][v][key], mode, penalty_map.get(edge),
    )
    return max(0.0, float(duration_min) * 60.0)


def route_edge_traversal_windows(
    graph,
    edge_path: list,
    *,
    mode: str,
    departure_epoch: float,
    road_conditions: list[dict] | None = None,
    weather_info: dict | None = None,
) -> list[dict]:
    """Estimate entry and exit epochs for each directed edge in one route.

    This uses the same mode, weather and soft road-condition duration model as
    the scheduled-event route solver. The returned times are model estimates;
    they do not include a calibrated uncertainty interval.
    """
    try:
        departure = float(departure_epoch)
    except (TypeError, ValueError):
        raise TemporalRouteError("路线出发时间无效") from None
    if not math.isfinite(departure):
        raise TemporalRouteError("路线出发时间无效")
    if not isinstance(edge_path, list) or not edge_path:
        raise TemporalRouteError("路线缺少可用于时序核对的有向道路边")

    penalties = _duration_penalties(graph, road_conditions or [], mode, weather_info)
    windows = []
    current = departure
    distance_from_start = 0.0
    for raw_edge in edge_path:
        try:
            edge = tuple(int(value) for value in raw_edge)
        except (TypeError, ValueError):
            raise TemporalRouteError("路线包含无效的有向道路边") from None
        if len(edge) != 3:
            raise TemporalRouteError("路线包含无效的有向道路边")
        edge_length = graph[edge[0]][edge[1]][edge[2]].get("length")
        try:
            edge_length = float(edge_length)
        except (TypeError, ValueError):
            raise TemporalRouteError("路线中的道路边缺少有效长度") from None
        if not math.isfinite(edge_length) or edge_length < 0:
            raise TemporalRouteError("路线中的道路边长度无效")
        exit_time = current + _edge_duration_seconds(graph, edge, mode, penalties)
        windows.append({
            "edge": list(edge),
            "entry_epoch": current,
            "exit_epoch": exit_time,
            "distance_m": edge_length,
            "distance_from_route_start_m": distance_from_start,
        })
        current = exit_time
        distance_from_start += edge_length
    return windows


def _exact_edge_condition(condition: dict, edge: tuple[int, int, int]) -> dict:
    u, v, key = edge
    clone = deepcopy(condition)
    original_source = clone.get("source") if isinstance(clone.get("source"), dict) else {}
    clone["source"] = {
        "kind": "route_temporal_solver",
        "evidence_source": deepcopy(original_source),
    }
    clone["direction"] = "route_exact"
    clone["original_direction"] = condition.get("direction", "both")
    clone["_temporal_solver"] = True
    clone["edge"] = {
        "u": u, "v": v, "key": key,
        "edges": [[u, v, key]],
        "exact_edges": [[u, v, key]],
        "road_name": ((condition.get("edge") or {}).get("road_name") or ""),
    }
    return clone


def conditions_for_route_paths(
    graph,
    scheduled_conditions: list[dict],
    *,
    mode: str,
    departure_epoch: float,
    edge_paths: list[list[tuple[int, int, int]]],
    road_conditions: list[dict] | None = None,
    weather_info: dict | None = None,
) -> list[dict]:
    """Bind only events whose windows overlap an estimated edge traversal."""
    if not math.isfinite(float(departure_epoch)):
        raise ValueError("出发时间无效")
    penalties = _duration_penalties(graph, road_conditions or [], mode, weather_info)
    timed_paths = []
    latest_arrival = float(departure_epoch)
    for path in edge_paths or []:
        now = float(departure_epoch)
        timed_path = []
        for raw_edge in path:
            try:
                edge = tuple(int(value) for value in raw_edge)
            except (TypeError, ValueError):
                raise TemporalRouteError("路线包含无效的有向道路边") from None
            if len(edge) != 3:
                raise TemporalRouteError("路线包含无效的有向道路边")
            exit_time = now + _edge_duration_seconds(graph, edge, mode, penalties)
            timed_path.append((edge, now, exit_time))
            now = exit_time
        timed_paths.append(timed_path)
        latest_arrival = max(latest_arrival, now)

    potentially_relevant = []
    for condition in scheduled_conditions or []:
        if not is_time_window_event(condition) or condition.get("revoked_at"):
            continue
        start, end = _event_window(condition)
        if (end == 0 or end > departure_epoch) and start < latest_arrival:
            potentially_relevant.append(condition)
    bindings = _event_bindings(graph, potentially_relevant, mode)
    by_edge: dict[tuple[int, int, int], list[dict]] = {}
    for condition, edge in bindings:
        by_edge.setdefault(edge, []).append(condition)

    selected: dict[tuple[str, tuple[int, int, int]], dict] = {}
    for timed_path in timed_paths:
        for edge, entry_time, exit_time in timed_path:
            for condition in by_edge.get(edge, []):
                if _event_overlaps(condition, entry_time, exit_time):
                    key = (str(condition.get("id") or ""), edge)
                    selected[key] = _exact_edge_condition(condition, edge)
    return [selected[key] for key in sorted(selected)]


def _route_edge_paths(result: dict) -> list[list[tuple[int, int, int]]]:
    paths = []
    for field in ("recommended_edges", "shortest_edges"):
        edges = result.get(field)
        if isinstance(edges, list):
            paths.append(edges)
    frontier = result.get("pareto_frontier")
    alternatives = frontier.get("alternatives") if isinstance(frontier, dict) else None
    for item in alternatives or []:
        if isinstance(item, dict) and isinstance(item.get("edges"), list):
            paths.append(item["edges"])
    return paths


def _condition_key(condition: dict) -> tuple:
    edge = condition.get("edge") if isinstance(condition.get("edge"), dict) else {}
    exact = edge.get("exact_edges") or []
    return str(condition.get("id") or ""), tuple(tuple(int(v) for v in e) for e in exact)


def compute_route_with_temporal_conditions(
    compute_fn,
    *,
    graph,
    mode: str,
    departure_epoch: float,
    base_conditions: list[dict],
    scheduled_conditions: list[dict],
    route_kwargs: dict,
    weather_info: dict | None = None,
):
    """Iteratively add exact-edge constraints until route timing is consistent.

    Conditions are accumulated during this request. This is deliberately
    conservative: an edge found to conflict on an intermediate candidate
    remains constrained for later candidates, which can reject a route that
    would become safe only after a later ETA shift.
    """
    scheduled = [event for event in scheduled_conditions or []
                 if is_time_window_event(event) and not event.get("revoked_at")]
    effective = list(base_conditions or [])
    seen = set()
    for iteration in range(1, _MAX_TEMPORAL_ITERATIONS + 1):
        result = compute_fn(**route_kwargs, road_conditions=effective)
        if not isinstance(result, dict):
            raise TemporalRouteError("路线计算没有返回可核验结果")
        found = (conditions_for_route_paths(
            graph, scheduled, mode=mode, departure_epoch=departure_epoch,
            edge_paths=_route_edge_paths(result), road_conditions=effective,
            weather_info=weather_info,
        ) if scheduled else [])
        existing_keys = {_condition_key(condition) for condition in effective
                         if condition.get("direction") == "route_exact"}
        additions = [condition for condition in found
                     if _condition_key(condition) not in existing_keys]
        if not additions:
            departure_active = conditions_active_at(scheduled, departure_epoch)
            count_snapshot = [*effective, *departure_active]
            _, _, _, details = road_conditions.resolve_condition_effects(
                graph, count_snapshot, mode, strict=True, include_event_details=True,
            ) if count_snapshot else ({}, set(), 0, [])
            relevant_event_ids = {
                str(condition.get("id")) if condition.get("id") is not None
                else f"anonymous:{index}"
                for index, (condition, _edges) in enumerate(details)
            }
            result["road_conditions_applied"] = len(relevant_event_ids)
            policy = {
                "method": "edge_arrival_time_fixed_point",
                "departure_time_epoch": float(departure_epoch),
                "iterations": iteration,
                "time_window_event_count": len(scheduled),
                "applied_edge_event_count": len(existing_keys),
                "events_active_at_departure": len(departure_active),
                "converged": True,
                "conservative_eta_note": (
                    "按路段估算进入/离开时刻匹配事件；本版本将迭代中冲突的有向边保守约束到本次规划结束。"
                ),
            }
            return result, effective, policy
        state = tuple(sorted(_condition_key(condition) for condition in additions))
        if state in seen:
            raise TemporalRouteError("时间窗路线约束出现循环变化，未提交路线")
        seen.add(state)
        effective.extend(additions)
    raise TemporalRouteError("时间窗路线求解未在安全迭代上限内收敛，未提交路线")
