"""Freeze graph, road-event, provider-traffic and weather inputs for route runs."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any, Callable


@dataclass(frozen=True)
class RouteSnapshotDependencies:
    ensure_graph: Callable[[], Any]
    list_conditions: Callable[..., list]
    current_road_condition_version: Callable[[list], Any]
    get_routing_index: Callable[..., Any]
    fetch_live_traffic: Callable[[], dict]
    match_traffic_roads: Callable[..., dict]
    live_traffic_source_label: str
    live_traffic_condition_version: Callable[[list], Any]
    weather_snapshot: Callable[[], dict | None]
    traffic_cache_ttl_seconds: Callable[[], Any]
    logger: Any
    now: Callable[[], float] = time.time


def prepare_route_context(
    ctx: dict | None,
    *,
    route_modes=None,
    include_event_history: bool = False,
    load_current_weather: bool = True,
    dependencies: RouteSnapshotDependencies,
):
    """Freeze all route inputs once and preserve the caller's mutable context."""
    context = dict(ctx) if isinstance(ctx, dict) else {}
    graph = context.get("_route_graph_snapshot")
    if graph is None:
        graph = dependencies.ensure_graph()
    if graph is None:
        return None, {"error": "network_unavailable", "message": "校园路网暂时不可用。"}
    context["_route_graph_snapshot"] = graph
    context.setdefault("_route_plan_now_epoch", dependencies.now())

    if "_route_conditions_snapshot" not in context:
        try:
            context["_route_conditions_snapshot"] = list(
                dependencies.list_conditions(strict=True),
            )
        except Exception:
            dependencies.logger.exception("读取路况快照失败，拒绝使用可能过期或漏封路的路线数据")
            return None, {
                "error": "road_conditions_unavailable",
                "message": "当前路况暂时无法确认，无法可靠规划路线。",
            }

    context.setdefault(
        "_route_registry_version",
        dependencies.current_road_condition_version([
            condition for condition in context["_route_conditions_snapshot"]
            if not (
                isinstance(condition, dict)
                and isinstance(condition.get("source"), dict)
                and condition["source"].get("kind") == "amap_live_traffic"
            )
        ]),
    )

    if include_event_history and "_route_event_history_snapshot" not in context:
        try:
            history = list(dependencies.list_conditions(include_inactive=True, strict=True))
            history = [
                condition for condition in history
                if not (isinstance(condition, dict) and condition.get("revoked_at"))
            ]
            by_id = {
                condition.get("id"): condition
                for condition in history
                if isinstance(condition, dict) and condition.get("id") is not None
            }
            anonymous = [
                condition for condition in history
                if not isinstance(condition, dict) or condition.get("id") is None
            ]
            for condition in context.get("_route_conditions_snapshot") or []:
                if not isinstance(condition, dict) or condition.get("revoked_at"):
                    continue
                source = condition.get("source") if isinstance(condition.get("source"), dict) else {}
                if source.get("kind") == "amap_live_traffic":
                    continue
                identifier = condition.get("id")
                if identifier is None:
                    anonymous.append(condition)
                else:
                    by_id[identifier] = condition
            context["_route_event_history_snapshot"] = [*by_id.values(), *anonymous]
        except Exception:
            dependencies.logger.exception(
                "读取定时路况事件快照失败，拒绝忽略可能影响出发时刻的管制",
            )
            return None, {
                "error": "road_conditions_unavailable",
                "message": "定时路况事件暂时无法确认，本次不能安全核对计划出发时刻。",
            }

    modes = set()
    if isinstance(route_modes, str):
        modes.add(route_modes)
    elif isinstance(route_modes, (list, tuple, set)):
        modes.update(mode for mode in route_modes if isinstance(mode, str))

    if "drive" in modes:
        checked_at = context.get("_route_live_traffic_checked_at", 0)
        try:
            cache_ttl = max(15, int(dependencies.traffic_cache_ttl_seconds()))
        except (AttributeError, TypeError, ValueError):
            cache_ttl = 60
        if (
            context.get("_route_live_traffic_loaded")
            and dependencies.now() - float(checked_at or 0) < cache_ttl
        ):
            pass
        else:
            base_conditions = [
                condition for condition in context["_route_conditions_snapshot"]
                if not (
                    isinstance(condition, dict)
                    and isinstance(condition.get("source"), dict)
                    and condition["source"].get("kind") == "amap_live_traffic"
                )
            ]
            snapshot = dependencies.fetch_live_traffic()
            matched = {}
            if snapshot.get("status") == "ok" and snapshot.get("freshness") == "fresh":
                try:
                    drive_graph = dependencies.get_routing_index(graph).for_mode("drive").graph
                    matched = dependencies.match_traffic_roads(
                        drive_graph,
                        snapshot.get("roads") or [],
                        fetched_at_epoch=snapshot.get("fetched_at_epoch"),
                        freshness=snapshot.get("freshness"),
                    )
                    context["_route_conditions_snapshot"] = base_conditions + matched["conditions"]
                    status = "ok"
                except Exception as error:
                    dependencies.logger.warning(
                        "实时交通道路匹配失败 (%s)", type(error).__name__,
                    )
                    context["_route_conditions_snapshot"] = base_conditions
                    status = "mapping_unavailable"
            else:
                context["_route_conditions_snapshot"] = base_conditions
                status = snapshot.get("status", "unavailable")
            context["_route_live_traffic_summary"] = {
                "status": status,
                "source_label": dependencies.live_traffic_source_label,
                "fetched_at": snapshot.get("fetched_at"),
                "freshness": snapshot.get("freshness"),
                "age_seconds": snapshot.get("age_seconds"),
                "roads_count": int(snapshot.get("roads_count", 0) or 0),
                "matched_road_count": int(matched.get("matched_road_count", 0) or 0),
                "matched_edge_count": int(matched.get("matched_edge_count", 0) or 0),
                "unmatched_road_count": int(matched.get("unmatched_road_count", 0) or 0),
                "slowdown_segments_available": int(matched.get("conditions_count", 0) or 0),
                **({"condition_version": dependencies.live_traffic_condition_version(
                    matched.get("conditions") or [],
                )} if status == "ok" else {}),
                "coverage_note": snapshot.get("coverage_note") or (
                    "实时交通暂不可用，本次路线仅使用已核实道路事件。"
                ),
                **({"error_code": snapshot.get("error_code")} if snapshot.get("error_code") else {}),
            }
            context["_route_live_traffic_loaded"] = True
            context["_route_live_traffic_checked_at"] = dependencies.now()
            if isinstance(ctx, dict):
                ctx["_route_conditions_snapshot"] = context["_route_conditions_snapshot"]
                ctx["_route_live_traffic_summary"] = context["_route_live_traffic_summary"]
                ctx["_route_live_traffic_loaded"] = True
                ctx["_route_live_traffic_checked_at"] = context["_route_live_traffic_checked_at"]

    if not load_current_weather:
        context["_route_weather_snapshot"] = {"live": None}
        if isinstance(ctx, dict):
            ctx["_route_weather_snapshot"] = context["_route_weather_snapshot"]
    elif "_route_weather_snapshot" not in context:
        try:
            context["_route_weather_snapshot"] = dependencies.weather_snapshot()
        except Exception:
            dependencies.logger.exception("读取天气快照失败；本次路线不应用天气成本")
            context["_route_weather_snapshot"] = None
        if isinstance(ctx, dict):
            ctx["_route_weather_snapshot"] = context["_route_weather_snapshot"]

    if include_event_history:
        historical = context.get("_route_event_history_snapshot") or []
        provider_snapshot = [
            condition for condition in context.get("_route_conditions_snapshot") or []
            if isinstance(condition, dict)
            and isinstance(condition.get("source"), dict)
            and condition["source"].get("kind") == "amap_live_traffic"
        ]
        context["_route_condition_version_snapshot"] = [*historical, *provider_snapshot]
        if isinstance(ctx, dict):
            ctx["_route_event_history_snapshot"] = context["_route_event_history_snapshot"]
            ctx["_route_condition_version_snapshot"] = context["_route_condition_version_snapshot"]
            ctx["_route_plan_now_epoch"] = context["_route_plan_now_epoch"]
    return context, None
