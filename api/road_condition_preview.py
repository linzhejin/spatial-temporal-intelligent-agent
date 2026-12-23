"""Road-event impact preview calculations, separated from HTTP handling."""

import logging
from collections.abc import Callable

import networkx as nx

from spatial.road_conditions import (
    CONDITION_ACTIONS,
    CONDITION_EFFECTS,
    TRAVEL_MODE_KEYS,
    TRAVEL_MODES,
    RoadConditionsUnavailableError,
)

logger = logging.getLogger(__name__)


def build_preview(
    G,
    snap: dict,
    cond_type: str,
    *,
    action=None,
    affected_modes=None,
    cost_multiplier=1.5,
    blocked_modes=None,
    direction="both",
    list_conditions: Callable,
    directional_corridor_edges: Callable,
    compute_route: Callable,
    road_condition_version: Callable,
) -> dict:
    """Preview effects and a local before/after route sample; never publishes an event."""
    active_conditions = list_conditions(strict=True)
    effects = {}
    if action:
        if action not in CONDITION_ACTIONS:
            raise ValueError("路况影响动作无效")
        selected_modes = set(affected_modes or TRAVEL_MODES)
        if not selected_modes or selected_modes - set(TRAVEL_MODES):
            raise ValueError("受影响的出行方式无效")
        if action == "slowdown" and not 1 <= float(cost_multiplier) <= 5:
            raise ValueError("缓行成本倍数必须在 1 到 5 之间")
    else:
        blocked_modes = list(TRAVEL_MODE_KEYS) if blocked_modes is None else blocked_modes
        if (not isinstance(blocked_modes, list) or not blocked_modes
                or len(blocked_modes) != len(set(blocked_modes))
                or any(mode not in TRAVEL_MODE_KEYS for mode in blocked_modes)):
            raise ValueError("至少选择一种禁行方式")
        selected_modes = set(blocked_modes)
    for mode in CONDITION_EFFECTS[cond_type]:
        if action:
            if mode not in selected_modes:
                effects[mode] = {"status": "unaffected", "label": "不受该事件影响"}
                continue
            effect = "block" if action == "closure" else float(cost_multiplier) if action == "slowdown" else None
        else:
            effect = "block" if mode in selected_modes else None
        if effect == "block":
            effects[mode] = {"status": "blocked", "label": "该方式在所选路段禁行"}
        elif effect is not None:
            effects[mode] = {
                "status": "cost_increased",
                "cost_multiplier": float(effect),
                "label": f"该路段规划成本 ×{float(effect):g}",
            }
        else:
            effects[mode] = {"status": "notice_only", "label": "提示信息，不改变路线成本"}

    edge_record = {
        "u": int(snap["u"]),
        "v": int(snap["v"]),
        "key": int(snap.get("key", 0)),
        "edges": snap.get("edges") or [[int(snap["u"]), int(snap["v"]), int(snap.get("key", 0))]],
        "chain_length_m": snap.get("chain_length_m", 0),
        "road_name": snap.get("road_name") or "",
        "snap": {"lng": float(snap["snap_lng_gcj"]), "lat": float(snap["snap_lat_gcj"])},
        "geometry_gcj": snap.get("geometry_gcj") or [],
    }
    condition = {"id": "preview-only", "type": cond_type, "edge": edge_record}
    if direction != "both":
        condition["direction"] = direction
    if action:
        condition.update({
            "action": action,
            "affected_modes": list(selected_modes),
            "cost_multiplier": float(cost_multiplier),
        })
    else:
        condition["blocked_modes"] = list(selected_modes)
    sample_start, sample_end = edge_record["u"], edge_record["v"]
    if direction != "both":
        main_edge = (edge_record["u"], edge_record["v"], edge_record["key"])
        if main_edge not in directional_corridor_edges(G, edge_record, "forward"):
            if main_edge not in directional_corridor_edges(G, edge_record, "reverse"):
                raise ValueError("无法确认预览路段与 A、B 方向的对应关系")
            sample_start, sample_end = sample_end, sample_start
        if direction == "reverse":
            sample_start, sample_end = sample_end, sample_start
    sample_routes = {}
    for mode in TRAVEL_MODES:
        common = {
            "mode": mode,
            "weights": {"distance": 0.90, "slope": 0.05, "scenery": 0.05},
            "strategy_name": "recommended",
            "road_conditions": active_conditions,
        }
        try:
            before = compute_route(G, sample_start, sample_end, **common)
            after = compute_route(
                G, sample_start, sample_end,
                **{**common, "road_conditions": [*active_conditions, condition]},
            )
            before_m = float(before["recommended_length_m"])
            after_m = float(after["recommended_length_m"])
            sample_routes[mode] = {
                "status": "available",
                "before_distance_m": round(before_m),
                "after_distance_m": round(after_m),
                "detour_m": round(after_m - before_m),
                "before_duration_min": round(float(before.get("duration_min", 0)), 1),
                "after_duration_min": round(float(after.get("duration_min", 0)), 1),
            }
        except RoadConditionsUnavailableError:
            raise
        except (ValueError, KeyError, TypeError, nx.NetworkXException):
            sample_routes[mode] = {"status": "unreachable", "message": "该方式下所选路段两端无可用的绕行路线"}
        except Exception:
            logger.warning("路况影响示例计算失败，mode=%s", mode, exc_info=True)
            sample_routes[mode] = {"status": "unknown", "message": "示例路线暂时无法计算"}

    return {
        "type": cond_type,
        "direction": direction,
        "road_name": edge_record["road_name"],
        "affected_road_segments": len(edge_record["edges"]),
        "affected_length_m": round(float(edge_record["chain_length_m"] or 0)),
        "effects_by_mode": effects,
        "sample_routes": sample_routes,
        "active_event_count": len(active_conditions),
        "active_event_version": road_condition_version(active_conditions),
        "route_sample_scope": "所选路段两端之间的示例路线，不代表全校总影响",
        "event_scope_note": "示例基于当前有效事件快照；发布前若路况变化需重新查看预览",
        "published": False,
    }
