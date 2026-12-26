"""Replay one public WHU road notice through the project's routing methods."""

from __future__ import annotations

import ast
from datetime import date, datetime, time, timedelta, timezone
import hashlib
import html
import json
import math
from pathlib import Path
import sys
import unicodedata

import networkx as nx

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from spatial import network, routing, temporal_routing


HERE = Path(__file__).resolve().parent
NOTICE_PATH = HERE / "notice_record.json"
GRAPH_PATH = ROOT / "data" / "whu_road_network.graphml"
POI_PATH = ROOT / "data" / "pois.json"
SHANGHAI = timezone(timedelta(hours=8))

PUBLIC_ROUTE_PAIR = ("poi_295", "area_文理学部")
SENSITIVITY_ROUTE_PAIR = ("area_文理学部", "poi_419")
ACTIVE_DEPARTURE = "2025-07-20T08:00:00+08:00"
EXPIRED_DEPARTURE = "2025-08-31T08:00:00+08:00"


def _read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _normalise_name(value: object) -> str:
    return "".join(unicodedata.normalize("NFKC", str(value or "")).split())


def _names_from_graph_value(value: object) -> list[str]:
    if isinstance(value, (list, tuple)):
        return [_normalise_name(name) for name in value]
    if isinstance(value, str) and value.startswith("["):
        try:
            parsed = ast.literal_eval(value)
        except (SyntaxError, ValueError):
            parsed = None
        if isinstance(parsed, (list, tuple)):
            return [_normalise_name(name) for name in parsed]
    return [_normalise_name(value)] if value else []


def _normalise_notice(record: dict) -> dict:
    start_date = date.fromisoformat(record["start_date"])
    end_date = date.fromisoformat(record["end_date_inclusive"])
    if end_date < start_date:
        raise ValueError("公告结束日期早于开始日期")
    end_exclusive = end_date + timedelta(days=1)
    locations = [_normalise_name(name) for name in record["location_names"]]
    if not locations or len(locations) != len(set(locations)):
        raise ValueError("公告道路名缺失或重复")
    return {
        "record_id": record["record_id"],
        "source": {
            "kind": "official_public_notice",
            "url": record["source_url"],
            "title": record["source_title"],
            "publisher": record["publisher"],
            "published_date": record["published_date"],
            "extraction_status": record["extraction_status"],
        },
        "observation_time": None,
        "event_type": record["event_type"],
        "location_names": locations,
        "validity": {
            "precision": "calendar_day",
            "start_local": datetime.combine(start_date, time.min, SHANGHAI).isoformat(),
            "end_local_exclusive": datetime.combine(
                end_exclusive, time.min, SHANGHAI,
            ).isoformat(),
            "end_date_inclusive": end_date.isoformat(),
        },
        "affected_modes": list(record["affected_modes"]),
        "direction": record["direction"],
        "source_scope": record["source_scope"],
        "road_binding_status": record["road_binding_status"],
    }


def _load_pois(path: Path) -> dict[str, dict]:
    raw = _read_json(path)
    rows = raw if isinstance(raw, list) else raw.get("pois", raw.get("data", []))
    return {str(item["id"]): item for item in rows if item.get("id")}


def _nearest_poi_node(graph: nx.MultiDiGraph, poi: dict) -> tuple[int, float]:
    coordinates = poi.get("coordinates") or {}
    lng, lat = coordinates.get("lng"), coordinates.get("lat")
    if lng is None or lat is None:
        raise ValueError(f"POI 缺少坐标: {poi.get('id')}")
    node = network.get_nearest_node(graph, float(lng), float(lat))
    node_lng, node_lat = network.get_node_coords(graph, node)
    phi = math.radians(float(lat))
    dx = (node_lng - float(lng)) * 111_320 * math.cos(phi)
    dy = (node_lat - float(lat)) * 111_320
    return node, math.hypot(dx, dy)


def _named_edges(graph: nx.MultiDiGraph, road_names: list[str]) -> dict[str, list[tuple[int, int, int]]]:
    wanted = {_normalise_name(name) for name in road_names}
    matches = {name: [] for name in sorted(wanted)}
    for u, v, key, data in graph.edges(keys=True, data=True):
        for name in _names_from_graph_value(data.get("name")):
            if name in wanted:
                matches[name].append((int(u), int(v), int(key)))
    missing = [name for name, edges in matches.items() if not edges]
    if missing:
        raise ValueError(f"当前路网未找到公告道路名: {missing}")
    return {name: sorted(edges) for name, edges in matches.items()}


def _epoch(iso_time: str) -> float:
    parsed = datetime.fromisoformat(iso_time)
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        raise ValueError("回放时间必须包含时区")
    return parsed.timestamp()


def _source_condition(notice: dict, matched_edges: list[tuple[int, int, int]]) -> dict:
    return {
        "id": notice["record_id"],
        "type": "closure",
        "name": notice["source"]["title"],
        "edge": {"edges": [list(edge) for edge in matched_edges]},
        "direction": "both",
        "blocked_modes": notice["affected_modes"],
        "start_time": _epoch(notice["validity"]["start_local"]),
        "end_time": _epoch(notice["validity"]["end_local_exclusive"]),
        "source": {
            "kind": notice["source"]["kind"],
            "url": notice["source"]["url"],
            "published_date": notice["source"]["published_date"],
        },
    }


def _route(
    graph: nx.MultiDiGraph,
    pois: dict[str, dict],
    pair: tuple[str, str],
    departure_time: str,
    scheduled_conditions: list[dict],
) -> dict:
    start_poi, end_poi = (pois[poi_id] for poi_id in pair)
    start_node, start_snap_m = _nearest_poi_node(graph, start_poi)
    end_node, end_snap_m = _nearest_poi_node(graph, end_poi)
    result, effective_conditions, policy = temporal_routing.compute_route_with_temporal_conditions(
        routing.compute_route,
        graph=graph,
        mode="walk",
        departure_epoch=_epoch(departure_time),
        base_conditions=[],
        scheduled_conditions=scheduled_conditions,
        route_kwargs={
            "G": graph,
            "start_node": start_node,
            "end_node": end_node,
            "mode": "walk",
        },
    )
    recommended_edges = [tuple(int(value) for value in edge)
                         for edge in result["recommended_edges"]]
    return {
        "start_poi": {"id": start_poi["id"], "name": start_poi["name"]},
        "end_poi": {"id": end_poi["id"], "name": end_poi["name"]},
        "start_node": int(start_node),
        "end_node": int(end_node),
        "snap_distance_m": {
            "start": round(start_snap_m, 2),
            "end": round(end_snap_m, 2),
        },
        "departure_time": departure_time,
        "recommended_length_m": round(float(result["recommended_length_m"]), 1),
        "estimated_duration_min": round(float(result["duration_min"]), 2),
        "recommended_nodes": [int(node) for node in result["recommended"]],
        "recommended_edges": [list(edge) for edge in recommended_edges],
        "route_conditions_applied": int(result.get("road_conditions_applied", 0)),
        "temporal_solver": policy,
        "effective_temporal_edge_constraints": len(effective_conditions),
    }


def _route_overlap(route: dict, closure_edges: set[tuple[int, int, int]]) -> int:
    path = {tuple(edge) for edge in route["recommended_edges"]}
    return len(path & closure_edges)


def _comparison(base: dict, active: dict, expired: dict, closure_edges: set) -> dict:
    base_len = float(base["recommended_length_m"])
    active_len = float(active["recommended_length_m"])
    delta = active_len - base_len
    return {
        "baseline_distance_m": base_len,
        "active_distance_m": active_len,
        "active_minus_baseline_m": round(delta, 1),
        "active_change_percent": round(delta / base_len * 100, 2) if base_len else None,
        "baseline_recommended_edges_on_closed_roads": _route_overlap(base, closure_edges),
        "active_recommended_edges_on_closed_roads": _route_overlap(active, closure_edges),
        "expired_distance_m": expired["recommended_length_m"],
        "expired_route_restores_baseline": (
            expired["recommended_edges"] == base["recommended_edges"]
        ),
        "expired_recommended_edges_on_closed_roads": _route_overlap(expired, closure_edges),
    }


def build_replay_result() -> dict:
    raw_notice = _read_json(NOTICE_PATH)
    notice = _normalise_notice(raw_notice)
    graph = nx.read_graphml(GRAPH_PATH, node_type=int)
    pois = _load_pois(POI_PATH)
    edge_matches = _named_edges(graph, notice["location_names"])
    closure_edges = {edge for edges in edge_matches.values() for edge in edges}
    event = _source_condition(notice, sorted(closure_edges))

    public_baseline = _route(graph, pois, PUBLIC_ROUTE_PAIR, ACTIVE_DEPARTURE, [])
    public_active = _route(
        graph, pois, PUBLIC_ROUTE_PAIR, ACTIVE_DEPARTURE, [event],
    )
    public_expired = _route(
        graph, pois, PUBLIC_ROUTE_PAIR, EXPIRED_DEPARTURE, [event],
    )

    sensitivity_baseline = _route(
        graph, pois, SENSITIVITY_ROUTE_PAIR, ACTIVE_DEPARTURE, [],
    )
    sensitivity_active = _route(
        graph, pois, SENSITIVITY_ROUTE_PAIR, ACTIVE_DEPARTURE, [event],
    )
    sensitivity_expired = _route(
        graph, pois, SENSITIVITY_ROUTE_PAIR, EXPIRED_DEPARTURE, [event],
    )

    public_comparison = _comparison(
        public_baseline, public_active, public_expired, closure_edges,
    )
    sensitivity_comparison = _comparison(
        sensitivity_baseline, sensitivity_active, sensitivity_expired, closure_edges,
    )
    if public_comparison["baseline_recommended_edges_on_closed_roads"] != 0:
        raise AssertionError("公告列出的文澜门到文理学部任务基线已经过同名封闭路段")
    if public_active["recommended_edges"] != public_baseline["recommended_edges"]:
        raise AssertionError("官方路线样例的基线已避开事件边，受限路线应保持一致")
    if sensitivity_comparison["baseline_recommended_edges_on_closed_roads"] == 0:
        raise AssertionError("路线敏感性样例基线未经过公告同名路段")
    if sensitivity_comparison["active_recommended_edges_on_closed_roads"] != 0:
        raise AssertionError("封闭事件生效后推荐路线仍穿过封闭边")
    if not sensitivity_comparison["expired_route_restores_baseline"]:
        raise AssertionError("事件过期后路线没有恢复到基线")

    return {
        "experiment_id": "official_notice_route_replay_v1",
        "evidence_level": "historical_offline_replay",
        "source_record": notice,
        "source_to_route_mapping": {
            "method": "Unicode-normalised exact graph road-name match",
            "graph_edges_by_road": {
                name: [list(edge) for edge in edges]
                for name, edges in edge_matches.items()
            },
            "candidate_directed_edge_count": len(closure_edges),
            "binding_status": "candidate name match; notice endpoints and field truth are not independently confirmed",
            "runtime_event_inserted": False,
        },
        "algorithm": {
            "route": "spatial.routing.compute_route",
            "time_window": "spatial.temporal_routing.compute_route_with_temporal_conditions",
            "mode": "walk",
            "departure_time_model": "edge duration estimated by the project routing model",
        },
        "official_notice_route": {
            "basis": "source notice names Wenlan Gate to Wenli/Information campus as a detour direction",
            "baseline": public_baseline,
            "during_notice": public_active,
            "after_expiry": public_expired,
            "comparison": public_comparison,
            "interpretation": "The baseline route already avoids graph edges carrying the notice road names, so the event does not change this route.",
        },
        "route_sensitivity_case": {
            "basis": "existing project POIs; selected to test whether this notice constraint changes a route that traverses a name-matched edge",
            "not_a_notice_prescribed_od": True,
            "baseline": sensitivity_baseline,
            "during_notice": sensitivity_active,
            "after_expiry": sensitivity_expired,
            "comparison": sensitivity_comparison,
        },
        "inputs": {
            "notice_sha256": _sha256(NOTICE_PATH),
            "graph_path": "data/whu_road_network.graphml",
            "graph_sha256": _sha256(GRAPH_PATH),
            "poi_path": "data/pois.json",
            "poi_sha256": _sha256(POI_PATH),
        },
        "limits": [
            "公告给出道路名称和日期范围，但未给出每条封闭路段的精确起止节点；回放按路网同名边生成候选绑定。",
            "路线和距离由项目本地路网及算法计算，属于历史离线回放，不表示当前校园路况或现场通行真值。",
            "路线敏感性样例的起终点取自项目 POI 数据，目的是检查约束能否改变受影响路线，不是随机样本或效果估计。",
            "步行时长是模型估算值，不是现场计时。",
        ],
    }


def _svg_text(x: float, y: float, text: str, *, size: int = 18,
              fill: str = "#24364b", weight: str = "400") -> str:
    return (f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" '
            f'font-weight="{weight}" fill="{fill}">{html.escape(text)}</text>')


def build_route_map_svg(result: dict) -> str:
    graph = nx.read_graphml(GRAPH_PATH, node_type=int)
    case = result["route_sensitivity_case"]
    baseline = case["baseline"]
    active = case["during_notice"]
    closure_edges = {
        tuple(edge)
        for edges in result["source_to_route_mapping"]["graph_edges_by_road"].values()
        for edge in edges
    }
    focus_nodes = {
        int(node)
        for route in (baseline, active)
        for node in route["recommended_nodes"]
    }
    focus_nodes.update(node for edge in closure_edges for node in edge[:2])
    xs = [float(graph.nodes[node]["x"]) for node in focus_nodes]
    ys = [float(graph.nodes[node]["y"]) for node in focus_nodes]
    margin_x = max((max(xs) - min(xs)) * 0.08, 0.0007)
    margin_y = max((max(ys) - min(ys)) * 0.08, 0.0005)
    left, right = min(xs) - margin_x, max(xs) + margin_x
    bottom, top = min(ys) - margin_y, max(ys) + margin_y
    width, height = 1180, 760
    map_box = (72.0, 118.0, 1036.0, 548.0)

    def project(lng: float, lat: float) -> tuple[float, float]:
        x0, y0, w, h = map_box
        sx = x0 + (lng - left) / max(right - left, 1e-12) * w
        sy = y0 + h - (lat - bottom) / max(top - bottom, 1e-12) * h
        return sx, sy

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="#f7f9fc"/>',
        '<rect x="28" y="24" width="1124" height="712" rx="18" fill="#ffffff" stroke="#d8e0ea"/>',
        _svg_text(58, 70, "公开施工通知约束下的路线回放", size=28, weight="700"),
        _svg_text(58, 99, "武汉大学公告字段 + 项目校园路网 + 路线算法离线复算", size=16, fill="#607287"),
    ]
    parts.append(f'<rect x="{map_box[0]}" y="{map_box[1]}" width="{map_box[2]}" height="{map_box[3]}" fill="#fbfcfe" stroke="#e6ebf1"/>')

    unique_edges = set()
    for u, v, _key, _data in graph.edges(keys=True, data=True):
        pair = tuple(sorted((int(u), int(v))))
        if pair in unique_edges:
            continue
        unique_edges.add(pair)
        u_data, v_data = graph.nodes[int(u)], graph.nodes[int(v)]
        u_lng, u_lat = float(u_data["x"]), float(u_data["y"])
        v_lng, v_lat = float(v_data["x"]), float(v_data["y"])
        if not (left <= u_lng <= right and left <= v_lng <= right
                and bottom <= u_lat <= top and bottom <= v_lat <= top):
            continue
        x1, y1 = project(u_lng, u_lat)
        x2, y2 = project(v_lng, v_lat)
        parts.append(f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" stroke="#d7dee7" stroke-width="1.15"/>')

    def draw_edges(edges: list[list[int]], color: str, stroke_width: float,
                   dash: str = "") -> None:
        dash_attr = f' stroke-dasharray="{dash}"' if dash else ""
        for edge in edges:
            u, v = int(edge[0]), int(edge[1])
            x1, y1 = project(float(graph.nodes[u]["x"]), float(graph.nodes[u]["y"]))
            x2, y2 = project(float(graph.nodes[v]["x"]), float(graph.nodes[v]["y"]))
            parts.append(f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" stroke="{color}" stroke-width="{stroke_width}" stroke-linecap="round"{dash_attr}/>')

    draw_edges([list(edge) for edge in sorted(closure_edges)], "#c75b5b", 3.4, "7 5")
    draw_edges(baseline["recommended_edges"], "#3974ad", 4.1)
    draw_edges(active["recommended_edges"], "#e69b35", 4.1)

    start_node = int(baseline["start_node"])
    end_node = int(baseline["end_node"])
    for node, label, color, offset in (
        (start_node, baseline["start_poi"]["name"], "#245b8e", (13, -10)),
        (end_node, baseline["end_poi"]["name"], "#8a5d13", (13, 24)),
    ):
        x, y = project(float(graph.nodes[node]["x"]), float(graph.nodes[node]["y"]))
        parts.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="7" fill="{color}" stroke="#ffffff" stroke-width="3"/>')
        parts.append(_svg_text(x + offset[0], y + offset[1], label, size=16, fill=color, weight="700"))

    legend_y = 696
    legend = [
        ("#d7dee7", "校园路网", ""),
        ("#c75b5b", "公告道路名匹配边", "7 5"),
        ("#3974ad", f"原路线 {baseline['recommended_length_m']:.1f} 米", ""),
        ("#e69b35", f"封闭期间 {active['recommended_length_m']:.1f} 米", ""),
    ]
    x = 58
    for color, label, dash in legend:
        dash_attr = f' stroke-dasharray="{dash}"' if dash else ""
        parts.append(f'<line x1="{x}" y1="{legend_y}" x2="{x + 34}" y2="{legend_y}" stroke="{color}" stroke-width="4"{dash_attr}/>')
        parts.append(_svg_text(x + 42, legend_y + 6, label, size=14, fill="#526477"))
        x += 250
    parts.append(_svg_text(58, 724, "封闭路段按公告道路名匹配，公告未给出精确端点；本图展示算法回放，不代表现场通行核验。", size=13, fill="#6b7888"))
    parts.append("</svg>")
    return "\n".join(parts)


def write_artifacts(output_dir: Path | None = None) -> tuple[Path, Path]:
    output_dir = output_dir or HERE
    output_dir.mkdir(parents=True, exist_ok=True)
    result = build_replay_result()
    result_path = output_dir / "replay_result.json"
    svg_path = output_dir / "route_replay.svg"
    result_path.write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8",
    )
    svg_path.write_text(build_route_map_svg(result), encoding="utf-8")
    return result_path, svg_path


if __name__ == "__main__":
    result_path, svg_path = write_artifacts()
    result = _read_json(result_path)
    public = result["official_notice_route"]["comparison"]
    sensitivity = result["route_sensitivity_case"]["comparison"]
    print(f"结果: {result_path}")
    print(f"路线图: {svg_path}")
    print("公告推荐方向: "
          f"{public['baseline_distance_m']:.1f} m -> "
          f"{public['active_distance_m']:.1f} m, "
          f"基线经过封闭边 {public['baseline_recommended_edges_on_closed_roads']} 条")
    print("路线敏感性样例: "
          f"{sensitivity['baseline_distance_m']:.1f} m -> "
          f"{sensitivity['active_distance_m']:.1f} m, "
          f"增加 {sensitivity['active_minus_baseline_m']:.1f} m, "
          f"封闭后经过封闭边 {sensitivity['active_recommended_edges_on_closed_roads']} 条")
    print(f"事件过期后恢复原路线: {sensitivity['expired_route_restores_baseline']}")
