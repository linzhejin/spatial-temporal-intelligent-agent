"""Build a self-contained replay from production route and clue code.

All notices, reports, source reviews, and road states created here are synthetic.
The script writes experiment outputs and a static/research copy with linked,
sanitized evidence files. It never calls a live provider or the application's
normal clue/event stores.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import sys
import tempfile
import time
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
GRAPH_PATH = ROOT / "data" / "whu_road_network.graphml"
TEMPLATE_PATH = HERE / "viewer_template.html"
OUTPUT_PATH = HERE / "多源时空场景回放.html"
PUBLIC_PAGE = ROOT / "static/research/multisource_interactive_replay_v1/多源时空场景回放.html"
PUBLIC_ALIAS_PAGE = ROOT / "static/research/multisource-scene-replay.html"
DATA_PATH = HERE / "replay_data.json"
SUMMARY_PATH = HERE / "verification_summary.json"

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from agents import scene_execution, tools  # noqa: E402
from agents.scene_source_scheduler import choose_next_source  # noqa: E402
from spatial import road_clues, road_conditions, routing  # noqa: E402
from spatial.coord_transform import gcj02_to_wgs84, wgs84_to_gcj02  # noqa: E402
from spatial.network import get_nearest_node, load_or_download_network  # noqa: E402
from spatial.poi import load_pois  # noqa: E402
from spatial.temporal_routing import compute_route_with_temporal_conditions  # noqa: E402


VIEW_WIDTH = 1000
VIEW_HEIGHT = 680
WALK_MODE = "walk"
ROUTE_STRATEGY = "shortest"


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _poi_named(name: str) -> dict[str, Any]:
    matches = [poi for poi in load_pois() if poi.get("name") == name]
    if len(matches) != 1:
        raise RuntimeError(f"POI name must resolve exactly once: {name}")
    return matches[0]


def _route(graph, start: int, end: int, *, constraints=None, conditions=None) -> dict:
    return routing.compute_route(
        graph,
        start,
        end,
        constraints=constraints or {},
        weights=None,
        mode=WALK_MODE,
        road_conditions=conditions or [],
        strategy_name=ROUTE_STRATEGY,
    )


def _edge_key(edge: Any) -> tuple[int, int, int]:
    u, v, key = map(int, edge)
    return min(u, v), max(u, v), key


def _edge_linestring(graph, u: int, v: int, key: int) -> list[tuple[float, float]]:
    data = graph[u][v][key]
    raw = str(data.get("geometry") or "")
    match = re.fullmatch(r"\s*LINESTRING\s*\((.*)\)\s*", raw, flags=re.IGNORECASE)
    points: list[tuple[float, float]] = []
    if match:
        try:
            points = [tuple(map(float, pair.strip().split()[:2]))
                      for pair in match.group(1).split(",")]
        except (TypeError, ValueError):
            points = []
    if len(points) < 2:
        points = [
            (float(graph.nodes[u]["x"]), float(graph.nodes[u]["y"])),
            (float(graph.nodes[v]["x"]), float(graph.nodes[v]["y"])),
        ]
    node_u = (float(graph.nodes[u]["x"]), float(graph.nodes[u]["y"]))
    first_distance = math.dist(points[0], node_u)
    last_distance = math.dist(points[-1], node_u)
    if last_distance < first_distance:
        points.reverse()
    return points


def _projector(graph):
    coords = [(float(data["x"]), float(data["y"])) for _, data in graph.nodes(data=True)]
    min_lon = min(point[0] for point in coords)
    max_lon = max(point[0] for point in coords)
    min_lat = min(point[1] for point in coords)
    max_lat = max(point[1] for point in coords)
    center_lat = (min_lat + max_lat) / 2
    lon_scale = 111_320 * math.cos(math.radians(center_lat))
    lat_scale = 110_540
    width_m = max(1, (max_lon - min_lon) * lon_scale)
    height_m = max(1, (max_lat - min_lat) * lat_scale)
    padding = 32
    scale = min((VIEW_WIDTH - 2 * padding) / width_m,
                (VIEW_HEIGHT - 2 * padding) / height_m)
    drawn_width = width_m * scale
    drawn_height = height_m * scale
    left = (VIEW_WIDTH - drawn_width) / 2
    top = (VIEW_HEIGHT - drawn_height) / 2

    def project(lon: float, lat: float) -> tuple[float, float]:
        x = left + (lon - min_lon) * lon_scale * scale
        y = top + (max_lat - lat) * lat_scale * scale
        return round(x, 2), round(y, 2)

    return project


def _svg_path(lines: list[list[tuple[float, float]]], project) -> str:
    pieces = []
    for line in lines:
        if len(line) < 2:
            continue
        projected = [project(lon, lat) for lon, lat in line]
        pieces.append("M " + " L ".join(f"{x:.2f} {y:.2f}" for x, y in projected))
    return " ".join(pieces)


def _route_path(graph, result: dict, project) -> str:
    lines = []
    for raw_edge in result.get("recommended_edges") or []:
        u, v, key = map(int, raw_edge)
        lines.append(_edge_linestring(graph, u, v, key))
    return _svg_path(lines, project)


def _map_network_path(graph, project) -> str:
    seen = set()
    lines = []
    for u, v, key, _data in graph.edges(keys=True, data=True):
        identity = _edge_key((u, v, key))
        if identity in seen:
            continue
        seen.add(identity)
        lines.append(_edge_linestring(graph, int(u), int(v), int(key)))
    return _svg_path(lines, project)


def _condition_for_edge(candidate: dict, *, start: float, end: float) -> dict:
    return {
        "id": "simulated-preview-condition",
        "type": "construction",
        "name": "模拟施工封闭（仅本地回放）",
        "description": "构造输入，不表示校园现场事实。",
        "action": "closure",
        "affected_modes": [WALK_MODE],
        "direction": "both",
        "start_time": start,
        "end_time": end,
        "edge": candidate,
        "source": {
            "kind": "research_simulated",
            "scope": "synthetic_development_only",
            "campus_truth": False,
        },
    }


def _clue_payload(*, kind: str, label: str, url: str, candidate: dict,
                  valid_from: float, valid_to: float, summary: str) -> dict:
    return {
        "kind": kind,
        "source_label": label,
        "source_url": url,
        "summary": summary,
        "raw_text": "模拟演示输入；不是实际公告或现场记录。",
        "reported_at": valid_from,
        "valid_from": valid_from,
        "valid_to": valid_to,
        "draft": {
            "event_type": "construction",
            "action": "closure",
            "affected_modes": [WALK_MODE],
            "direction": "both",
            "place": candidate.get("road_name") or "候选道路",
        },
        "edge_candidates": [{**candidate, "distance_m": candidate["dist_m"]}],
    }


def _build_branches(graph, clues: list[dict], *, start: int, end: int,
                    now_epoch: float) -> tuple[dict, dict, dict]:
    compiled = scene_execution.build_pending_clue_scenarios(
        {"start_node": start, "end_node": end}, clues,
        route_graph=graph, mode=WALK_MODE, now_epoch=now_epoch,
    )
    by_outcome = {
        branch["observation_outcome"]: branch
        for branch in compiled["decision_scenarios"]
    }
    open_route = _route(
        graph, start, end,
        constraints=by_outcome["verified_open"]["overrides"]["constraints"],
    )
    fallback_route = _route(
        graph, start, end,
        constraints=by_outcome["unknown"]["overrides"]["constraints"],
    )
    return compiled, open_route, fallback_route


def _route_summary(graph, result: dict, project) -> dict:
    return {
        "distance_m": round(float(result["recommended_length_m"]), 1),
        "duration_min": round(float(result["duration_min"]), 2),
        "edge_count": len(result.get("recommended_edges") or []),
        "path": _route_path(graph, result, project),
        "edges": [list(map(int, edge)) for edge in result.get("recommended_edges") or []],
    }


def _scenario_step(title: str, narrative: str, *, route_keys: list[str],
                   active_route: str, target_state: str, evidence: list[dict],
                   source_count: int, lineage_count: int,
                   independent_count: int, status: str) -> dict:
    return {
        "title": title,
        "narrative": narrative,
        "route_keys": route_keys,
        "active_route": active_route,
        "target_state": target_state,
        "evidence": evidence,
        "source_count": source_count,
        "lineage_count": lineage_count,
        "independent_count": independent_count,
        "status": status,
    }


def _source_scheduler_replay() -> dict:
    candidates = tools._route_scene_source_candidates()
    required = set(tools.ROUTE_SCENE_REQUIRED_FACTS)
    first = choose_next_source(
        required_facts=required,
        known_facts=[],
        candidates=candidates,
        mode=WALK_MODE,
        remaining_time_s=8.0,
        remaining_queries=2,
    )
    second_required = required | {"additional_source_material"}
    second = choose_next_source(
        required_facts=second_required,
        known_facts=["source_material", "validity"],
        candidates=candidates,
        mode=WALK_MODE,
        remaining_time_s=8.0,
        remaining_queries=1,
        attempted_lineage_ids=[first.get("lineage_id")],
    )
    third = choose_next_source(
        required_facts=second_required,
        known_facts=["source_material", "validity", "additional_source_material"],
        candidates=candidates,
        mode=WALK_MODE,
        remaining_time_s=8.0,
        remaining_queries=1,
        attempted_lineage_ids=[first.get("lineage_id"), second.get("lineage_id")],
    )
    if first.get("source_id") != "whu_public_notice_search":
        raise AssertionError("The scheduler did not choose the source with greater fact coverage")
    if second.get("source_id") != "public_web_search":
        raise AssertionError("The scheduler did not seek a second source document")
    if (third.get("status") != "no_eligible_source"
            or "road_binding" not in third.get("missing_facts", [])):
        raise AssertionError("The scheduler did not stop when remaining facts need manual input")
    return {
        "method": "route_fact_gap_source_scheduling_v1",
        "ranking_rule": first["ranking_rule"],
        "probability_model_used": False,
        "fact_presence_is_not_verification": True,
        "required_facts": sorted(tools.ROUTE_SCENE_REQUIRED_FACTS),
        "stages": [
            {
                "title": "现有线索库没有匹配材料",
                "observed_facts": [],
                "attempted_lineages": [],
                "schedule": first,
                "input_scope": "演示用状态输入；调度结果由项目算法计算",
            },
            {
                "title": "通知材料和明确时段已登记",
                "observed_facts": ["source_material", "validity"],
                "attempted_lineages": [first.get("lineage_id")],
                "schedule": second,
                "input_scope": "模拟字段覆盖；不代表校内实际通知",
            },
            {
                "title": "第二份来源材料已登记",
                "observed_facts": [
                    "source_material", "validity", "additional_source_material",
                ],
                "attempted_lineages": [first.get("lineage_id"), second.get("lineage_id")],
                "schedule": third,
                "input_scope": "来源关系仍待人工核对，不自动认定相互独立",
            },
        ],
    }


def _make_replay() -> tuple[dict, dict]:
    if not GRAPH_PATH.is_file():
        raise RuntimeError(
            "Local campus graph is missing; the replay will not download a replacement."
        )
    graph = load_or_download_network()
    graph_hash = _sha256(GRAPH_PATH)
    start_poi = _poi_named("武汉大学枫园食堂")
    end_poi = _poi_named("武汉大学茶港门")
    start = get_nearest_node(
        graph, float(start_poi["coordinates"]["lng"]), float(start_poi["coordinates"]["lat"]),
    )
    end = get_nearest_node(
        graph, float(end_poi["coordinates"]["lng"]), float(end_poi["coordinates"]["lat"]),
    )
    now_epoch = time.time()
    baseline = _route(graph, start, end)
    base_edges = [tuple(map(int, edge)) for edge in baseline["recommended_edges"]]

    selected = None
    confirmed_route = None
    for edge_id in base_edges:
        node = graph.nodes[edge_id[0]]
        gcj = wgs84_to_gcj02(float(node["x"]), float(node["y"]))
        candidate = road_conditions.snap_to_edge(
            graph, gcj[0], gcj[1], edge_ref=edge_id,
        )
        if candidate is None or not candidate.get("edges"):
            continue
        condition = _condition_for_edge(
            candidate, start=now_epoch - 20, end=now_epoch + 3600,
        )
        trial = _route(graph, start, end, conditions=[condition])
        trial_edges = [tuple(map(int, item)) for item in trial["recommended_edges"]]
        if (trial_edges != base_edges
                and float(trial["recommended_length_m"]) > float(baseline["recommended_length_m"])):
            selected = candidate
            confirmed_route = trial
            break
    if selected is None or confirmed_route is None:
        raise RuntimeError("No route edge produced a verified detour in the current graph")

    project = _projector(graph)
    baseline_data = _route_summary(graph, baseline, project)
    target_edge_keys = {_edge_key(edge) for edge in selected["edges"]}
    closed_edge_keys = {_edge_key(edge) for edge in confirmed_route["recommended_edges"]}
    if target_edge_keys & closed_edge_keys:
        raise AssertionError("Production route still uses an edge in the adopted closure corridor")

    previous_clue_path = road_clues._CLUES_FILE
    previous_condition_path = road_conditions._CONDITIONS_FILE
    previous_condition_cache = (
        road_conditions._cache, road_conditions._cache_mtime, road_conditions._cache_error,
    )
    prior_reviews_env = os.environ.get("ROAD_SOURCE_RELATIONSHIP_REVIEWS_FILE")
    with tempfile.TemporaryDirectory(prefix="multisource-demo-") as temp_dir:
        temp = Path(temp_dir)
        clue_path = temp / "clues.json"
        condition_path = temp / "road_conditions.json"
        reviews_path = temp / "source_relationship_reviews.json"
        condition_path.write_text("[]\n", encoding="utf-8")
        road_clues._CLUES_FILE = str(clue_path)
        road_conditions._CONDITIONS_FILE = str(condition_path)
        os.environ["ROAD_SOURCE_RELATIONSHIP_REVIEWS_FILE"] = str(reviews_path)
        road_conditions._cache = None
        road_conditions._cache_mtime = 0.0
        road_conditions._cache_error = None
        try:
            valid_from = now_epoch - 120
            valid_to = now_epoch + 3600
            official = road_clues.create_clue(_clue_payload(
                kind="official_notice",
                label="模拟校方通知（构造）",
                url="https://notice.example/road-work?utm_source=demo",
                candidate=selected,
                valid_from=valid_from,
                valid_to=valid_to,
                summary="模拟通知：东湖南路施工管控。",
            ))
            forwarded = road_clues.create_clue(_clue_payload(
                kind="official_notice",
                label="模拟转发通知（构造）",
                url="https://notice.example/road-work?utm_medium=forward",
                candidate=selected,
                valid_from=valid_from,
                valid_to=valid_to,
                summary="模拟转发：东湖南路施工管控。",
            ))
            single_compiled, single_open, single_fallback = _build_branches(
                graph, [official], start=start, end=end, now_epoch=now_epoch,
            )
            forwarded_compiled, forwarded_open, forwarded_fallback = _build_branches(
                graph, [official, forwarded], start=start, end=end, now_epoch=now_epoch,
            )
            duplicate_relation = road_clues.source_relationships([official, forwarded])[0]
            if duplicate_relation["status"] != "known_same_source":
                raise AssertionError("Forwarded notice was not classified as the same source")
            if len(forwarded_compiled["source_lineage_ids"]) != 1:
                raise AssertionError("Forwarded notice increased the unique lineage count")
            if single_fallback["recommended_edges"] != forwarded_fallback["recommended_edges"]:
                raise AssertionError("A forwarded clue changed the conservative fallback route")
            if (single_open["recommended_edges"] != baseline["recommended_edges"]
                    or forwarded_open["recommended_edges"] != baseline["recommended_edges"]):
                raise AssertionError("The open branch does not match the baseline route")

            field_report = road_clues.create_clue(_clue_payload(
                kind="ugc_report",
                label="模拟现场上报（构造）",
                url="https://field-report.example/reports/road-work-02",
                candidate=selected,
                valid_from=valid_from,
                valid_to=valid_to,
                summary="模拟现场上报：东湖南路施工封闭。",
            ))
            conflicting_report = dict(field_report)
            conflicting_report["clue_id"] = "synthetic-conflicting-direction"
            conflicting_report["source_label"] = "模拟方向不一致上报（构造）"
            conflicting_report["source_url"] = (
                "https://field-report.example/reports/road-work-direction"
            )
            conflicting_report["source_lineage_id"] = "synthetic-conflicting-source"
            conflicting_report["draft"] = {**field_report["draft"], "direction": "forward"}
            try:
                scene_execution.build_pending_clue_scenarios(
                    {"start_node": start, "end_node": end},
                    [official, conflicting_report],
                    route_graph=graph, mode=WALK_MODE, now_epoch=now_epoch,
                )
            except scene_execution.SceneExecutionInputError as error:
                conflict_message = str(error)
            else:
                raise AssertionError("Conflicting source directions unexpectedly compiled")
            if "冲突" not in conflict_message:
                raise AssertionError("The conflict case did not identify a review requirement")
            _, _, independent_fallback_before = _build_branches(
                graph, [official, field_report], start=start, end=end,
                now_epoch=now_epoch,
            )
            unknown_relation = road_clues.source_relationships([official, field_report])[0]
            if unknown_relation["status"] != "unknown":
                raise AssertionError("Distinct identifiers were incorrectly treated as independent")
            road_clues.review_source_relationship(
                official["clue_id"], field_report["clue_id"],
                status="independent_verified",
                note="模拟复核：两份构造记录设定为分别采集，原始来源互相独立。",
                actor="演示管理员（模拟）",
            )
            independent_compiled, _, independent_fallback = _build_branches(
                graph, [official, field_report], start=start, end=end,
                now_epoch=now_epoch,
            )
            independent_relation = road_clues.source_relationships([official, field_report])[0]
            if independent_relation["status"] != "independent_verified":
                raise AssertionError("The simulated human relationship review did not persist")
            if independent_compiled["independence_verified_count"] != 2:
                raise AssertionError("Reviewed independent source count should be two clues")
            if independent_fallback_before["recommended_edges"] != independent_fallback["recommended_edges"]:
                raise AssertionError("Source relation review alone changed the fallback route")

            reviewing_official = road_clues.update_clue(
                official["clue_id"], {"status": "reviewing"}, actor="演示管理员（模拟）",
            )
            reviewing_field = road_clues.update_clue(
                field_report["clue_id"], {"status": "reviewing"}, actor="演示管理员（模拟）",
            )
            adopted_condition, adopted_rows, already_adopted = road_clues.adopt_clues(
                reviewing_official["clue_id"], [reviewing_field["clue_id"]],
                edge=selected,
                cond_type="construction",
                name="模拟施工封闭（本地回放）",
                description="构造事件；只用于本地回放，不表示现场事实。",
                start_time=valid_from,
                end_time=valid_to - 60,
                action="closure",
                affected_modes=[WALK_MODE],
                direction="both",
                review_note="模拟人工复核已确认同一路段与同一时段封闭。",
                actor="演示管理员（模拟）",
            )
            if already_adopted or not all(row["status"] == "adopted" for row in adopted_rows):
                raise AssertionError("Simulated manual closure adoption did not complete")
            road_conditions._cache = None
            road_conditions._cache_mtime = 0.0
            active_conditions = road_conditions.list_conditions(strict=True)
            if len(active_conditions) != 1 or active_conditions[0]["id"] != adopted_condition["id"]:
                raise AssertionError("The adopted event did not enter the active route snapshot")
            adopted_route = _route(graph, start, end, conditions=active_conditions)
            adopted_edge_keys = {_edge_key(edge) for edge in adopted_route["recommended_edges"]}
            if target_edge_keys & adopted_edge_keys:
                raise AssertionError("The adopted route did not avoid the confirmed corridor")

            expired_clue = road_clues.create_clue(_clue_payload(
                kind="official_notice",
                label="模拟已过期通知（构造）",
                url="https://notice.example/expired-road-work",
                candidate=selected,
                valid_from=now_epoch - 7200,
                valid_to=now_epoch - 30,
                summary="模拟过期通知：东湖南路施工管控。",
            ))
            if expired_clue["status"] != "expired":
                raise AssertionError("Expired clue was not archived as expired")
            expired_rejected = False
            try:
                scene_execution.build_pending_clue_scenarios(
                    {"start_node": start, "end_node": end}, [expired_clue],
                    route_graph=graph, mode=WALK_MODE, now_epoch=now_epoch,
                )
            except scene_execution.SceneExecutionInputError:
                expired_rejected = True
            if not expired_rejected:
                raise AssertionError("Expired clue unexpectedly entered conditional planning")

            expired_condition = _condition_for_edge(
                selected, start=now_epoch - 3600, end=now_epoch - 30,
            )
            expired_route, expired_effective, expiry_solver = compute_route_with_temporal_conditions(
                routing.compute_route,
                graph=graph,
                mode=WALK_MODE,
                departure_epoch=now_epoch,
                base_conditions=[],
                scheduled_conditions=[expired_condition],
                route_kwargs={
                    "G": graph,
                    "start_node": start,
                    "end_node": end,
                    "constraints": {},
                    "weights": None,
                    "mode": WALK_MODE,
                    "strategy_name": ROUTE_STRATEGY,
                },
            )
            if expired_route["recommended_edges"] != baseline["recommended_edges"]:
                raise AssertionError("An expired event changed the route after its time window")

            fallback_data = _route_summary(graph, single_fallback, project)
            fallback_data["distance_delta_m"] = round(
                fallback_data["distance_m"] - baseline_data["distance_m"], 1,
            )
            fallback_data["distance_delta_pct"] = round(
                fallback_data["distance_delta_m"] / max(1.0, baseline_data["distance_m"]) * 100,
                1,
            )
            routes = {
                "baseline": baseline_data,
                "fallback": fallback_data,
                "closed": _route_summary(graph, adopted_route, project),
                "expired": _route_summary(graph, expired_route, project),
            }
            routes["closed"]["distance_delta_m"] = round(
                routes["closed"]["distance_m"] - baseline_data["distance_m"], 1,
            )
            routes["closed"]["distance_delta_pct"] = round(
                routes["closed"]["distance_delta_m"] / max(1.0, baseline_data["distance_m"]) * 100,
                1,
            )
            if routes["closed"]["edges"] != routes["fallback"]["edges"]:
                raise AssertionError("Unknown fallback and manually adopted closure should agree here")

            start_coords = (float(graph.nodes[start]["x"]), float(graph.nodes[start]["y"]))
            end_coords = (float(graph.nodes[end]["x"]), float(graph.nodes[end]["y"]))
            target_wgs = [gcj02_to_wgs84(float(point[0]), float(point[1]))
                          for point in selected["geometry_gcj"]]
            target_midpoint = target_wgs[len(target_wgs) // 2]
            target_path = _svg_path([target_wgs], project)
            source_names = {
                "official": official["source_label"],
                "forwarded": forwarded["source_label"],
                "field": field_report["source_label"],
            }
            relation_names = {
                "same_source": duplicate_relation["status"],
                "distinct_before_review": unknown_relation["status"],
                "independent_after_review": independent_relation["status"],
            }
            scheduler_result = _source_scheduler_replay()

            data = {
                "generated_at": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime()),
                "evidence_label": "模拟输入 · 项目生产算法实算",
                "map": {
                    "view_width": VIEW_WIDTH,
                    "view_height": VIEW_HEIGHT,
                    "network_path": _map_network_path(graph, project),
                    "target_path": target_path,
                    "start": {"name": start_poi["name"], "x": project(*start_coords)[0],
                              "y": project(*start_coords)[1]},
                    "end": {"name": end_poi["name"], "x": project(*end_coords)[0],
                            "y": project(*end_coords)[1]},
                    "target": {"x": project(*target_midpoint)[0],
                               "y": project(*target_midpoint)[1]},
                },
                "route": {
                    "mode": "步行",
                    "strategy": "shortest",
                    "start_name": start_poi["name"],
                    "end_name": end_poi["name"],
                    "departure_epoch": round(now_epoch, 3),
                    "departure_label": time.strftime("%H:%M", time.localtime(now_epoch)),
                },
                "target": {
                    "road_name": selected.get("road_name") or "未命名道路",
                    "edge_count": len(selected["edges"]),
                    "length_m": float(selected.get("chain_length_m") or 0),
                    "edge_ids": selected["edges"],
                },
                "graph": {
                    "path": "data/whu_road_network.graphml",
                    "sha256": graph_hash,
                    "node_count": int(graph.number_of_nodes()),
                    "directed_edge_count": int(graph.number_of_edges()),
                },
                "algorithm": {
                    "route": "spatial.routing.compute_route",
                    "source_relation": "spatial.road_clues.source_relationships / review_source_relationship",
                    "conditional_plan": "agents.scene_execution.build_pending_clue_scenarios",
                    "event_adoption": "spatial.road_clues.adopt_clues + spatial.road_conditions.list_conditions",
                    "expiry": "spatial.temporal_routing.compute_route_with_temporal_conditions",
                    "source_scheduler": "agents.scene_source_scheduler.choose_next_source",
                    "source_orchestration": "agents.tools._schedule_route_scene_source",
                    "fact_presence": "agents.road_clue_tools._route_fact_presence",
                },
                "source_scheduler": scheduler_result,
                "routes": routes,
                "source_names": source_names,
                "relation_statuses": relation_names,
                "scenarios": {
                    "single": {
                        "label": "只有一条待核线索",
                        "steps": [
                            _scenario_step(
                                "出发前基线", "当前没有已采纳道路事件，按最短路线规划。",
                                route_keys=["baseline"], active_route="baseline",
                                target_state="none", evidence=[], source_count=0,
                                lineage_count=0, independent_count=0,
                                status="未收到事件",
                            ),
                            _scenario_step(
                                "收到模拟通知", "通知只生成待核线索。系统不把一条消息直接当作封路。",
                                route_keys=["baseline", "fallback"], active_route="fallback",
                                target_state="pending", evidence=[{
                                    "label": official["source_label"],
                                    "detail": "模拟道路通知 · 尚未核实路面状态",
                                    "relation": "一条来源记录",
                                }], source_count=1, lineage_count=1,
                                independent_count=0, status="待人工核实",
                            ),
                            _scenario_step(
                                "保留两种走法", "开放分支沿原路线；未确认分支走保底绕行。图上同时保留两条路线。",
                                route_keys=["baseline", "fallback"], active_route="fallback",
                                target_state="pending", evidence=[{
                                    "label": official["source_label"],
                                    "detail": "来源关系尚无第二条记录可核对",
                                    "relation": "独立来源数：0",
                                }], source_count=1, lineage_count=1,
                                independent_count=0, status="条件备选 · 未认定封路",
                            ),
                        ],
                    },
                    "forwarded": {
                        "label": "同一通知被转发",
                        "steps": [
                            _scenario_step(
                                "出发前基线", "路线仍按本地校园图的最短路计算。",
                                route_keys=["baseline"], active_route="baseline",
                                target_state="none", evidence=[], source_count=0,
                                lineage_count=0, independent_count=0,
                                status="未收到事件",
                            ),
                            _scenario_step(
                                "原通知进入系统", "一条构造通知形成一个待核线索，路线保留原路和保底绕行。",
                                route_keys=["baseline", "fallback"], active_route="fallback",
                                target_state="pending", evidence=[{
                                    "label": official["source_label"],
                                    "detail": "模拟通知 · 同源标识已记录",
                                    "relation": "待核",
                                }], source_count=1, lineage_count=1,
                                independent_count=0, status="条件备选 · 未认定封路",
                            ),
                            _scenario_step(
                                "同一消息被转发", "转发地址只改变跟踪参数；来源规范化后仍指向同一条原始通知。",
                                route_keys=["baseline", "fallback"], active_route="fallback",
                                target_state="pending", evidence=[{
                                    "label": official["source_label"],
                                    "detail": "原始通知地址（模拟）",
                                    "relation": "来源谱系 1",
                                }, {
                                    "label": forwarded["source_label"],
                                    "detail": "转发地址（模拟）",
                                    "relation": "同一来源，不重复计数",
                                }], source_count=2, lineage_count=1,
                                independent_count=0, status="来源重复 · 仍待核实",
                            ),
                            _scenario_step(
                                "路线不因转发改变", "第二条记录没有增加独立证据，条件路线与保底线保持不变。",
                                route_keys=["baseline", "fallback"], active_route="fallback",
                                target_state="pending", evidence=[{
                                    "label": "两条记录",
                                    "detail": "系统识别为同一来源",
                                    "relation": "独立来源数：0",
                                }], source_count=2, lineage_count=1,
                                independent_count=0, status="不重复加权",
                            ),
                        ],
                    },
                    "independent": {
                        "label": "独立来源经人工确认封闭",
                        "steps": [
                            _scenario_step(
                                "出发前基线", "没有正式生效的道路封闭事件，当前最短路线保持不变。",
                                route_keys=["baseline"], active_route="baseline",
                                target_state="none", evidence=[], source_count=0,
                                lineage_count=0, independent_count=0,
                                status="基线路线",
                            ),
                            _scenario_step(
                                "两条模拟线索到达", "通知和现场上报都指向同一路段与时间窗；来源关系先标为未知。",
                                route_keys=["baseline", "fallback"], active_route="fallback",
                                target_state="pending", evidence=[{
                                    "label": source_names["official"],
                                    "detail": "模拟校方通知",
                                    "relation": "待核",
                                }, {
                                    "label": source_names["field"],
                                    "detail": "模拟现场上报",
                                    "relation": "关系未知",
                                }], source_count=2, lineage_count=2,
                                independent_count=0, status="两条线索 · 尚未证实独立",
                            ),
                            _scenario_step(
                                "管理员核对来源", "人工复核记录把两条构造记录标成独立来源；这一步仍没有认定道路封闭。",
                                route_keys=["baseline", "fallback"], active_route="fallback",
                                target_state="pending", evidence=[{
                                    "label": "来源关系复核",
                                    "detail": "已记录模拟核验依据",
                                    "relation": "独立来源数：2",
                                }], source_count=2, lineage_count=2,
                                independent_count=2, status="来源已核 · 道路仍待核",
                            ),
                            _scenario_step(
                                "管理员确认并采纳封闭", "再经过单独的道路状态复核后，正式事件进入路线快照；算法重新避开东湖南路候选走廊。",
                                route_keys=["baseline", "closed"], active_route="closed",
                                target_state="closed", evidence=[{
                                    "label": "道路状态复核",
                                    "detail": "模拟管理员确认封闭并采纳事件",
                                    "relation": "来源复核与道路复核分开",
                                }, {
                                    "label": "路线重算",
                                    "detail": "调用项目生产路线算法",
                                    "relation": "目标边已避开",
                                }], source_count=2, lineage_count=2,
                                independent_count=2, status="已采纳模拟封闭",
                            ),
                        ],
                    },
                    "conflict": {
                        "label": "来源信息互相矛盾",
                        "steps": [
                            _scenario_step(
                                "出发前基线", "没有已核实的封闭事件，路线按当前已确认路况计算。",
                                route_keys=["baseline"], active_route="baseline",
                                target_state="none", evidence=[], source_count=0,
                                lineage_count=0, independent_count=0,
                                status="基线路线",
                            ),
                            _scenario_step(
                                "两条模拟记录到达", "通知和现场上报指向同一候选道路，但记录的行驶方向不同。",
                                route_keys=["baseline"], active_route="baseline",
                                target_state="pending", evidence=[{
                                    "label": "模拟校方通知（构造）",
                                    "detail": "记录道路双向受影响",
                                    "relation": "来源关系未知",
                                }, {
                                    "label": "模拟现场上报（构造）",
                                    "detail": "记录道路单向受影响",
                                    "relation": "方向信息冲突",
                                }], source_count=2, lineage_count=2,
                                independent_count=0, status="方向不一致 · 暂不采纳",
                            ),
                            _scenario_step(
                                "停止自动生成封闭路线", conflict_message,
                                route_keys=["baseline"], active_route="baseline",
                                target_state="pending", evidence=[{
                                    "label": "条件路线检查",
                                    "detail": "生产条件路线编译器拒绝冲突输入",
                                    "relation": "需人工核对道路方向",
                                }], source_count=2, lineage_count=2,
                                independent_count=0, status="转人工复核",
                            ),
                        ],
                    },
                    "expired": {
                        "label": "事件已过期",
                        "steps": [
                            _scenario_step(
                                "出发前基线", "没有有效道路约束，路线沿最短路通行。",
                                route_keys=["baseline"], active_route="baseline",
                                target_state="none", evidence=[], source_count=0,
                                lineage_count=0, independent_count=0,
                                status="基线路线",
                            ),
                            _scenario_step(
                                "通知时段结束", "构造通知的有效时段已在本次出发前结束，系统把线索归档为过期。",
                                route_keys=["baseline"], active_route="expired",
                                target_state="expired", evidence=[{
                                    "label": "模拟已过期通知",
                                    "detail": "有效时间早于本次出发时刻",
                                    "relation": "已归档，不参与条件规划",
                                }], source_count=1, lineage_count=1,
                                independent_count=0, status="过期 · 不影响路线",
                            ),
                            _scenario_step(
                                "路线恢复基线", "生产时间窗求解器确认该封闭不覆盖本次路线时间，路线与基线一致。",
                                route_keys=["baseline"], active_route="expired",
                                target_state="expired", evidence=[{
                                    "label": "时间窗复核",
                                    "detail": "过期事件生效数量：0",
                                    "relation": "路线未被历史事件改变",
                                }], source_count=0, lineage_count=0,
                                independent_count=0, status="时段失效 · 路线不绕行",
                            ),
                        ],
                    },
                },
                "checks": [
                    {"name": "转发不增加来源数", "passed": True,
                     "detail": f"两条记录，{len(forwarded_compiled['source_lineage_ids'])} 个来源谱系"},
                    {"name": "缺项调度选择可补字段较多的来源", "passed": True,
                     "detail": "武汉大学通知可补原文材料与明确时段，调度结果由生产函数计算"},
                    {"name": "来源材料齐备后停止无效自动查询", "passed": True,
                     "detail": "第二份材料到达后，剩余路段/影响/方向/方式缺口转人工核对"},
                    {"name": "确认封闭后避开目标道路", "passed": True,
                     "detail": f"目标候选走廊共 {len(selected['edges'])} 条有向边，路线未使用"},
                    {"name": "已过期线索不进入条件规划", "passed": True,
                     "detail": "生产编译器拒绝 expired 状态"},
                    {"name": "过期事件不改变路线", "passed": True,
                     "detail": f"时间窗求解收敛={bool(expiry_solver['converged'])}，有效事件数={len(expired_effective)}"},
                    {"name": "独立来源仍需道路状态复核", "passed": True,
                     "detail": "来源复核前后保底路线相同；仅采纳模拟封闭事件后走闭合情景"},
                    {"name": "冲突来源不生成自动封闭路线", "passed": True,
                     "detail": "方向不一致时生产条件路线编译器停止并要求人工核对"},
                ],
            }
            summary = {
                "version": "multisource-interactive-replay-v1",
                "evidence_status": "synthetic sources/events; production route and clue functions executed on local project graph",
                "graph_sha256": graph_hash,
                "graph_nodes": int(graph.number_of_nodes()),
                "graph_directed_edges": int(graph.number_of_edges()),
                "route": {
                    "from": start_poi["name"],
                    "to": end_poi["name"],
                    "mode": "walk",
                    "strategy": "shortest",
                    "road_name": selected.get("road_name"),
                    "closure_corridor_edges": len(selected["edges"]),
                    "baseline_distance_m": baseline_data["distance_m"],
                    "fallback_distance_m": fallback_data["distance_m"],
                    "confirmed_closed_distance_m": routes["closed"]["distance_m"],
                    "detour_delta_m": routes["closed"]["distance_delta_m"],
                    "detour_delta_pct": routes["closed"]["distance_delta_pct"],
                    "expired_distance_m": routes["expired"]["distance_m"],
                },
                "source_relation_statuses": relation_names,
                "checks": data["checks"],
                "input_fingerprints": {
                    "builder": _sha256(Path(__file__)),
                    "graph": graph_hash,
                    "route_algorithm": _sha256(ROOT / "spatial" / "routing.py"),
                    "scene_compiler": _sha256(ROOT / "agents" / "scene_execution.py"),
                    "source_audit": _sha256(ROOT / "spatial" / "road_clues.py"),
                    "event_store": _sha256(ROOT / "spatial" / "road_conditions.py"),
                    "temporal_solver": _sha256(ROOT / "spatial" / "temporal_routing.py"),
                    "source_scheduler": _sha256(ROOT / "agents" / "scene_source_scheduler.py"),
                    "source_orchestration": _sha256(ROOT / "agents" / "tools.py"),
                    "clue_fact_presence": _sha256(ROOT / "agents" / "road_clue_tools.py"),
                },
                "limitations": [
                    "all notice/report text, source relation evidence, closure truth and time windows are constructed inputs",
                    "the route and source rules are real project functions; the result is not a field validation or provider integration",
                    "the local campus graph is a project snapshot, not a real-time passability truth source",
                    "distance and duration describe these fixed endpoints and this graph snapshot only",
                ],
            }
            return data, summary
        finally:
            road_clues._CLUES_FILE = previous_clue_path
            road_conditions._CONDITIONS_FILE = previous_condition_path
            (road_conditions._cache, road_conditions._cache_mtime,
             road_conditions._cache_error) = previous_condition_cache
            if prior_reviews_env is None:
                os.environ.pop("ROAD_SOURCE_RELATIONSHIP_REVIEWS_FILE", None)
            else:
                os.environ["ROAD_SOURCE_RELATIONSHIP_REVIEWS_FILE"] = prior_reviews_env


def build() -> dict:
    data, summary = _make_replay()
    template = TEMPLATE_PATH.read_text(encoding="utf-8")
    data_json = json.dumps(data, ensure_ascii=False, separators=(",", ":"))
    data_json = data_json.replace("<", "\\u003c").replace(">", "\\u003e")
    output = template.replace("__REPLAY_DATA__", data_json)
    OUTPUT_PATH.write_text(output, encoding="utf-8")
    PUBLIC_PAGE.parent.mkdir(parents=True, exist_ok=True)
    PUBLIC_PAGE.write_text(output, encoding="utf-8")
    alias_output = output
    for relative_path in (
        "decision_relevant_source_scheduler_v1/index.html",
        "amap_readonly_probe_v3/observed_summary.json",
        "multisource_unified_case_v1/校园多源约束演示.html",
        "whu_official_notice_current_graph_replay_v1/summary.json",
    ):
        alias_output = alias_output.replace(
            f'href="../{relative_path}"', f'href="{relative_path}"',
        )
    PUBLIC_ALIAS_PAGE.write_text(alias_output, encoding="utf-8")
    linked_materials = {
        ROOT / "experiments/amap_readonly_probe_v3/observed_summary.json":
            ROOT / "static/research/amap_readonly_probe_v3/observed_summary.json",
        ROOT / "experiments/multisource_unified_case_v1/校园多源约束演示.html":
            ROOT / "static/research/multisource_unified_case_v1/校园多源约束演示.html",
        ROOT / "experiments/whu_official_notice_current_graph_replay_v1/summary.json":
            ROOT / "static/research/whu_official_notice_current_graph_replay_v1/summary.json",
    }
    for source_path, public_path in linked_materials.items():
        public_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source_path, public_path)
    DATA_PATH.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    SUMMARY_PATH.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return summary


if __name__ == "__main__":
    print(json.dumps(build(), ensure_ascii=False, indent=2))
