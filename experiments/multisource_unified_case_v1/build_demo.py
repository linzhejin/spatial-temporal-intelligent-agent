"""Build an isolated, reproducible multi-source campus route demonstration.

The photograph and model inference are real local inputs.  The photograph's
location/time, management record, review and traffic observation are simulated.
All clue/event writes go to a temporary directory, never to the product stores.
"""

from __future__ import annotations

import argparse
import base64
from contextlib import ExitStack
from datetime import datetime, timedelta, timezone
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import sys
import tempfile
import time
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
GRAPH_PATH = ROOT / "data" / "whu_road_network.graphml"
PHOTO_PATH = ROOT / "output" / "experiments" / "scene_sources_audit" / "field_day4_images" / "image1.jpeg"
HELPER_PATH = ROOT / "experiments" / "multisource_interactive_replay_v1" / "build_replay.py"
LIVE_EVIDENCE_PATH = ROOT / "experiments" / "amap_readonly_probe_v2" / "observed_summary.json"
TEMPLATE_PATH = HERE / "viewer_template.html"
RESULT_PATH = HERE / "case_result.json"
VISION_PATH = HERE / "vision_result.json"
HTML_PATH = HERE / "校园多源约束演示.html"
VALIDATION_ROOT = Path(os.environ.get("LUOJIA_VALIDATION_ROOT", r"D:\LuoJiaValidation"))
MODEL_DIR = VALIDATION_ROOT / "owlvit_onnx_int8_20261221_opset18"
RUNTIME = VALIDATION_ROOT / "construction_onnx_runtime_20261221" / "Scripts" / "python.exe"

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import config  # noqa: E402
from agents import tools as agent_tools  # noqa: E402
from spatial import live_traffic, road_clues, road_conditions  # noqa: E402
from spatial.coord_transform import wgs84_to_gcj02  # noqa: E402
from spatial.network import load_or_download_network  # noqa: E402
from spatial.routing_index import get_routing_index  # noqa: E402
from storage import database, vision_repository  # noqa: E402
from vision.construction_assist import run_construction_assist  # noqa: E402

CHINA = timezone(timedelta(hours=8))
DEPARTURE = datetime(2026, 12, 19, 8, 30, tzinfo=CHINA).timestamp()
START_NODE = 13565526936
END_NODE = 13246350954
CONSTRUCTION_EDGE = (13266196559, 13266196567, 0)
TRAFFIC_EDGE = (13732671241, 12802032531, 0)
JOB_ID = "a6f6c6b1-d237-43fa-8ea2-b01ae48a3e8e"
ADMIN_HEADERS = {"X-Admin-Token": "isolated-demo-token"}


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _helper():
    spec = importlib.util.spec_from_file_location("campus_replay_map_helpers", HELPER_PATH)
    if spec is None or spec.loader is None:
        raise RuntimeError("Cannot load existing campus map helpers")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _vision(reuse: bool) -> dict:
    photo_hash = sha256(PHOTO_PATH)
    if reuse:
        saved = json.loads(VISION_PATH.read_text(encoding="utf-8"))
        if saved.get("photo_sha256") != photo_hash:
            raise RuntimeError("Saved inference does not match the current photograph")
        result = saved["result"]
    else:
        if not RUNTIME.is_file() or not (MODEL_DIR / "model.int8.onnx").is_file():
            raise RuntimeError("The local OWL-ViT model or its isolated runtime is missing")
        result = run_construction_assist(
            PHOTO_PATH, model_dir=MODEL_DIR, runtime_python=RUNTIME,
            max_frame_pixels=12_500_000, deadline=time.monotonic() + 120,
            cancel_check=lambda: False,
        )
        VISION_PATH.write_text(json.dumps({
            "photo_sha256": photo_hash, "result": result,
            "source": "local historical campus photo and actual local model inference",
        }, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    if result.get("status") != "completed" or not result.get("candidates"):
        raise RuntimeError("The real image model did not return a construction candidate")
    return result


def _snap(graph, edge):
    u, v, key = edge
    attrs = graph[u][v][key]
    point = road_conditions._edge_line(graph, u, v, attrs).interpolate(0.5, normalized=True)
    lng, lat = wgs84_to_gcj02(float(point.x), float(point.y))
    snap = road_conditions.snap_to_edge(graph, lng, lat, edge_ref=edge)
    if not snap or (int(snap["u"]), int(snap["v"]), int(snap["key"])) != edge:
        raise RuntimeError("The selected campus edge could not be matched")
    return snap


def _simulated_traffic(graph, edge, helpers):
    u, v, key = edge
    attrs = graph[u][v][key]
    points = helpers._edge_linestring(graph, u, v, key)
    lat0 = sum(point[1] for point in points) / len(points)
    dx = (points[-1][0] - points[0][0]) * math.cos(math.radians(lat0)) * 111_320
    dy = (points[-1][1] - points[0][1]) * 110_540
    angle = math.degrees(math.atan2(dy, dx)) % 360
    polyline = ";".join(
        f"{lng:.8f},{lat:.8f}"
        for lng, lat in (wgs84_to_gcj02(lon, latitude) for lon, latitude in points)
    )
    raw = {
        "status": "1", "trafficinfo": {"roads": [{
            "name": attrs["name"], "status": "3", "speed": "5",
            "angle": angle, "direction": "模拟道路方向", "polyline": polyline,
        }]},
    }
    snapshot = live_traffic._normalize_provider_response(raw, DEPARTURE)
    snapshot.update({
        "status": "ok", "freshness": "fresh", "age_seconds": 0,
        "roads_count": 1, "source_label": live_traffic.SOURCE_LABEL,
        "coverage_note": "模拟交通样本，仅用于本地演示。",
    })
    matched = live_traffic.match_traffic_roads(
        get_routing_index(graph).for_mode("drive").graph,
        snapshot["roads"], fetched_at_epoch=DEPARTURE,
    )
    if not any(list(edge) in row["edge"]["directed_edges"] for row in matched["conditions"]):
        raise RuntimeError("Synthetic provider traffic did not match the intended directed edge")
    return raw, snapshot, matched


def _response(response, expected, action):
    body = response.get_json(silent=True) or {}
    if response.status_code != expected:
        raise RuntimeError(f"{action}: HTTP {response.status_code}: {body}")
    return body.get("data") or {}


def _route_args(graph):
    start = graph.nodes[START_NODE]
    end = graph.nodes[END_NODE]
    return {
        "start": {"type": "coord", "name": "枫园食堂附近", "coordinates": {
            "lng": float(start["x"]), "lat": float(start["y"])}},
        "end": {"type": "coord", "name": "茶港门附近", "coordinates": {
            "lng": float(end["x"]), "lat": float(end["y"])}},
        "mode": "drive", "strategy": "shortest",
    }


def _conditional_policy(app, graph, traffic_snapshot, clue_ids):
    """Run the existing agent route tool on both pending source clues."""
    args = _route_args(graph)
    args.update({
        "scene_query_keyword": "学府路",
        "execution_policy": {
            "arrival_deadline": datetime.fromtimestamp(
                DEPARTURE + 1800, tz=CHINA,
            ).isoformat(),
            "scene_clue_ids": clue_ids,
        },
    })
    context = {
        "query": "驾车前往茶港门，学府路情况不明，请保留备选并在途中核实。",
        "_route_plan_now_epoch": DEPARTURE,
        "_route_graph_snapshot": graph,
        "_route_proof_identity": {"database_url": "isolated-demo", "owner_id": "demo-owner"},
    }
    with ExitStack() as stack:
        stack.enter_context(app.app_context())
        stack.enter_context(patch.object(agent_tools, "_ensure_graph", return_value=graph))
        stack.enter_context(patch.object(agent_tools, "list_conditions", return_value=[]))
        stack.enter_context(patch.object(agent_tools, "_weather_snapshot", return_value=None))
        stack.enter_context(patch.object(live_traffic, "fetch_live_traffic", return_value=traffic_snapshot))
        result, _artifact = agent_tools.execute_tool("plan_route", args, context)
    if result.get("decision_status") != "conditional_policy_ready":
        raise RuntimeError(f"Conditional route did not become ready: {result}")
    policy = result["conditional_execution_policy"]
    schedule = policy["verification_schedule"]
    return {
        "decision_status": result["decision_status"],
        "method": policy["method"],
        "query_timing": policy["query_timing"],
        "schedule_status": schedule["status"],
        "query_kind": schedule["query_kind"],
        "shared_prefix_distance_m": policy["shared_prefix_distance_m"],
        "observation_cutoff_after_start_s": policy["observation_cutoff_after_start_s"],
        "fallback_label": policy["fallback_label"],
        "scenario_results": result.get("scenario_results") or [],
        "evidence_status": policy["evidence_basis"]["status"],
        "source_kinds": sorted(item["kind"] for item in policy["evidence_basis"]["sources"]),
        "distance_comparison": schedule.get("route_cost_comparison"),
    }


def _create_isolated_event(graph, candidate, snap, traffic_snapshot):
    """Exercise the actual manager endpoints with a simulated vision job."""
    import api.routes as routes
    from app import create_app

    captured = datetime.fromtimestamp(DEPARTURE, tz=timezone.utc)
    job = {
        "job_id": JOB_ID, "purpose": "operational", "media_kind": "image",
        "status": "needs_review", "captured_at": captured,
        "result": {"candidates": [candidate]},
        "candidate_reviews": {"0": {"status": "confirmed"}},
        "anchor_gcj": {"lng": snap["snap_lng_gcj"], "lat": snap["snap_lat_gcj"]},
    }
    with tempfile.TemporaryDirectory(prefix="campus-unified-case-") as temp_dir:
        temp = Path(temp_dir)
        conditions = temp / "conditions.json"
        conditions.write_text("[]\n", encoding="utf-8")
        with ExitStack() as stack:
            stack.enter_context(patch.object(time, "time", return_value=DEPARTURE))
            stack.enter_context(patch.object(config, "ROAD_CONDITION_ADMIN_PASSWORD", "isolated-demo-password"))
            stack.enter_context(patch.object(config, "ROAD_CONDITION_ADMIN_TOKEN", "isolated-demo-token"))
            stack.enter_context(patch.object(config, "VISION_UPLOAD_DIR", str(temp)))
            stack.enter_context(patch.object(road_clues, "_CLUES_FILE", str(temp / "clues.json")))
            stack.enter_context(patch.object(road_conditions, "_CONDITIONS_FILE", str(conditions)))
            stack.enter_context(patch.object(road_conditions, "_cache", None))
            stack.enter_context(patch.object(road_conditions, "_cache_mtime", 0.0))
            stack.enter_context(patch.object(road_conditions, "_cache_error", None))
            stack.enter_context(patch.dict(os.environ, {
                "ROAD_CONDITIONS_FILE": str(conditions),
                "ROAD_SOURCE_RELATIONSHIP_REVIEWS_FILE": str(temp / "reviews.json"),
            }))
            stack.enter_context(patch.object(routes, "_ensure_network", return_value=(graph, None)))
            stack.enter_context(patch.object(
                routes, "_vision_suggested_edges_for_job",
                return_value={"suggested_edges": [snap]},
            ))
            stack.enter_context(patch.object(database, "initialize", return_value=None))
            stack.enter_context(patch.object(vision_repository, "get_job", return_value=job))
            app = create_app()
            app.config["TESTING"] = True
            app.config["SECRET_KEY"] = "isolated-demo-only-not-a-production-key"
            client = app.test_client()

            image_row = _response(client.post(
                "/api/manager/clues/from-vision",
                json={"job_id": JOB_ID, "candidate_index": 0}, headers=ADMIN_HEADERS,
            ), 201, "image candidate intake")["clues"][0]
            registry = {
                "kind": "management_registry", "record_id": "SIM-DEMO-001",
                "source_unit": "演示管理单位（模拟）", "summary": "学府路施工影响（模拟）",
                "event_type": "construction", "road_hint": "学府路",
                "description": "演示设定：学府路所选路段在规定时段施工，机动车需绕行。",
                "action": "closure", "affected_modes": ["drive"], "direction": "both",
                "valid_from": DEPARTURE - 1800, "valid_to": DEPARTURE + 7200,
            }
            registry_row = _response(client.post(
                "/api/manager/clues", json=registry, headers=ADMIN_HEADERS,
            ), 201, "management record intake")["clues"][0]
            patch_body = {"edge_candidates": [{
                "u": CONSTRUCTION_EDGE[0], "v": CONSTRUCTION_EDGE[1],
                "key": CONSTRUCTION_EDGE[2], "lng": snap["snap_lng_gcj"],
                "lat": snap["snap_lat_gcj"],
            }]}
            registry_row = _response(client.patch(
                f"/api/manager/clues/{registry_row['clue_id']}", json=patch_body,
                headers=ADMIN_HEADERS,
            ), 200, "manual registry edge binding")["clue"]
            image_row = _response(client.patch(
                f"/api/manager/clues/{image_row['clue_id']}",
                json={"status": "reviewing"}, headers=ADMIN_HEADERS,
            ), 200, "simulated image review")["clue"]
            policy = _conditional_policy(
                app, graph, traffic_snapshot, [image_row["clue_id"], registry_row["clue_id"]],
            )
            selected = _response(client.get(
                "/api/road-conditions/snap", query_string={
                    "lng": snap["snap_lng_gcj"], "lat": snap["snap_lat_gcj"],
                    "u": CONSTRUCTION_EDGE[0], "v": CONSTRUCTION_EDGE[1],
                    "key": CONSTRUCTION_EDGE[2], "direction": "both",
                }, headers=ADMIN_HEADERS,
            ), 200, "event edge snap")["snap"]
            adopted = _response(client.post(
                f"/api/manager/clues/{image_row['clue_id']}/adopt", headers=ADMIN_HEADERS,
                json={
                    "type": "construction", "name": "学府路施工封闭（模拟）",
                    "description": "仅为本地演示设定的道路事件。", "direction": "both",
                    "action": "closure", "affected_modes": ["drive"],
                    "start_time": DEPARTURE - 1800, "end_time": DEPARTURE + 3600,
                    "review_note": "演示中模拟人工核对照片、登记、道路和时间。",
                    "lng": selected["snap_lng_gcj"], "lat": selected["snap_lat_gcj"],
                    "edge_ref": {"u": selected["u"], "v": selected["v"], "key": selected["key"]},
                    "binding_token": selected["binding_token"],
                    "clue_ids": [registry_row["clue_id"]],
                },
            ), 201, "simulated event adoption")
            event = adopted["condition"]
            kinds = set((event.get("source") or {}).get("clue_kinds", {}).values())
            if kinds != {"vision", "management_registry"}:
                raise RuntimeError(f"The event lost one of its source types: {kinds}")
            stored = road_conditions.list_conditions(strict=True)
            if len(stored) != 1 or stored[0]["id"] != event["id"]:
                raise RuntimeError("The adopted event did not enter the isolated road store")
            return event, image_row, registry_row, registry, policy


def _route_case(graph, event, traffic_snapshot, *, use_event, use_traffic):
    selected_events = [event] if use_event else []
    snapshot = dict(traffic_snapshot)
    if not use_traffic:
        snapshot["roads"] = []
        snapshot["roads_count"] = 0
    args = _route_args(graph)
    with ExitStack() as stack:
        stack.enter_context(patch.object(time, "time", return_value=DEPARTURE))
        stack.enter_context(patch.object(agent_tools, "_ensure_graph", return_value=graph))
        stack.enter_context(patch.object(agent_tools, "list_conditions", return_value=selected_events))
        stack.enter_context(patch.object(agent_tools, "_weather_snapshot", return_value=None))
        stack.enter_context(patch.object(live_traffic, "fetch_live_traffic", return_value=snapshot))
        context, error = agent_tools._prepare_route_context(
            {"query": "驾车从枫园食堂附近到茶港门附近，考虑道路事件和交通。",
             "_route_plan_now_epoch": DEPARTURE},
            route_modes="drive", include_event_history=True, load_current_weather=False,
        )
        if error:
            raise RuntimeError(f"Cannot prepare route context: {error}")
        frozen = context["_route_conditions_snapshot"]
        result, artifact = agent_tools.execute_tool("plan_route", args, context)
    route = artifact.get("route") if isinstance(artifact, dict) else None
    if not isinstance(route, dict):
        raise RuntimeError(f"Agent plan_route failed: {result}")
    edges = [list(map(int, item)) for item in (
        route.get("recommended_edge_ids") or route.get("recommended_edges") or []
    )]
    if not edges:
        raise RuntimeError("Agent route result contains no directed edges")
    return {
        "distance_m": round(float(route["recommended_length_m"]), 1),
        "duration_min": round(float(route["duration_min"]), 2),
        "edges": edges,
        "uses_construction_edge": list(CONSTRUCTION_EDGE) in edges,
        "uses_traffic_edge": list(TRAFFIC_EDGE) in edges,
        "event_count_in_snapshot": sum(
            (item.get("source") or {}).get("kind") != "amap_live_traffic" for item in frozen),
        "traffic_count_in_snapshot": sum(
            (item.get("source") or {}).get("kind") == "amap_live_traffic" for item in frozen),
        "traffic_summary": context.get("_route_live_traffic_summary"),
        "route_events": route.get("route_events") or [],
    }


def render_html(data):
    if not TEMPLATE_PATH.is_file():
        raise RuntimeError("The local viewer template is missing")
    encoded_data = json.dumps(data, ensure_ascii=False).replace("</", "<\\/")
    photo_data = base64.b64encode(PHOTO_PATH.read_bytes()).decode("ascii")
    html = TEMPLATE_PATH.read_text(encoding="utf-8")
    html = html.replace("__CASE_DATA__", encoded_data).replace("__PHOTO_BASE64__", photo_data)
    HTML_PATH.write_text(html, encoding="utf-8")


def build(reuse_vision=False):
    if not GRAPH_PATH.is_file() or not PHOTO_PATH.is_file():
        raise RuntimeError("The local campus graph or historical photo is missing")
    vision = _vision(reuse_vision)
    graph = load_or_download_network()
    for edge in (CONSTRUCTION_EDGE, TRAFFIC_EDGE):
        if not graph.has_edge(*edge):
            raise RuntimeError(f"The fixed case edge is absent from the graph: {edge}")
    helpers = _helper()
    snap = _snap(graph, CONSTRUCTION_EDGE)
    traffic_raw, traffic_snapshot, traffic_match = _simulated_traffic(graph, TRAFFIC_EDGE, helpers)
    event, image_row, registry_row, registry, policy = _create_isolated_event(
        graph, vision["candidates"][0], snap, traffic_snapshot,
    )
    cases = {
        "baseline": _route_case(graph, event, traffic_snapshot, use_event=False, use_traffic=False),
        "construction": _route_case(graph, event, traffic_snapshot, use_event=True, use_traffic=False),
        "traffic": _route_case(graph, event, traffic_snapshot, use_event=False, use_traffic=True),
        "combined": _route_case(graph, event, traffic_snapshot, use_event=True, use_traffic=True),
    }
    checks = {
        "real_model_has_candidate": vision["candidate_count"] > 0,
        "two_clue_types_adopted": set(event["source"]["clue_kinds"].values()) == {
            "vision", "management_registry"},
        "candidate_remains_review_required": (
            vision["candidates"][0].get("review_required") is True
            and vision["candidates"][0].get("auto_publish") is False),
        "baseline_uses_construction_edge": cases["baseline"]["uses_construction_edge"],
        "construction_avoids_edge": not cases["construction"]["uses_construction_edge"],
        "combined_avoids_edge": not cases["combined"]["uses_construction_edge"],
        "traffic_loaded": cases["traffic"]["traffic_count_in_snapshot"] > 0,
        "traffic_changes_eta_not_distance": (
            cases["traffic"]["distance_m"] == cases["baseline"]["distance_m"]
            and cases["traffic"]["duration_min"] > cases["baseline"]["duration_min"]),
        "both_loaded": (cases["combined"]["traffic_count_in_snapshot"] > 0
                        and cases["combined"]["event_count_in_snapshot"] > 0),
        "conditional_policy_from_both_sources": (
            policy["decision_status"] == "conditional_policy_ready"
            and policy["source_kinds"] == ["management_registry", "vision"]),
        "unconfirmed_branch_keeps_fallback": (
            next(row for row in policy["scenario_results"] if "保底" in row["label"])["distance_m"]
            == next(row for row in policy["scenario_results"] if "需要绕行" in row["label"])["distance_m"]),
    }
    if not all(checks.values()):
        raise RuntimeError(f"Unified case check failed: {checks}")
    project = helpers._projector(graph)
    for row in cases.values():
        row["path"] = helpers._route_path(graph, {"recommended_edges": row["edges"]}, project)
    road_paths = {}
    for name, edge in (("construction", CONSTRUCTION_EDGE), ("traffic", TRAFFIC_EDGE)):
        road_paths[name] = helpers._svg_path([helpers._edge_linestring(graph, *edge)], project)
    observed = json.loads(LIVE_EVIDENCE_PATH.read_text(encoding="utf-8"))
    data = {
        "version": "multisource-unified-case-v1",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "scenario_time_local": datetime.fromtimestamp(DEPARTURE, tz=CHINA).isoformat(),
        "scope": "真实历史照片与本地模型；道路位置、时间、管理登记、审核、交通和封闭为模拟输入",
        "graph": {"node_count": len(graph), "directed_edge_count": graph.number_of_edges(),
                  "sha256": sha256(GRAPH_PATH)},
        "start": {"name": "枫园食堂附近", "node": START_NODE,
                  "xy": list(project(float(graph.nodes[START_NODE]["x"]), float(graph.nodes[START_NODE]["y"])))},
        "end": {"name": "茶港门附近", "node": END_NODE,
                "xy": list(project(float(graph.nodes[END_NODE]["x"]), float(graph.nodes[END_NODE]["y"])))},
        "photo": {"path": str(PHOTO_PATH.relative_to(ROOT)), "sha256": sha256(PHOTO_PATH),
                  "candidate_count": vision["candidate_count"],
                  "candidate": vision["candidates"][0], "model_revision": vision["model_revision"],
                  "model_sha256": vision["model_sha256"], "runtime_backend": vision["runtime_backend"],
                  "clue_id": image_row["clue_id"], "clue_kind": image_row["kind"]},
        "registry": {"record": registry, "clue_id": registry_row["clue_id"],
                     "clue_kind": registry_row["kind"]},
        "event": {"id": event["id"], "action": event.get("action"),
                  "affected_modes": event.get("affected_modes"),
                  "start_time": event.get("start_time"), "end_time": event.get("end_time"),
                  "source_kinds": event["source"]["clue_kinds"],
                  "edge": list(CONSTRUCTION_EDGE), "road_name": snap.get("road_name")},
        "traffic": {"input_origin": "synthetic Amap-shaped snapshot, not a live observation",
                    "road_name": traffic_snapshot["roads"][0]["name"], "speed_kmh": 5,
                    "edge": list(TRAFFIC_EDGE), "matched_road_count": traffic_match["matched_road_count"],
                    "matched_edge_count": traffic_match["matched_edge_count"],
                    "condition_count": len(traffic_match["conditions"]),
                    "cost_multiplier": traffic_match["conditions"][0]["cost_multiplier"],
                    "raw_simulated_provider_response": traffic_raw},
        "real_provider_probe": {"fetched_at": observed["traffic"]["fetched_at"],
                                "roads_count": observed["traffic"]["roads_count"],
                                "matched_road_count": observed["traffic"]["matched_road_count"],
                                "matched_directed_edge_count": observed["traffic"]["matched_directed_edge_count"],
                                "slowdown_conditions": observed["traffic"]["soft_slowdown_conditions_in_route_snapshot"]},
        "map": {"network_path": helpers._map_network_path(graph, project), **road_paths},
        "conditional_policy": policy, "cases": cases, "checks": checks,
        "limitations": [
            "photo geolocation, time, review, management record and closure are simulated",
            "traffic is simulated in the provider response shape; real probe is a separate historical snapshot",
            "route calculation and source adapters are project functions; the displayed agent sequence is a controlled replay",
            "duration is a route model estimate, not field travel time",
        ],
    }
    RESULT_PATH.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    render_html(data)
    return data


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reuse-vision", action="store_true", help="Reuse this directory's matching real inference result")
    parser.add_argument("--render-only", action="store_true", help="Render the saved route result without recalculating routes")
    args = parser.parse_args()
    if args.render_only:
        saved = json.loads(RESULT_PATH.read_text(encoding="utf-8"))
        render_html(saved)
        print(f"Rendered {HTML_PATH}")
        raise SystemExit(0)
    data = build(reuse_vision=args.reuse_vision)
    print(json.dumps({"checks": data["checks"], "cases": {
        name: {key: value for key, value in row.items()
               if key in {"distance_m", "duration_min", "uses_construction_edge", "uses_traffic_edge",
                          "event_count_in_snapshot", "traffic_count_in_snapshot"}}
        for name, row in data["cases"].items()
    }}, ensure_ascii=False, indent=2))
