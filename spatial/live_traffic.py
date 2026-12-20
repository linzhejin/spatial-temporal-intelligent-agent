"""Bounded provider-backed motor-traffic snapshots for campus routing.

This adapter treats Amap traffic as an observed driving-speed signal, not as a
closure or a verified campus incident. Road effects are created only when the
provider road name, geometry, and directed travel angle match the current
driving graph. Missing provider coverage never means that a road is clear.
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import os
import tempfile
import threading
import time
import unicodedata
import urllib.parse
import urllib.request
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

logger = logging.getLogger(__name__)

TRAFFIC_API = "https://restapi.amap.com/v3/traffic/status/rectangle"
SOURCE_LABEL = "高德实时交通态势"
STATUS_LABELS = {0: "未知", 1: "畅通", 2: "缓行", 3: "拥堵", 4: "严重拥堵"}
MATCH_REASON_LABELS = {
    "matched": "道路名称、几何和方向已匹配",
    "road_name_missing": "供应商未提供道路名称",
    "polyline_invalid": "供应商未提供可用道路坐标",
    "direction_missing": "供应商未提供可用方向角度",
    "angle_geometry_inconsistent": "供应商方向与道路坐标顺序不一致，未应用",
    "no_matching_edge": "未找到同时符合名称、几何和方向的道路",
    "stale_snapshot": "交通快照已过期，未用于路线",
}
_MAX_RESPONSE_BYTES = 2 * 1024 * 1024
_MATCH_DISTANCE_M = 12.0
_MATCH_EDGE_COVERAGE = 0.75
_MATCH_COMPARABLE_COVERAGE = 0.80
_MAX_DIRECTION_DELTA_DEG = 40.0
_MAX_ROUTE_PENALTY = 4.0
_thread_lock = threading.RLock()


def _utc_iso(timestamp: float) -> str:
    return datetime.fromtimestamp(timestamp, timezone.utc).isoformat(
        timespec="seconds",
    ).replace("+00:00", "Z")


def normalize_road_name(value) -> str:
    """Normalize whitespace and Unicode only; never fuzzy-match road names."""
    if not isinstance(value, str):
        return ""
    return "".join(unicodedata.normalize("NFKC", value).split())


def _status_code(value):
    if isinstance(value, bool):
        return None
    try:
        code = int(value)
    except (TypeError, ValueError):
        return None
    return code if code in STATUS_LABELS else None


def parse_polyline(value) -> list[tuple[float, float]]:
    if not isinstance(value, str) or len(value) > 200_000:
        return []
    points = []
    for token in value.split(";"):
        parts = token.split(",")
        if len(parts) != 2:
            return []
        try:
            lng, lat = float(parts[0]), float(parts[1])
        except (TypeError, ValueError):
            return []
        if not (math.isfinite(lng) and math.isfinite(lat)
                and -180 <= lng <= 180 and -90 <= lat <= 90):
            return []
        points.append((lng, lat))
        if len(points) > 5_000:
            return []
    if len(points) < 2 or len(set(points)) < 2:
        return []
    return points


def _number(value, *, minimum=0.0, maximum=None):
    if isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(number) or number < minimum:
        return None
    if maximum is not None and number > maximum:
        return None
    return number


def _normalize_provider_response(payload: dict, now: float) -> dict:
    if not isinstance(payload, dict) or str(payload.get("status")) != "1":
        raise ValueError("provider_rejected_request")
    traffic = payload.get("trafficinfo")
    if not isinstance(traffic, dict):
        raise ValueError("traffic_data_missing")

    roads = []
    raw_roads = traffic.get("roads") or []
    if not isinstance(raw_roads, list):
        raise ValueError("traffic_road_list_invalid")
    for raw in raw_roads[:2_000]:
        if not isinstance(raw, dict):
            continue
        name = " ".join(str(raw.get("name") or "").split())[:100]
        status = _status_code(raw.get("status"))
        if not name or status is None:
            continue
        angle = _number(raw.get("angle"), minimum=0, maximum=360)
        speed = _number(raw.get("speed"), minimum=0, maximum=300)
        roads.append({
            "name": name,
            "status": status,
            "direction": " ".join(str(raw.get("direction") or "").split())[:80],
            "angle": angle,
            "speed_kmh": speed,
            "polyline": raw.get("polyline") if isinstance(raw.get("polyline"), str) else "",
        })

    evaluation = traffic.get("evaluation")
    if not isinstance(evaluation, dict):
        evaluation = {}
    percentages = {}
    for field in ("expedite", "congested", "blocked", "unknown"):
        value = _number(evaluation.get(field), minimum=0, maximum=100)
        if value is not None:
            percentages[field] = value
    return {
        "fetched_at_epoch": now,
        "fetched_at": _utc_iso(now),
        "aggregate_status": _status_code(evaluation.get("status")),
        "description": " ".join(str(traffic.get("description") or "").split())[:240],
        "evaluation": percentages,
        "roads": roads,
    }


def _cache_path() -> Path:
    import config

    configured = getattr(config, "AMAP_TRAFFIC_CACHE_PATH", "")
    if configured:
        return Path(configured).expanduser().resolve()
    return Path(tempfile.gettempdir()) / "whu_campus_live_traffic_v1.json"


@contextmanager
def _cache_file_lock(path: Path):
    """Serialize cache refreshes across threads and worker processes."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with _thread_lock, open(str(path) + ".lock", "a+b") as lock_file:
        if os.name == "nt":
            import msvcrt
            lock_file.seek(0, os.SEEK_END)
            if lock_file.tell() == 0:
                lock_file.write(b"0")
                lock_file.flush()
            lock_file.seek(0)
            msvcrt.locking(lock_file.fileno(), msvcrt.LK_LOCK, 1)
        else:
            import fcntl
            fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            if os.name == "nt":
                lock_file.seek(0)
                msvcrt.locking(lock_file.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)


def _read_cache(path: Path):
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
        if (isinstance(payload, dict)
                and isinstance(payload.get("roads"), list)
                and _number(payload.get("fetched_at_epoch"), minimum=0) is not None):
            return payload
    except (OSError, ValueError, TypeError):
        return None
    return None


def _write_cache(path: Path, payload: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(
                "w", encoding="utf-8", dir=path.parent,
                prefix=path.name + ".", suffix=".tmp", delete=False) as stream:
            temporary = Path(stream.name)
            json.dump(payload, stream, ensure_ascii=False, separators=(",", ":"))
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            try:
                temporary.unlink(missing_ok=True)
            except OSError:
                pass


def _campus_rectangle() -> str:
    """Return the configured WHU bbox in Amap GCJ-02 coordinates."""
    import config
    from spatial.coord_transform import wgs84_to_gcj02

    bbox = config.WHU_BBOX
    west, south = wgs84_to_gcj02(float(bbox["west"]), float(bbox["south"]))
    east, north = wgs84_to_gcj02(float(bbox["east"]), float(bbox["north"]))
    west, east = sorted((west, east))
    south, north = sorted((south, north))
    width_m = (east - west) * 111_320.0 * math.cos(math.radians((south + north) / 2))
    height_m = (north - south) * 111_320.0
    if math.hypot(width_m, height_m) > 10_000:
        raise ValueError("campus_traffic_rectangle_exceeds_provider_limit")
    return f"{west:.6f},{south:.6f};{east:.6f},{north:.6f}"


def _request_provider(key: str) -> dict:
    import config

    params = urllib.parse.urlencode({
        "key": key,
        "rectangle": _campus_rectangle(),
        "level": 5,
        "extensions": "all",
        "output": "JSON",
    })
    request = urllib.request.Request(
        f"{TRAFFIC_API}?{params}",
        headers={"User-Agent": "WHU-Campus-Travel-Agent/1.0"},
    )
    timeout = max(1.0, min(8.0, float(config.AMAP_TRAFFIC_TIMEOUT_SECONDS)))
    with urllib.request.urlopen(request, timeout=timeout) as response:
        raw = response.read(_MAX_RESPONSE_BYTES + 1)
    if len(raw) > _MAX_RESPONSE_BYTES:
        raise ValueError("provider_response_too_large")
    payload = json.loads(raw.decode("utf-8"))
    return _normalize_provider_response(payload, time.time())


def _snapshot_view(payload: dict, *, freshness: str, age_seconds: float,
                   error_code: str | None = None) -> dict:
    result = dict(payload)
    result["roads"] = [dict(road) for road in payload.get("roads", [])]
    counts = {label: 0 for label in STATUS_LABELS.values()}
    for road in result["roads"]:
        counts[STATUS_LABELS.get(road.get("status"), "未知")] += 1
    result.update({
        "status": "ok" if freshness == "fresh" else "stale",
        "source": "amap_traffic_situation",
        "source_label": SOURCE_LABEL,
        "freshness": freshness,
        "age_seconds": max(0, int(age_seconds)),
        "roads_count": len(result["roads"]),
        "status_counts": counts,
        "coverage_note": "仅覆盖高德当前返回的道路；未返回某条路不代表该路畅通。该数据反映机动车交通，不代表步行拥堵或道路封闭。",
        "error_code": error_code,
    })
    return result


def fetch_live_traffic(*, force: bool = False) -> dict:
    """Return a bounded, process-shared traffic snapshot without leaking the key."""
    import config

    if not config.AMAP_TRAFFIC_ENABLED:
        return {"status": "disabled", "source_label": SOURCE_LABEL,
                "message": "实时交通查询未启用。"}
    key = str(config.AMAP_WEB_KEY or "").strip()
    if not key:
        return {"status": "unavailable", "source_label": SOURCE_LABEL,
                "error_code": "missing_web_service_key",
                "message": "未配置高德 Web 服务交通查询密钥。"}

    path = _cache_path()
    ttl = max(15, min(300, int(config.AMAP_TRAFFIC_CACHE_TTL_SECONDS)))
    stale_ttl = max(ttl, min(900, int(config.AMAP_TRAFFIC_STALE_MAX_SECONDS)))
    try:
        with _cache_file_lock(path):
            cached = _read_cache(path)
            now = time.time()
            age = now - float(cached["fetched_at_epoch"]) if cached else float("inf")
            if not force and cached and 0 <= age < ttl:
                return _snapshot_view(cached, freshness="fresh", age_seconds=age)
            try:
                fresh = _request_provider(key)
            except Exception as error:
                # Avoid logging exception text: URL-bearing errors can include credentials.
                logger.warning("高德实时交通查询失败 (%s)", type(error).__name__)
                if cached and 0 <= age <= stale_ttl:
                    return _snapshot_view(
                        cached, freshness="stale", age_seconds=age,
                        error_code="provider_unavailable",
                    )
                return {"status": "unavailable", "source_label": SOURCE_LABEL,
                        "error_code": "provider_unavailable",
                        "message": "高德实时交通暂时无法获取。"}
            try:
                _write_cache(path, fresh)
            except OSError as error:
                logger.warning("实时交通缓存写入失败 (%s)", type(error).__name__)
            return _snapshot_view(fresh, freshness="fresh", age_seconds=0)
    except OSError as error:
        logger.warning("实时交通缓存暂不可用 (%s)", type(error).__name__)
        return {"status": "unavailable", "source_label": SOURCE_LABEL,
                "error_code": "cache_unavailable",
                "message": "实时交通缓存暂不可用。"}


def _edge_name(data: dict) -> str:
    value = data.get("name")
    if isinstance(value, list):
        value = value[0] if value else ""
    return normalize_road_name(value)


def _metric_line(points, origin):
    from shapely.geometry import LineString

    lon0, lat0 = origin
    x_scale = 111_320.0 * math.cos(math.radians(lat0))
    coords = [((float(lng) - lon0) * x_scale,
               (float(lat) - lat0) * 111_320.0) for lng, lat in points]
    line = LineString(coords)
    if line.is_empty or line.length <= 0 or not math.isfinite(line.length):
        return None
    return line


def _angle_delta(left: float, right: float) -> float:
    return abs((left - right + 180.0) % 360.0 - 180.0)


def _edge_angle_ccw(G, u, v, origin) -> float | None:
    try:
        first, last = G.nodes[u], G.nodes[v]
        lon0, lat0 = origin
        dx = (float(last["x"]) - float(first["x"])) * 111_320.0 * math.cos(math.radians(lat0))
        dy = (float(last["y"]) - float(first["y"])) * 111_320.0
        if not math.isfinite(dx + dy) or math.hypot(dx, dy) <= 0:
            return None
        return math.degrees(math.atan2(dy, dx)) % 360.0
    except (KeyError, TypeError, ValueError, OverflowError):
        return None


def match_traffic_roads(
    graph, roads: list[dict], *, fetched_at_epoch: float | None = None,
    freshness: str = "fresh",
) -> dict:
    """Conservatively bind provider segments to directed drive edges.

    Matching requires an exact normalized road name, at least 75% coverage of
    the local edge by the provider corridor, 80% overlap of the shorter line,
    and a provider-to-edge heading difference no greater than 40 degrees.
    Published Amap documents disagree on clockwise versus counterclockwise.
    This endpoint's observed polylines agree with counterclockwise headings;
    reject the observation if its ordered geometry contradicts that reading.
    """
    from shapely import wkt
    from spatial.coord_transform import gcj02_to_wgs84
    from spatial.routing import MODE_SPEEDS_KMH

    if freshness != "fresh":
        rows = [{**road, "matched_edge_count": 0, "route_effect": None, "match_reason": "stale_snapshot"}
                for road in roads if isinstance(road, dict)]
        return {
            "roads": rows, "matched_roads": [], "conditions": [],
            "matched_road_count": 0, "matched_edge_count": 0,
            "unmatched_road_count": len(rows), "conditions_count": 0,
        }

    candidates_by_name = {}
    for u, v, key, data in graph.edges(keys=True, data=True):
        name = _edge_name(data)
        if name:
            candidates_by_name.setdefault(name, []).append((u, v, key, data))

    captured_at = float(fetched_at_epoch or time.time())
    matched_roads = []
    conditions = []
    road_results = []
    for road in roads:
        row = dict(road)
        row["matched_edge_count"] = 0
        row["route_effect"] = None
        road_name = normalize_road_name(road.get("name"))
        raw_points = parse_polyline(road.get("polyline"))
        angle = _number(road.get("angle"), minimum=0, maximum=360)
        row["match_reason"] = ("road_name_missing" if not road_name else
                               "polyline_invalid" if len(raw_points) < 2 else
                               "direction_missing" if angle is None else "no_matching_edge")
        if road_name and len(raw_points) >= 2 and angle is not None:
            points_wgs = [gcj02_to_wgs84(lng, lat) for lng, lat in raw_points]
            origin = (sum(p[0] for p in points_wgs) / len(points_wgs),
                      sum(p[1] for p in points_wgs) / len(points_wgs))
            provider_line = _metric_line(points_wgs, origin)
            directed_edges = []
            if provider_line is not None:
                first, last = provider_line.coords[0], provider_line.coords[-1]
                dx, dy = last[0] - first[0], last[1] - first[1]
                if (math.hypot(dx, dy) < 1.0
                        or _angle_delta(math.degrees(math.atan2(dy, dx)) % 360.0, angle)
                        > _MAX_DIRECTION_DELTA_DEG):
                    row["direction_check"] = "angle_geometry_inconsistent"
                    row["match_reason"] = "angle_geometry_inconsistent"
                    road_results.append(row)
                    continue
                row["direction_check"] = "consistent_with_ordered_geometry"
                provider_buffer = provider_line.buffer(_MATCH_DISTANCE_M)
                for u, v, key, data in candidates_by_name.get(road_name, []):
                    geom = data.get("geometry")
                    try:
                        local_line = wkt.loads(geom) if isinstance(geom, str) else geom
                        coords = [(float(x), float(y)) for x, y in local_line.coords]
                        candidate = _metric_line(coords, origin)
                    except (AttributeError, TypeError, ValueError):
                        try:
                            candidate = _metric_line([
                                (float(graph.nodes[u]["x"]), float(graph.nodes[u]["y"])),
                                (float(graph.nodes[v]["x"]), float(graph.nodes[v]["y"])),
                            ], origin)
                        except (KeyError, TypeError, ValueError):
                            continue
                    if candidate is None or candidate.length < 8.0:
                        continue
                    distance = candidate.distance(provider_line)
                    overlap = candidate.intersection(provider_buffer).length
                    edge_coverage = overlap / candidate.length
                    comparable_coverage = overlap / min(candidate.length, provider_line.length)
                    if (distance > _MATCH_DISTANCE_M
                            or edge_coverage < _MATCH_EDGE_COVERAGE
                            or comparable_coverage < _MATCH_COMPARABLE_COVERAGE):
                        continue
                    local_angle = _edge_angle_ccw(graph, u, v, origin)
                    if (local_angle is None
                            or _angle_delta(local_angle, angle) > _MAX_DIRECTION_DELTA_DEG):
                        continue
                    try:
                        triple = [int(u), int(v), int(key)]
                    except (TypeError, ValueError):
                        continue
                    directed_edges.append(triple)
            # Stable within the snapshot, but changes whenever provider state changes.
            directed_edges = sorted({tuple(edge) for edge in directed_edges})
            directed_edges = [list(edge) for edge in directed_edges]
            row["matched_edge_count"] = len(directed_edges)
            if directed_edges:
                row["match_reason"] = "matched"
                row["route_effect"] = "drive_slowdown" if road.get("status") in (2, 3, 4) else None
                matched_roads.append({
                    "name": str(road.get("name") or ""),
                    "status": road.get("status"),
                    "matched_edge_count": len(directed_edges),
                })
                if road.get("status") in (2, 3, 4):
                    speed = _number(road.get("speed_kmh"), minimum=0, maximum=300)
                    reference_speed = float(MODE_SPEEDS_KMH["drive"])
                    status_floor = 1.15 if road["status"] == 2 else 1.35
                    factor = (status_floor if speed is None
                              else max(status_floor, reference_speed / max(speed, 1.0)))
                    factor = round(min(_MAX_ROUTE_PENALTY, factor), 3)
                    geometry_gcj = [list(point) for point in raw_points]
                    material = json.dumps(
                        [road_name, road.get("status"), angle, directed_edges,
                         road.get("speed_kmh")], ensure_ascii=False,
                        sort_keys=True, separators=(",", ":"),
                    )
                    digest = hashlib.sha256(material.encode("utf-8")).hexdigest()[:16]
                    conditions.append({
                        "id": f"amap-traffic-{digest}",
                        "type": "event",
                        "name": f"{road.get('name')}实时缓行",
                        "created_at": captured_at,
                        "start_time": captured_at,
                        "end_time": captured_at + 120,
                        "description": (
                            f"高德交通态势为{STATUS_LABELS.get(road.get('status'), '未知')}"
                            + (f"，平均速度约 {speed:g} km/h" if speed is not None else "")
                        ),
                        "action": "slowdown",
                        "affected_modes": ["drive"],
                        "cost_multiplier": factor,
                        "direction": "provider",
                        "traffic_direction": str(road.get("direction") or "").strip()[:80],
                        "edge": {
                            "road_name": str(road.get("name") or "")[:100],
                            "geometry_gcj": geometry_gcj,
                            "directed_edges": directed_edges,
                        },
                        "source": {
                            "kind": "amap_live_traffic",
                            "source_label": SOURCE_LABEL,
                            "captured_at": captured_at,
                        },
                    })
        road_results.append(row)

    return {
        "roads": road_results,
        "matched_roads": matched_roads,
        "conditions": conditions,
        "matched_road_count": len(matched_roads),
        "matched_edge_count": sum(row["matched_edge_count"] for row in matched_roads),
        "unmatched_road_count": max(0, len(road_results) - len(matched_roads)),
        "conditions_count": len(conditions),
    }


def condition_version(conditions: list[dict]) -> str:
    """Return a stable version for the matched drive-slowdown conditions only."""
    material = []
    for condition in conditions:
        if not isinstance(condition, dict):
            continue
        edge = condition.get("edge") if isinstance(condition.get("edge"), dict) else {}
        material.append({
            "id": str(condition.get("id") or ""),
            "cost_multiplier": condition.get("cost_multiplier"),
            "directed_edges": edge.get("directed_edges") or [],
        })
    material.sort(key=lambda item: (
        item["id"], json.dumps(item, sort_keys=True, separators=(",", ":")),
    ))
    encoded = json.dumps(material, sort_keys=True, separators=(",", ":"))
    return "traffic-" + hashlib.sha256(encoded.encode("utf-8")).hexdigest()[:16]


def public_snapshot(snapshot: dict, matched: dict | None = None, *, limit: int = 20,
                    road_name: str | None = None) -> dict:
    """Return a tool-safe subset without raw geometry or provider request data."""
    match_evaluated = isinstance(matched, dict)
    matched = matched if match_evaluated else {}
    rows = matched.get("roads") if matched else snapshot.get("roads", [])
    rows = rows if isinstance(rows, list) else []
    if road_name:
        target = normalize_road_name(road_name)
        rows = [row for row in rows if normalize_road_name(row.get("name")) == target]
    rows = sorted(rows, key=lambda row: (
        -int(row.get("status", 0) or 0),
        normalize_road_name(row.get("name")),
        str(row.get("direction") or ""),
    ))
    public_roads = [{
        "name": row.get("name"),
        "status": STATUS_LABELS.get(row.get("status"), "未知"),
        "direction": row.get("direction") or "方向未提供",
        "speed_kmh": row.get("speed_kmh"),
        "matched_edge_count": int(row.get("matched_edge_count", 0) or 0),
        "route_effect": row.get("route_effect"),
        "match_reason": MATCH_REASON_LABELS.get(row.get("match_reason")),
    } for row in rows[:max(1, min(30, int(limit)))] if isinstance(row, dict)]
    result = {
        key: snapshot.get(key) for key in (
            "status", "source", "source_label", "freshness", "fetched_at",
            "age_seconds", "roads_count", "aggregate_status", "description",
            "status_counts", "coverage_note", "error_code", "message",
        ) if key in snapshot
    }
    result.update({
        "scope": "武汉大学校园及周边高德交通态势矩形查询范围",
        "roads": public_roads,
        "returned_count": len(public_roads),
        "matched_road_count": int(matched.get("matched_road_count", 0)),
        "matched_edge_count": int(matched.get("matched_edge_count", 0)),
        "unmatched_road_count": int(matched.get("unmatched_road_count", 0)),
        "matching_status": "completed" if match_evaluated else "not_evaluated",
        "route_application": (
            "仅新鲜且经名称、几何和方向三重匹配的缓行/拥堵路段影响驾车路线；"
            "不会转成封路，也不修改步行或骑行路线。"
        ),
    })
    if road_name and not public_roads:
        result["message"] = "当前供应商结果中没有找到道路名完全匹配的路段；这不代表该路畅通。"
    return result
