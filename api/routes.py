"""
珞珈智行 (WHU-Walker) — RESTful API 路由

端点:
  POST /api/parse   — 自然语言 → 结构化任务意图
  POST /api/route   — 任务意图 → 多因素路径规划
  POST /api/chat    — 一站式 NL → 解析 + 路径 + 解释
  GET  /api/pois   — POI 列表（支持 type/season 筛选）
  GET  /api/pois/<name> — 单 POI 查询
  POST /api/network/init — 触发路网加载
  GET  /api/road-conditions — 路况事件列表
  POST /api/road-conditions — 新增路况事件
  DELETE /api/road-conditions/<id> — 删除路况事件
"""
import json
import hmac
import hashlib
import logging
import math
import mimetypes
import os
import re
import secrets
import tempfile
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

import networkx as nx
import psycopg
from flask import Blueprint, request, jsonify, session, current_app, send_file
from werkzeug.utils import secure_filename

import config
from api import (
    legacy_route_endpoints,
    road_condition_creation,
    road_condition_query,
    road_condition_publish,
    road_condition_preview,
    road_condition_rebind,
    road_clue_adoption,
    route_publication,
    route_execution,
    vision_job_submission,
)
from api.agent_response_adapter import _agent_response_to_legacy
from api.condition_request import InvalidConditionAdoption, parse_condition_adoption_options
from api.route_endpoint import resolve_route_endpoint
from api.route_publication import (
    verify_direct_route_paths,
)
from api.route_response import (
    RouteResponseDependencies,
    build_route_steps,
    build_route_response_fields,
    convert_route_response_coordinates,
    prepare_route_response_parts,
)
from api.legacy_route_response import (
    LegacyRouteResponseDependencies,
    build_legacy_chat_route_response,
)
from api.vision_condition_source import (
    VisionConditionSourceDependencies,
    VisionConditionSourceError,
    VisionConditionSourceStorageUnavailable,
    resolve_vision_condition_source,
)
from api.vision_input import (
    parse_camera_pose as _parse_vision_camera_pose,
    parse_observation_regions as _parse_vision_observation_regions,
    prepare_camera_pose as _prepare_vision_camera_pose,
)
from api.vision_review import (
    build_review_evidence as _vision_review_evidence,
    iso_review_time as _iso_review_time,
    valid_review_only_candidate as _valid_review_only_candidate,
)
from api.vision_upload_storage import (
    _VISION_UPLOAD_TTL_SECONDS,
    _lock_vision_upload,
    _read_vision_upload,
    _vision_upload_session_dir,
    _vision_video_header_valid,
    _write_vision_upload,
    VisionUploadSessionError,
    append_vision_upload_chunk,
    create_vision_upload_session,
    get_vision_upload_status,
)
from api import vision_submission_policy
from api.vision_status_response import build_vision_status_payload
from api.vision_scene_resolution import (
    VisionSceneResolutionDependencies,
    resolve_reusable_vision_scene,
)
from api.vision_scene_request import (
    VisionSceneRequestDependencies,
    prepare_vision_scene_request,
)
from api.vision_resumable_upload_request import (
    ResumableVisionUploadDependencies,
    prepare_resumable_vision_upload,
)
from api.vision_scene_road_links import (
    VisionSceneRoadLinkError,
    attach_scene_road_links,
)
from api.road_condition_snap_request import (
    RoadConditionSnapRequestError,
    RoadConditionSnapRequestDependencies,
    prepare_road_condition_snap_request,
)
from api import road_condition_update, road_clue_candidate_update
from api.vision_job_submission import VideoUploadSubmissionDependencies
from api.vision_media_ingest import (
    IMAGE_EXTENSIONS as _VISION_IMAGE_EXTENSIONS,
    VIDEO_EXTENSIONS as _VISION_VIDEO_EXTENSIONS,
    store_uploaded_vision_media,
)
from agents.parser import parse_query, detect_travel_mode
from agents.planner import PlannerError
from agents.chat_context import normalize_chat_context as _normalize_chat_context
from agents import route_reuse as route_reuse_module
from agents import conditional_tokens
from agents.routing_policy import select_route_strategy
from agents.route_reuse import has_valid_reuse_certificate
from agents.route_state import (
    RouteStateVersionConflict,
    apply_change,
    build_route_state,
    current_data_version,
    current_road_condition_version,
    validate_route_state,
)
from agents.replan_request import build_replan_tool_request as _replan_tool_request
from agents.timings import normalize_timings
from agents.explainer import generate_explanation, generate_chat_response, generate_suggestions, generate_poi_guidance
from spatial.poi import get_poi, search_pois, list_all_pois, load_pois, find_poi_ambiguous, importance_score
from spatial.network import get_network, load_or_download_network, get_nearest_node, get_node_coords
from spatial.routing import (
    BudgetSearchIncomplete,
    compute_route,
    _path_length,
    TRAVEL_MODES,
    normalize_mode,
    filter_graph_for_mode,
    build_turn_by_turn,
)
from spatial.routing_index import get_routing_index
from spatial.coord_transform import gcj02_to_wgs84, wgs84_to_gcj02
from spatial.result_verifier import verify_display_geometry, verify_route_result
from spatial.amap_poi import navigation_wgs
from spatial.road_conditions import (
    list_conditions, add_condition, remove_condition, update_condition, review_condition,
    condition_publication_lock,
    route_condition_notices,
    rebind_vision_condition_edge,
    purge_revoked_conditions, snap_to_edge, nearest_edges, CONDITION_LABELS, CONDITION_EFFECTS,
    SNAP_MAX_DIST_M, TRAVEL_MODE_KEYS, CONDITION_ACTIONS, CONDITION_DIRECTIONS,
    RoadConditionBindingError, RoadConditionsUnavailableError, VisionConditionAlreadyPublishedError,
    _directional_corridor_edges,
)
from spatial import road_clues
from spatial.vision_publication import (
    job_publication_blocker,
    vision_flag_blocker,
)
from spatial.road_clues import (
    ClueExtractionError, ClueNotPublishable, ClueSourceUnavailable, ClueStoreUnavailable,
    NoticeImageUnavailable,
)
from vision.camera_profile import calibration_status as vision_calibration_status
from vision.camera_profile import resolve_profile as resolve_camera_profile
from spatial.vision_suggest import score_suggested_edges
from spatial import weather as weather_mod
from storage import vision_scene_repository

logger = logging.getLogger(__name__)

_ADMIN_IDLE_SECONDS = 30 * 60
_ADMIN_MAX_SECONDS = 8 * 60 * 60
_ADMIN_POLL_PATHS = {"/api/manager/vision-status", "/api/manager/vision-jobs"}
_ADMIN_PASSIVE_ENDPOINTS = {"api.manager_vision_media"}
_VISION_SCENE_MAX_SIGNATURE_DISTANCE = 8
_VISION_SCENE_LINKED_REGION_KINDS = {"vehicle_lane", "pedestrian", "road_surface"}


class _VisionSceneError(ValueError):
    def __init__(self, code: str, message: str, status: int = 409):
        super().__init__(message)
        self.code = code
        self.status = status


class _VisionSuggestionError(ValueError):
    def __init__(self, code: str, message: str, status: int = 409):
        super().__init__(message)
        self.code = code
        self.status = status


def _valid_scene_anchor(value) -> dict[str, float]:
    if not isinstance(value, dict):
        raise ValueError("请先标注影像所在的校园区域。")
    try:
        lng, lat = float(value.get("lng")), float(value.get("lat"))
    except (TypeError, ValueError):
        raise ValueError("影像区域坐标无效。") from None
    bbox = config.WHU_BBOX
    if not (math.isfinite(lng) and math.isfinite(lat)
            and bbox["west"] - .01 <= lng <= bbox["east"] + .01
            and bbox["south"] - .01 <= lat <= bbox["north"] + .01):
        raise ValueError("观察点需要落在武汉大学校园范围附近。")
    return {"lng": lng, "lat": lat, "crs": "GCJ02"}


def _scene_public(scene: dict) -> dict:
    return {key: value for key, value in scene.items() if key != "created_by"}


def _parse_scene_regions(value) -> list[dict]:
    regions = _parse_vision_observation_regions(value)
    try:
        source_regions = json.loads(value) if isinstance(value, str) else value
    except (TypeError, json.JSONDecodeError):
        source_regions = []
    source_by_id = {
        str(item.get("id")): item for item in source_regions
        if isinstance(item, dict)
    } if isinstance(source_regions, list) else {}
    for region in regions:
        source = source_by_id.get(region["id"], {})
        if isinstance(source.get("road_link"), dict):
            region["road_link"] = source["road_link"]
        if region["kind"] not in _VISION_SCENE_LINKED_REGION_KINDS:
            continue
        point = source.get("road_point_gcj")
        if not isinstance(point, dict):
            raise _VisionSceneError(
                "vision_scene_road_link_required",
                "机动车道、人行区域和路面分析区都要绑定对应道路。", 400,
            )
        try:
            lng, lat = float(point.get("lng")), float(point.get("lat"))
        except (TypeError, ValueError):
            raise _VisionSceneError("vision_scene_road_link_required", "观察区域道路点位无效。", 400) from None
        if not (math.isfinite(lng) and math.isfinite(lat)):
            raise _VisionSceneError("vision_scene_road_link_required", "观察区域道路点位无效。", 400)
        region["road_point_gcj"] = {"lng": lng, "lat": lat}
    return regions


def _resolve_vision_scene(scene_id: str, media_path: Path, media_kind: str, *,
                          anchor_override=None, camera_stabilized_override=None,
                          observation_regions_override=None) -> dict:
    """Load a reusable scene, verify its view signature and re-check each road link."""
    from vision.scene_signature import media_signature, signature_hamming_distance

    return resolve_reusable_vision_scene(
        scene_id,
        media_path,
        media_kind,
        anchor_override=anchor_override,
        camera_stabilized_override=camera_stabilized_override,
        observation_regions_override=observation_regions_override,
        dependencies=VisionSceneResolutionDependencies(
            database_url=current_app.config.get("DATABASE_URL"),
            initialize_database=_initialize_vision_database,
            get_scene=vision_scene_repository.get_scene,
            media_signature=media_signature,
            signature_hamming_distance=signature_hamming_distance,
            max_signature_distance=_VISION_SCENE_MAX_SIGNATURE_DISTANCE,
            valid_anchor=_valid_scene_anchor,
            parse_regions=_parse_scene_regions,
            linked_region_kinds=_VISION_SCENE_LINKED_REGION_KINDS,
            ensure_network=_ensure_network,
            snap_to_edge=snap_to_edge,
            campus_bounds=config.WHU_BBOX,
            scene_error_type=_VisionSceneError,
            logger=logger,
        ),
    )


def _initialize_vision_database(database_url: str | None) -> None:
    from storage import database

    database.initialize(database_url)


def _parse_vision_capture_time(value, *, required: bool) -> datetime | None:
    """Accept an epoch or timezone-aware ISO timestamp; persist every observation in UTC."""
    if value is None or value == "":
        if required:
            raise ValueError("请填写这段影像的实际拍摄时间。")
        return None
    timestamp = _parse_time_input(value)
    if timestamp is None or not math.isfinite(float(timestamp)):
        raise ValueError("影像拍摄时间无效。")
    return datetime.fromtimestamp(float(timestamp), tz=timezone.utc)


_VISION_CAPTURE_TIME_SOURCES = {"unknown", "manual", "dji_srt"}
_VISION_TIMEZONE_NAME = re.compile(r"^[A-Za-z0-9_+./:-]{1,64}$")


def _parse_vision_capture_provenance(source, timezone_name) -> tuple[str, str | None]:
    """Validate audit metadata without using the timezone to reinterpret the UTC instant."""
    source = str(source or "unknown").strip().lower()
    if source not in _VISION_CAPTURE_TIME_SOURCES:
        raise ValueError("影像拍摄时间来源无效。")
    timezone_name = str(timezone_name or "").strip() or None
    if timezone_name and not _VISION_TIMEZONE_NAME.fullmatch(timezone_name):
        raise ValueError("影像拍摄时间时区格式无效。")
    if source in {"manual", "dji_srt"} and not timezone_name:
        raise ValueError("请记录拍摄时间对应的设备时区。")
    return source, timezone_name


def _clear_admin_session():
    for key in ("is_admin", "admin_csrf_token", "admin_issued_at", "admin_last_active_at"):
        session.pop(key, None)

# ===== 管理员鉴权 =====
def _is_admin() -> bool:
    return _admin_identity() is not None


def _admin_identity():
    """返回管理员来源标识：'web'（网页 session）/ 'token'（保卫部系统 Token）/ None。"""
    if session.get("is_admin"):
        now = time.time()
        issued = session.get("admin_issued_at")
        last_active = session.get("admin_last_active_at")
        if (not isinstance(issued, (int, float)) or not isinstance(last_active, (int, float))
                or now < issued or now < last_active
                or now - issued > _ADMIN_MAX_SECONDS
                or now - last_active > _ADMIN_IDLE_SECONDS):
            _clear_admin_session()
        else:
            if (request.path not in _ADMIN_POLL_PATHS
                    and request.endpoint not in _ADMIN_PASSIVE_ENDPOINTS):
                session["admin_last_active_at"] = now
            return "web"
    token = request.headers.get("X-Admin-Token", "").strip()
    if not token:
        auth = request.headers.get("Authorization", "")
        if auth.startswith("Bearer "):
            token = auth[7:].strip()
    if token and config.ROAD_CONDITION_ADMIN_TOKEN:
        import hmac as _hmac
        if _hmac.compare_digest(token, config.ROAD_CONDITION_ADMIN_TOKEN):
            return "token"
    return None


def _admin_login_enabled() -> bool:
    return bool(config.ROAD_CONDITION_ADMIN_PASSWORD)


def _require_admin():
    """写操作鉴权（函数式），未登录返回 (err_response, None)；成功返回 (None, identity)。"""
    identity = _admin_identity()
    if identity is None:
        return _err("unauthorized", "需要管理员权限，请先登录", 401)
    if identity == "web" and request.method in {"POST", "PATCH", "PUT", "DELETE"}:
        expected = session.get("admin_csrf_token", "")
        provided = request.headers.get("X-CSRF-Token", "")
        if not expected or not provided or not hmac.compare_digest(expected, provided):
            return _err("csrf_failed", "管理操作校验已过期，请刷新管理页面后重试。", 403)
    return None

api_bp = Blueprint("api", __name__, url_prefix="/api")

_network_initialized = False

# 快捷模式预设（与前端 quick-chip 的 data-mode 一一对应）：
#   distance_first 最短路径 / scenery_first 风景优先 / slope_avoid 平坦优先（避开陡坡）
SHORTCUT_MODE_PRESETS = {
    "distance_first": {
        "strategy": "shortest",
        "weights": {"distance": 1.0, "slope": 0.0, "scenery": 0.0},
        "constraints": {"distance": "short", "slope": "normal", "scenery": "normal"},
    },
    "scenery_first": {
        "strategy": "scenery",
        "weights": {"distance": 0.5, "slope": 0.1, "scenery": 0.4},
        "constraints": {"distance": "medium", "slope": "normal", "scenery": "high"},
    },
    "slope_avoid": {
        "strategy": "flat",
        "weights": {"distance": 0.5, "slope": 0.4, "scenery": 0.1},
        "constraints": {"distance": "medium", "slope": "avoid", "scenery": "normal"},
    },
}


def _ok(data, status=200):
    resp = {"data": data}
    return jsonify(resp), status


def _err(code, message, status):
    return jsonify({"error": code, "message": message}), status


def _route_verification_message(report):
    issues = set(report.get("issues") or [])
    if "distance_budget_exceeded" in issues:
        return "当前路线超过你设定的距离上限，请调整上限或起终点。"
    if "duration_budget_exceeded" in issues:
        return "当前路线超过你设定的时间上限，请调整上限或起终点。"
    if "accessibility_unverified" in issues:
        return "当前道路或末端接驳缺少已核实的无障碍证据，无法保证满足要求。"
    if report.get("status") == "unknown":
        return "路线校验依据不足，请稍后重试。"
    return "路线未通过道路与通行约束校验，暂时不能可靠展示。"


def _current_data_version(G=None):
    return current_data_version(G)


def _current_road_condition_version(conditions=None):
    if conditions is None:
        conditions = list_conditions(strict=True)
    return current_road_condition_version(conditions)


# ====== WGS-84 → GCJ-02 转换（前端高德底图用 GCJ-02）======
# 后端路网/路径坐标来自 OSM(WGS-84)，直接画在高德(GCJ-02)上会偏 50-100m
def _coords_wgs_to_gcj(coords_list):
    """路径坐标点列表 [{lng, lat}, ...] 整体转换"""
    if not coords_list:
        return coords_list
    return [{"lng": round(gcj_lng, 6), "lat": round(gcj_lat, 6)}
            for c in coords_list
            for gcj_lng, gcj_lat in [wgs84_to_gcj02(c["lng"], c["lat"])]]


def _build_steps_gcj(G, route_nodes, mode, end_name="", route_edges=None):
    """生成逐步转向指令，并把动作点坐标从 WGS-84 转成 GCJ-02（前端高德底图）。

    任何异常都不应阻断路径规划主流程，失败时返回空列表（前端降级为无指令导航）。
    """
    if not route_nodes or len(route_nodes) < 2:
        return []
    try:
        steps = build_turn_by_turn(
            G, route_nodes, mode=mode, end_name=end_name or "", route_edges=route_edges,
        )
    except Exception:
        logger.warning("转向指令生成失败 mode=%s", mode, exc_info=True)
        return []
    for s in steps:
        p = s.get("point")
        if p:
            g_lng, g_lat = wgs84_to_gcj02(p["lng"], p["lat"])
            s["point"] = {"lng": round(g_lng, 6), "lat": round(g_lat, 6)}
    return steps


def _pois_wgs_to_gcj(pois_list):
    """沿途 POI 列表 [{"lng", "lat", ...}, ...] 整体转换"""
    if not pois_list:
        return pois_list
    result = []
    for p in pois_list:
        gcj_lng, gcj_lat = wgs84_to_gcj02(p.get("lng", 0), p.get("lat", 0))
        new_p = dict(p)
        new_p["lng"] = round(gcj_lng, 6)
        new_p["lat"] = round(gcj_lat, 6)
        result.append(new_p)
    return result


def _resolve_travel_mode(query=None, body_mode=None, intent_mode=None):
    """确定最终出行方式（walk/bike/drive）。

    优先级：
      1. NL 显式关键词（detect_travel_mode explicit=True）
      2. body.travel_mode（经 normalize_mode，非法值兜底为 walk）
      3. intent.mode（LLM 输出 / 多轮上下文继承）
      4. 默认 "walk"
    """
    if query:
        nl_mode, explicit = detect_travel_mode(query)
        if explicit:
            return normalize_mode(nl_mode)
    if body_mode is not None:
        return normalize_mode(body_mode)
    if intent_mode is not None:
        return normalize_mode(intent_mode)
    return "walk"


def _weights_for_destination(end_poi, mode, explicit_weights=None):
    """显式偏好优先；通勤统一默认值，不根据目的地是否为景点改变权重。"""
    if explicit_weights is not None:
        return explicit_weights
    mode = normalize_mode(mode)
    return {"distance": 1.0, "slope": 0.0, "scenery": 0.0}


def _mode_filtered_graph(G, mode):
    """按出行方式过滤路网，返回 (G_mode, status, penalty_map)。

    起终点 snap 用 G_mode（驾车时吸附到最近车行节点）；路径坐标展开/POI 沿途
    检索仍用原图 G（副本节点 id 与 geometry 与原图一致）。
    """
    return filter_graph_for_mode(G, mode)


def _apply_coord_override(intent, coord_start, coord_end):
    """把前端 GPS 定位坐标（WGS-84）覆盖到解析意图的起/终点。

    触发场景：用户说「从我这到樱顶」「到我这来」等，浏览器定位在前端完成，
    以 coord_start/coord_end 随请求上送，坐标即 WGS-84，与路网同源、无需转换。
    仅接受数值合法的坐标；静默忽略非法值（不影响其余解析结果）。
    """
    from agents.parser import PoiRef

    for role, coord in (("start", coord_start), ("end", coord_end)):
        if not isinstance(coord, dict):
            continue
        try:
            lng = float(coord.get("lng"))
            lat = float(coord.get("lat"))
        except (TypeError, ValueError):
            continue
        if not (-180.0 <= lng <= 180.0 and -90.0 <= lat <= 90.0):
            continue
        label = str(coord.get("name") or "我的位置")[:20]
        setattr(intent, role, PoiRef(
            type="coord",
            name=label,
            coordinates={"lng": round(lng, 6), "lat": round(lat, 6)},
        ))


def _endpoint_to_wgs(ref, fallback_poi, mode='walk'):
    """把 PoiRef 解析为 (lon_wgs, lat_wgs) 供 nearest_node 使用。

    - type="coord"：坐标本身即 WGS-84（GPS 定位），直接使用；
    - type="poi"（默认）：POI 存 GCJ-02，需转 WGS-84。
    """
    if isinstance(ref, dict) and ref.get("type") == "coord" and ref.get("coordinates"):
        c = ref["coordinates"]
        return float(c["lng"]), float(c["lat"])
    return navigation_wgs(fallback_poi, mode)


def _haversine(lat1, lon1, lat2, lon2):
    R = 6371000
    dlat = math.radians(lat2 - lat1)
    dlon = math.radians(lon2 - lon1)
    a = math.sin(dlat / 2) ** 2 + math.cos(math.radians(lat1)) * math.cos(math.radians(lat2)) * math.sin(dlon / 2) ** 2
    c = 2 * math.atan2(math.sqrt(a), math.sqrt(1 - a))
    return R * c


_MAX_ROUTE_ENDPOINT_SNAP_M = 80.0


def _route_endpoint_access(G_mode, node, lng_wgs, lat_wgs, label):
    node_lng, node_lat = get_node_coords(G_mode, node)
    distance = _haversine(lat_wgs, lng_wgs, node_lat, node_lng)
    if not math.isfinite(distance) or distance > _MAX_ROUTE_ENDPOINT_SNAP_M:
        return None, _err(
            "endpoint_too_far_from_network",
            f"{label}距可规划道路约 {round(distance) if math.isfinite(distance) else '未知'} 米，末端接驳无法可靠确认。请在地图上选择附近道路或校门。",
            422,
        )
    return {
        "snap_distance_m": round(distance, 1),
        "status": "unverified_long_connector" if distance > 60.0
                  else "unverified_nearby_network_node",
        "access_link_verified": False,
        "access_link_basis": "straight_line_to_nearest_routable_network_node",
        "note": "末端直线接驳未核实是否存在实际通行连接。",
    }, None


def _node_to_coord(G, node_id):
    lng, lat = get_node_coords(G, node_id)
    return {"node_id": int(node_id), "lng": round(lng, 6), "lat": round(lat, 6)}


def _parse_linestring(wkt):
    """解析 WKT LINESTRING 字符串为 [(lng, lat), ...] 坐标点列表。

    路网边的 geometry 以 WKT 字符串形式存储（如 "LINESTRING (114.36 30.53, ...)"），
    坐标顺序为 lng lat（经度 纬度）。解析失败返回 None。
    """
    if not wkt or not isinstance(wkt, str):
        return None
    m = re.match(r"LINESTRING\s*\((.*)\)", wkt.strip(), re.IGNORECASE | re.DOTALL)
    if not m:
        return None
    pts = []
    for pair in m.group(1).split(","):
        parts = pair.strip().split()
        if len(parts) >= 2:
            try:
                pts.append((float(parts[0]), float(parts[1])))
            except ValueError:
                continue
    return pts if pts else None


def _path_to_coords(G, route_nodes, route_edges=None):
    """把路径节点序列展开为密集坐标序列（含边的 geometry 中间点）。

    路网下载时用了 simplify=True，节点只保留交叉路口，弯曲道路的中间点
    保存在边的 geometry 属性里。若只返回节点坐标，前端用直线连接会丢失弯道
    细节（"曲线变直线"）。这里沿路径逐边展开 geometry 中间点，让渲染贴合道路。

    Args:
        G: 路网图
        route_nodes: [node_id, ...] 路径节点序列

    Returns:
        [{"lng": float, "lat": float}, ...] 密集坐标序列（不含 node_id，前端只画线）
    """
    if not route_nodes:
        return []

    coords = []
    for i in range(len(route_nodes) - 1):
        u, v = route_nodes[i], route_nodes[i + 1]
        edge_data = G.get_edge_data(u, v)
        if not edge_data:
            continue

        data = (edge_data[route_edges[i][2]] if route_edges is not None
                else min(edge_data.values(), key=lambda d: d.get("length", float("inf"))))

        # 添加当前边起点（首段才加；后续段的起点已由上一段终点覆盖）
        if not coords:
            ulng, ulat = get_node_coords(G, u)
            coords.append({"lng": round(ulng, 6), "lat": round(ulat, 6)})

        geom = data.get("geometry")
        pts = _parse_linestring(geom) if geom else None
        if pts and len(pts) >= 2:
            ulng, ulat = get_node_coords(G, u)
            if (pts[0][0] - ulng) ** 2 + (pts[0][1] - ulat) ** 2 > (pts[-1][0] - ulng) ** 2 + (pts[-1][1] - ulat) ** 2:
                pts.reverse()
            # geometry 首尾点即 u/v，跳过首点，追加中间点与终点
            for lng, lat in pts[1:]:
                coords.append({"lng": round(lng, 6), "lat": round(lat, 6)})
        else:
            # 无 geometry（直线边）→ 直接用终点 v
            vlng, vlat = get_node_coords(G, v)
            coords.append({"lng": round(vlng, 6), "lat": round(vlat, 6)})

    return coords


def _compute_route_costs(G, route_nodes, weights, max_len=0.0, route_edges=None):
    if len(route_nodes) < 2:
        return {"distance": 0.0, "slope": 0.0, "scenery": 0.0}

    if max_len == 0:
        for u, v, data in G.edges(data=True):
            length = data.get("length", 0)
            if length > max_len:
                max_len = length

    if max_len == 0:
        max_len = 1.0

    d_cost = 0.0
    s_cost = 0.0
    v_cost = 0.0

    for i in range(len(route_nodes) - 1):
        u, v = route_nodes[i], route_nodes[i + 1]
        edge_data = G.get_edge_data(u, v)
        if not edge_data:
            continue

        data = (edge_data[route_edges[i][2]] if route_edges is not None
                else min(edge_data.values(), key=lambda d: d.get("length", float("inf"))))
        length = data.get("length", 0)
        norm_length = length / max_len

        slope = float(data.get("slope_level", 3)) / 5.0
        scenery = float(data.get("scenery_level", 3)) / 5.0

        d_cost += weights["distance"] * norm_length
        s_cost += weights["slope"] * slope
        v_cost += weights["scenery"] * (1.0 - scenery)

    return {
        "distance": round(d_cost, 4),
        "slope": round(s_cost, 4),
        "scenery": round(v_cost, 4),
    }


def _find_pois_along_route(G, route_nodes, threshold_m=100.0, limit=8, min_importance=8.0):
    all_pois = load_pois()
    route_coords = []
    for nid in route_nodes:
        try:
            lng, lat = get_node_coords(G, nid)
            route_coords.append((lng, lat))
        except Exception:
            continue

    if not route_coords:
        return []

    along = []
    for poi in all_pois:
        coords = poi.get("coordinates", {})
        poi_lat = coords.get("lat", 0)
        poi_lng = coords.get("lng", 0)

        # GCJ-02 → WGS-84：POI 坐标转成 WGS-84 后与路网节点（WGS-84）比较距离
        poi_lng_wgs, poi_lat_wgs = gcj02_to_wgs84(poi_lng, poi_lat)

        min_dist = float("inf")
        for rlng, rlat in route_coords:
            dist = _haversine(poi_lat_wgs, poi_lng_wgs, rlat, rlng)
            if dist < min_dist:
                min_dist = dist

        if min_dist <= threshold_m:
            from spatial.poi import _flatten_poi
            imp = importance_score(poi)
            if imp < min_importance:
                continue  # 不重要的点（如普通宿舍）不标
            flat = _flatten_poi(poi)
            flat["distance_to_route_m"] = round(min_dist, 1)
            flat["importance"] = round(imp, 2)
            along.append(flat)

    # 按重要度降序（搜索频率 + 景观分 + 类型加权），只返回最重要的前 limit 个
    along.sort(key=lambda p: (-p["importance"], p["distance_to_route_m"]))
    return along[:limit]


def _route_response_dependencies() -> RouteResponseDependencies:
    """Bind response assembly to current helpers and their test substitutions."""
    return RouteResponseDependencies(
        path_to_coords=_path_to_coords,
        compute_route_costs=_compute_route_costs,
        find_pois_along_route=_find_pois_along_route,
        coords_to_gcj=_coords_wgs_to_gcj,
        build_steps_gcj=_build_steps_gcj,
    )


def _route_computation_dependencies() -> route_execution.RouteComputationDependencies:
    """Bind route search to the current module's helpers and test substitutions."""
    return route_execution.RouteComputationDependencies(
        compute_route=compute_route,
        budget_search_incomplete_error=BudgetSearchIncomplete,
        road_conditions_unavailable_error=RoadConditionsUnavailableError,
        make_error=_err,
        logger=logger,
    )


def _ensure_network():
    global _network_initialized
    G = get_network()
    if G is not None:
        return G, None

    try:
        G = load_or_download_network()
        _network_initialized = True
        return G, None
    except RuntimeError as e:
        return None, _err("network_load_failed", f"路网加载失败: {e}", 500)


def _weather_snapshot():
    """冻结高德和可选天气模型的来源快照与路线影响。"""
    try:
        return weather_mod.fetch_weather_snapshot()
    except Exception as e:
        logger.warning("天气快照获取失败: %s", e)
        return None


def _weather_public(snap):
    """将天气快照转为前端可用的精简结构（无数据返回 None）。"""
    if not snap:
        return None
    live, impact = snap["live"], snap["impact"]
    return {
        "weather": live.get("weather", ""),
        "temperature": live.get("temperature"),
        "windpower": live.get("windpower", ""),
        "slippery": impact["slippery"],
        "hot": impact["hot"],
        "low_visibility": impact["low_visibility"],
        "label": impact["label"],
        "advice": impact["advice"],
        "providers": snap.get("providers", {}),
        "route_impact": snap.get("route_impact", {}),
        "attribution": snap.get("attribution", []),
    }


def _persist_agent_provenance(resp: dict) -> None:
    """把 Agent 响应里的 PROV 记录落盘并从响应中剥离（不外露给普通用户）。"""
    if not isinstance(resp, dict):
        return
    record = resp.pop("provenance", None)
    if not isinstance(record, dict):
        return
    try:
        from agents import provenance as provenance_mod
        provenance_mod.persist(record)
    except Exception:
        # 溯源是旁路观测，绝不影响主链路响应
        logger.warning("溯源记录持久化失败（忽略）", exc_info=True)



@api_bp.route("/weather", methods=["GET"])
def weather():
    """GET /api/weather — 当前武汉实时天气及对步行/骑行的路况影响"""
    snap = _weather_snapshot()
    if not snap:
        return _err("weather_unavailable", "天气暂时获取不到", 503)
    return _ok({
        "weather": snap["live"]["weather"],
        "temperature": snap["live"]["temperature"],
        "humidity": snap["live"]["humidity"],
        "winddirection": snap["live"]["winddirection"],
        "windpower": snap["live"]["windpower"],
        "reporttime": snap["live"]["reporttime"],
        "slippery": snap["impact"]["slippery"],
        "hot": snap["impact"]["hot"],
        "low_visibility": snap["impact"]["low_visibility"],
        "label": snap["impact"]["label"],
        "advice": snap["impact"]["advice"],
        "providers": snap.get("providers", {}),
        "route_impact": snap.get("route_impact", {}),
        "attribution": snap.get("attribution", []),
    })


# ===== 管理员鉴权接口 =====
@api_bp.route("/admin/status", methods=["GET"])
def admin_status():
    """GET /api/admin/status — 是否已登录管理员"""
    identity = _admin_identity()
    return _ok({
        "is_admin": identity is not None,
        "login_enabled": _admin_login_enabled(),
        "csrf_token": session.get("admin_csrf_token") if identity == "web" else None,
    })


@api_bp.route("/admin/login", methods=["POST"])
def admin_login():
    """POST /api/admin/login — 管理员登录 {password}"""
    if not _admin_login_enabled():
        return _err("admin_disabled", "管理员功能未配置", 403)
    body = request.get_json(silent=True) or {}
    password = str(body.get("password", "")).strip()
    if hmac.compare_digest(password, config.ROAD_CONDITION_ADMIN_PASSWORD):
        _clear_admin_session()
        session["is_admin"] = True
        session["admin_csrf_token"] = secrets.token_urlsafe(32)
        session["admin_issued_at"] = time.time()
        session["admin_last_active_at"] = session["admin_issued_at"]
        session.permanent = True
        return _ok({"is_admin": True, "csrf_token": session["admin_csrf_token"]})
    return _err("invalid_password", "密码错误", 401)


@api_bp.route("/agent/provenance/<run_id>", methods=["GET"])
def agent_provenance(run_id):
    """GET /api/agent/provenance/<run_id> — 读取一次 Agent run 的溯源记录。

    只读端点：沿用管理端双通道鉴权（网页 session / 系统对接 Token），
    不要求写操作的 CSRF。普通用户响应体不包含 run_id，因此无法由此越权读取。
    """
    if _admin_identity() is None:
        return _err("unauthorized", "需要管理员权限，请先登录", 401)
    from agents import provenance as provenance_mod
    record = provenance_mod.load(str(run_id or "").strip())
    if record is None:
        return _err("not_found", "没有找到该次执行的溯源记录", 404)
    return _ok(record)


@api_bp.route("/admin/logout", methods=["POST"])
def admin_logout():
    """POST /api/admin/logout — 退出管理员登录"""
    _clear_admin_session()
    return _ok({"is_admin": False})


@api_bp.route("/parse", methods=["POST"])
def parse():
    """POST /api/parse — 自然语言 → 任务意图

    入参 (二选一):
      1) NL 模式:  {"query": "...", "input_method": "nl"}
      2) 快捷按钮: {"start": {...}, "end": {...}, "mode": "...", "input_method": "shortcut"}

    出参:
      {task_type, start, end, constraints, weights, input_method, ambiguity}
    """
    body = request.get_json(silent=True)
    if body is None:
        return _err("invalid_json", "请求体必须为合法 JSON", 400)

    query = body.get("query")
    input_method = body.get("input_method", "nl")

    if input_method == "nl":
        if not query or not isinstance(query, str):
            return _err("missing_query", "NL 模式下 query 字段必填且为字符串", 400)
        if len(query) > 500:
            return _err("invalid_message", "query 不能超过 500 个字符。", 400)
    elif input_method == "shortcut":
        start = body.get("start")
        end = body.get("end")
        mode = body.get("mode", "")
        if not start or not end:
            return _err("missing_endpoints", "快捷模式下 start 和 end 字段必填", 400)

        # 快捷按钮模式 → 直接构建结构化意图，不调 LLM（DEC-011 权重映射）
        preset = SHORTCUT_MODE_PRESETS.get(mode, SHORTCUT_MODE_PRESETS["distance_first"])

        return _ok({
            "task_type": "path_planning",
            "start": start,
            "end": end,
            "constraints": preset["constraints"],
            "weights": preset["weights"],
            "strategy_hint": preset["strategy"],
            # 出行方式：快捷按钮链路携带 travel_mode（步行/骑行/驾车），非法值兜底 walk
            "mode": normalize_mode(body.get("travel_mode")),
            "input_method": "shortcut",
            "ambiguity": None,
            "weight_source": "shortcut",
        })
    else:
        return _err("invalid_input_method", "input_method 必须为 'nl' 或 'shortcut'", 400)

    try:
        intent = parse_query(query)
        intent_data = intent.model_dump() if hasattr(intent, "model_dump") else intent.dict()
        return _ok(intent_data)
    except ValueError as e:
        return _err("parse_validation_error", str(e), 400)
    except Exception as e:
        logger.exception("NL 解析失败")
        return _err("parse_failed", f"NL 解析失败: {e}", 500)


@api_bp.route("/route", methods=["POST"])
def route():
    """POST /api/route — 任务意图 → 多因素路径规划

    入参:
      {
        "task_type": "path_planning",
        "start": {"name": "...", "type": "poi"},
        "end": {"name": "...", "type": "poi"},
        "constraints": {"distance": "...", "slope": "...", "scenery": "..."},
        "weights": {"distance": 0.5, "slope": 0.2, "scenery": 0.3} | null
      }

    出参:
      {
        recommended: [{node_id, lng, lat}, ...],
        shortest: [{node_id, lng, lat}, ...],
        costs: {distance, slope, scenery},
        pois: [...],
        filter_status: str,
        overlap_rate: float,
        recommended_length_m: float,
        shortest_length_m: float,
        length_capped: bool,
        degraded: bool,
        explanation: str
      }
    """
    body = request.get_json(silent=True)
    if body is None:
        return _err("invalid_json", "请求体必须为合法 JSON", 400)

    start = body.get("start")
    end = body.get("end")
    if not start or not end:
        return _err("missing_endpoints", "start 和 end 字段必填", 400)

    request_started = time.perf_counter()
    G, err = _ensure_network()
    if err:
        return err

    # 出行方式：优先 body.travel_mode；兼容 /api/parse 返回体里的 mode 字段
    # （注意与快捷预设 distance_first 等区分：只有值在 TRAVEL_MODES 内才采纳）
    body_mode = body.get("travel_mode")
    if body_mode is None and body.get("mode") in TRAVEL_MODES:
        body_mode = body.get("mode")
    final_mode = _resolve_travel_mode(query=None, body_mode=body_mode, intent_mode=None)

    # 按出行方式过滤路网：snap 用过滤后的图（驾车吸附到最近车行节点）；
    # 坐标展开/沿途 POI 仍用原图 G（副本节点 id 与 geometry 一致）
    G_mode, _mode_status, _mode_penalty = _mode_filtered_graph(G, final_mode)
    api_graph_prepare_ms = (time.perf_counter() - request_started) * 1000
    endpoint_access = {}

    def _record_endpoint_access(label, display_name, node, lng_wgs, lat_wgs):
        evidence, error_response = _route_endpoint_access(
            G_mode, node, lng_wgs, lat_wgs, f"{label}「{display_name}」",
        )
        if error_response:
            return error_response
        evidence["name"] = display_name
        endpoint_access[label] = evidence
        return None

    poi_started = time.perf_counter()
    endpoint_resolver_args = {
        "graph": G_mode,
        "travel_mode": final_mode,
        "get_poi": get_poi,
        "navigation_wgs": navigation_wgs,
        "get_nearest_node": get_nearest_node,
        "record_access": _record_endpoint_access,
        "make_error": _err,
    }
    start_node, start_name, start_poi, start_err = resolve_route_endpoint(
        start, "起点", **endpoint_resolver_args,
    )
    if start_err:
        return start_err
    end_node, end_name, end_poi, end_err = resolve_route_endpoint(
        end, "终点", **endpoint_resolver_args,
    )
    if end_err:
        return end_err
    poi_resolution_ms = (time.perf_counter() - poi_started) * 1000

    # 起终点同名 POI 才拦截（坐标端点可能恰好重合，交给 compute_route 处理）
    if start_poi and end_poi and start_poi["name"] == end_poi["name"]:
        return _err("same_poi", "起点和终点相同，请选择不同的地点", 400)

    constraints = body.get("constraints", {})
    # 路线策略由统一策略中心决定，解析层和终点类型不再自行发明数值权重。
    raw_weights = body.get("weights")
    explicit_strategy = body.get("strategy") or body.get("strategy_hint")
    if explicit_strategy is None and raw_weights is not None:
        explicit_strategy = "custom"
    decision = select_route_strategy(
        query=body.get("query", ""),
        end_poi=end_poi,
        explicit_strategy=explicit_strategy,
        strategy_source=body.get("strategy_source", "explicit_nl"),
        custom_weights=raw_weights,
    )
    try:
        route_conditions = list_conditions(strict=True)
    except RoadConditionsUnavailableError:
        logger.exception("路况快照不可用，拒绝生成无法核验封路状态的路线")
        return _err("road_conditions_unavailable", "当前路况无法确认，暂时不能可靠规划路线", 503)

    # 实时天气：雨雪天自动避陡坡、高温倾向树荫（失败不影响规划）
    weather_snap = _weather_snapshot()
    weather_info = weather_snap["live"] if weather_snap else None

    # Audit exact directed edges before response geometry is expanded.
    execution = route_execution.execute_verified_route(
        G,
        query=body.get("query", ""),
        start=start,
        end=end,
        start_node=start_node,
        end_node=end_node,
        constraints=constraints,
        travel_mode=final_mode,
        decision=decision,
        road_conditions=route_conditions,
        weather_info=weather_info,
        dependencies=route_execution.RouteExecutionDependencies(
            computation=_route_computation_dependencies(),
            build_route_state=build_route_state,
            current_data_version=_current_data_version,
            current_road_condition_version=_current_road_condition_version,
            verify_direct_route_paths=verify_direct_route_paths,
            verify_route_result=verify_route_result,
            route_verification_message=_route_verification_message,
            make_verification_response=lambda payload: (jsonify(payload), 503),
        ),
    )
    if execution.response is not None:
        return execution.response
    route_result = execution.route_result
    route_state = execution.route_state
    route_verification = execution.route_verification

    response_started = time.perf_counter()
    publication = route_publication.build_verified_route_publication(
        G,
        route_result,
        route_state,
        route_verification,
        route_conditions,
        travel_mode=final_mode,
        end_name=end_name,
        weather_snapshot=weather_snap,
        endpoint_access=endpoint_access,
        strategy=decision.as_dict(),
        response_started=response_started,
        api_graph_prepare_ms=api_graph_prepare_ms,
        poi_resolution_ms=poi_resolution_ms,
        dependencies=route_publication.RoutePublicationDependencies(
            response_dependencies=_route_response_dependencies(),
            verify_display_geometry=verify_display_geometry,
            prepare_response_parts=prepare_route_response_parts,
            convert_response_coordinates=convert_route_response_coordinates,
            build_route_steps=build_route_steps,
            build_response_fields=build_route_response_fields,
            weather_public=_weather_public,
            current_condition_version=_current_road_condition_version,
            route_condition_notices=route_condition_notices,
            get_routing_index=get_routing_index,
            issue_reuse_certificate=route_reuse_module.issue_shortest_path_reuse_certificate,
            authenticated_proof_identity=route_reuse_module.authenticated_proof_identity,
            normalize_timings=normalize_timings,
            max_snap_m=_MAX_ROUTE_ENDPOINT_SNAP_M,
        ),
    )
    if publication.error_payload is not None:
        return jsonify(publication.error_payload), publication.error_status
    return _ok(publication.response)


def _replan_result_matches_request(requested, payload):
    """Keep the tool's audited state only when it fulfills the requested task."""
    if not isinstance(payload, dict):
        return False
    verification = payload.get("route_verification")
    if not isinstance(verification, dict) or verification.get("status") != "pass":
        return False
    if requested["route_kind"] == "itinerary" and (
        not isinstance(verification.get("itinerary_budget"), dict)
        or verification["itinerary_budget"].get("status") != "pass"
    ):
        return False
    try:
        actual = validate_route_state(payload.get("route_state"))
    except (TypeError, ValueError):
        return False
    for field in (
        "route_kind", "original_query", "start", "travel_mode",
        "hard_constraints", "strategy", "data_version", "road_condition_version",
    ):
        if actual[field] != requested[field]:
            return False
    if requested["route_kind"] == "tour":
        old_tour = requested["tour"]
        new_tour = actual["tour"]
        if (new_tour.get("theme") != old_tour.get("theme")
                or new_tour.get("loop") != old_tour.get("loop")):
            return False
        old_names = sorted(p.get("name") for p in old_tour.get("pois", []))
        new_names = sorted(p.get("name") for p in new_tour.get("pois", []))
        if old_names != new_names:
            return False
    else:
        if actual["end"] != requested["end"]:
            return False
        if actual["via"] != requested["via"]:
            return False
        if actual["legs"] != requested["legs"]:
            return False
        if requested["route_kind"] == "itinerary" and actual["itinerary"] != requested["itinerary"]:
            return False
    displayed_mode = payload.get("mode")
    if requested["route_kind"] == "tour":
        displayed_mode = (payload.get("tour") or {}).get("mode")
    if displayed_mode is not None and displayed_mode != actual["travel_mode"]:
        return False
    return True


@api_bp.route("/route/replan", methods=["POST"])
def replan_route():
    """Recompute a route-state change without invoking the LLM."""
    body = request.get_json(silent=True) or {}
    planning_now = time.time()
    conditional_branch = body.get("conditional_branch")
    branch_identity = None
    branch_token_payload = None
    try:
        prior = validate_route_state(body.get("route_state"))
        current_data_version = _current_data_version()
        if prior.get("data_version") != current_data_version:
            raise RouteStateVersionConflict(
                "路线数据已更新，请按当前地点重新规划"
            )
        if conditional_branch is not None:
            if (not isinstance(conditional_branch, dict)
                    or set(conditional_branch) != {"outcome", "base_route_id", "token"}):
                return _err("invalid_conditional_branch", "条件路线分支凭据无效。", 400)
            branch_identity = route_reuse_module.authenticated_proof_identity()
            branch_token_payload = conditional_tokens.verify_branch_token(
                conditional_branch.get("token"),
                prior,
                conditional_branch.get("outcome"),
                conditional_branch.get("base_route_id"),
                proof_identity=branch_identity,
            )
            if branch_token_payload is None:
                return _err(
                    "conditional_branch_invalid",
                    "条件路线凭据无效、过期或不属于当前会话；继续沿保底路线。",
                    409,
                )
            change = body.get("change")
            if (prior.get("route_kind") != "direct"
                    or not isinstance(change, dict)
                    or set(change) != {"navigation_progress"}):
                return _err(
                    "invalid_conditional_branch_change",
                    "条件分支只允许从当前定位重算同一条直达行程。",
                    400,
                )
        requested = apply_change(prior, body.get("change"))
        if conditional_branch is not None and any(
            requested.get(field) != prior.get(field)
            for field in (
                "route_kind", "original_query", "end", "via", "itinerary", "tour",
                "legs", "travel_mode", "hard_constraints", "strategy", "data_version",
            )
        ):
            return _err(
                "invalid_conditional_branch_change",
                "条件分支不能更改目的地、方式、策略或已签发的硬约束。",
                400,
            )
        if requested["route_kind"] == "itinerary":
            itinerary = requested["itinerary"]
            if itinerary.get("deadline_epoch") is None:
                # Older saved routes predate absolute deadline state. Preserve
                # their historical behavior by treating the stored budget as
                # remaining time once, then persist that deadline on success.
                itinerary["deadline_epoch"] = (
                    planning_now + itinerary["time_budget_min"] * 60.0
                )
        prior_strategy = requested["strategy"]
        decision = select_route_strategy(
            query=requested["original_query"],
            explicit_strategy=prior_strategy["name"],
            strategy_source=prior_strategy.get("source", "button"),
            custom_weights=prior_strategy.get("weights"),
        )
        requested["strategy"] = decision.as_dict()
        route_conditions = list_conditions(strict=True)
        requested["road_condition_version"] = _current_road_condition_version(route_conditions)
        if conditional_branch is not None:
            if prior.get("road_condition_version") != requested["road_condition_version"]:
                raise RouteStateVersionConflict(
                    "道路事件版本已更新，条件分支已失效；请使用最新证据重新规划。"
                )
    except RouteStateVersionConflict as exc:
        return _err("route_state_version_conflict", str(exc), 409)
    except RoadConditionsUnavailableError:
        logger.exception("路况快照不可用，拒绝重新规划")
        return _err("road_conditions_unavailable", "当前路况无法确认，暂时不能可靠重新规划路线", 503)
    except road_clues.ClueStoreUnavailable:
        logger.exception("待核线索存储不可用，拒绝执行旧条件分支")
        return _err(
            "conditional_branch_evidence_unavailable",
            "待核线索当前无法读取，保留现有路线；请恢复查询后重新规划。",
            503,
        )
    except RuntimeError:
        if conditional_branch is not None:
            logger.exception("条件路线一次性凭据无法持久化")
            return _err("conditional_branch_storage_unavailable", "无法安全登记本次条件路线选择，继续沿保底路线。", 503)
        raise
    except ValueError as exc:
        return _err("invalid_route_state", str(exc), 400)

    from agents.tools import execute_tool

    tool_name, args = _replan_tool_request(requested)
    tool_context = {
        "query": requested["original_query"], "replan": True,
        "_route_plan_now_epoch": planning_now,
        "_route_conditions_snapshot": route_conditions,
        "_route_proof_identity": branch_identity or route_reuse_module.authenticated_proof_identity(),
    }
    if (
        body.get("change") == {"refresh_road_conditions": True}
        and prior["route_kind"] == "direct"
        and prior["strategy"]["name"] == "shortest"
        and has_valid_reuse_certificate(prior)
        and tool_context["_route_proof_identity"] is not None
    ):
        tool_context["_reuse_route_state"] = prior
        tool_context["_reuse_expected_state"] = requested

    result, artifact = execute_tool(
        tool_name,
        args,
        tool_context,
    )
    if not isinstance(result, dict):
        return _err("route_verification_failed", "重算工具未返回可核对的路线结果。", 503)
    if result.get("error"):
        status = 503 if result["error"] == "road_conditions_unavailable" else 404
        return _err(result["error"], result.get("message", "路线重新规划失败"), status)
    if requested["route_kind"] == "itinerary" and result.get("status") != "feasible":
        if result.get("status") == "over_budget":
            if result.get("deadline_expired"):
                return _err(
                    "itinerary_deadline_expired",
                    "原行程截止时间已过；系统没有重置时间预算。请确认新的出发时间或截止时间后重新规划。",
                    422,
                )
            return _err(
                "itinerary_over_budget",
                f"当前路线预计超出行程预算 {result.get('over_by_min', 0)} 分钟，请增加时间或减少途经点。",
                422,
            )
        return _err(
            "itinerary_validation_failed",
            "重算后的路线缺少有效的时间预算校验，未返回路线。",
            503,
        )
    payload = artifact.get("route") if isinstance(artifact, dict) else None
    if not _replan_result_matches_request(requested, payload):
        return _err("route_verification_failed", "重算路线与原任务、路况或核验记录不一致，未替换当前路线。", 503)
    try:
        latest_data_version = _current_data_version()
        latest_event_version = _current_road_condition_version(list_conditions(strict=True))
    except RoadConditionsUnavailableError:
        logger.exception("重规划完成后无法复核路况快照")
        return _err("road_conditions_unavailable", "当前路况无法确认，未替换原路线，请稍后重试。", 503)
    if (latest_data_version != requested["data_version"]
            or latest_event_version != requested["road_condition_version"]):
        return _err("route_state_version_conflict", "规划期间路网或路况发生变化，请重新更新路线。", 409)
    payload["timings_ms"] = normalize_timings(payload.get("timings_ms"), agent=0.0)
    if conditional_branch is not None:
        try:
            # Validate at the acceptance point, after route calculation has
            # succeeded. Failed route calculations therefore do not burn the
            # one-use token. Lock order matches clue adoption and event deletion:
            # clue store first, then road-condition store. Cooperating writers
            # cannot change either bound evidence or event versions between the
            # final check and one-use token consumption.
            with road_clues.clue_store_lock(), condition_publication_lock():
                now_epoch = time.time()
                for binding in branch_token_payload["evidence_bindings"]:
                    clue = road_clues.get_clue(binding["clue_id"])
                    current_binding = (
                        road_clues.execution_binding(clue) if clue is not None else None
                    )
                    if (current_binding != binding
                            or (binding["valid_from_epoch"] is not None
                                and now_epoch < binding["valid_from_epoch"])
                            or (binding["valid_to_epoch"] is not None
                                and now_epoch >= binding["valid_to_epoch"])):
                        return _err(
                            "conditional_branch_evidence_stale",
                            "待核线索已更新、撤销或超出有效时段；保留当前路线，请重新查证并规划。",
                            409,
                        )
                final_conditions = list_conditions(strict=True)
                final_event_version = _current_road_condition_version(final_conditions)
                if final_event_version != requested["road_condition_version"]:
                    return _err(
                        "route_state_version_conflict",
                        "规划期间道路事件已更新，条件分支未切换；请按当前状态重新规划。",
                        409,
                    )
                final_data_version = _current_data_version()
                if final_data_version != requested["data_version"]:
                    return _err(
                        "route_state_version_conflict",
                        "规划期间路网已更新，条件分支未切换；请按当前路网重新规划。",
                        409,
                    )
                if now_epoch >= branch_token_payload["expires_at_epoch"]:
                    return _err(
                        "conditional_branch_expired",
                        "条件查证时间已过，保留当前路线；请重新查证并规划。",
                        409,
                    )
                from storage.conditional_branch_repository import consume_policy_once
                consumed = consume_policy_once(
                    (branch_identity or {}).get("database_url"),
                    policy_id=branch_token_payload["policy_id"],
                    owner_id=(branch_identity or {}).get("owner_id"),
                    expires_at_epoch=branch_token_payload["expires_at_epoch"],
                )
                if not consumed:
                    if time.time() >= branch_token_payload["expires_at_epoch"]:
                        return _err(
                            "conditional_branch_expired",
                            "条件查证时间已过，保留当前路线；请重新查证并规划。",
                            409,
                        )
                    return _err(
                        "conditional_branch_replayed",
                        "这次条件查证已经处理过；请按当前路线状态重新规划。",
                        409,
                    )
        except road_clues.ClueStoreUnavailable:
            logger.exception("待核线索存储不可用，拒绝执行旧条件分支")
            return _err(
                "conditional_branch_evidence_unavailable",
                "待核线索当前无法读取，保留现有路线；请恢复查询后重新规划。",
                503,
            )
        except RoadConditionsUnavailableError:
            logger.exception("路线重算后道路事件快照不可用，拒绝切换")
            return _err(
                "road_conditions_unavailable",
                "道路事件暂时无法确认，未切换条件分支；请保留当前路线并重新核验。",
                503,
            )
        except (RuntimeError, psycopg.Error):
            logger.exception("条件路线一次性凭据无法持久化")
            return _err(
                "conditional_branch_storage_unavailable",
                "无法安全登记本次条件路线选择；保留当前路线并重新规划。",
                503,
            )
    return _ok(payload)


def _legacy_chat_route_fallback(body, query, intent_data, fallback_agent_ms):
    """Build the deterministic route response when the agent service is unavailable."""
    start = intent_data.get("start")
    end = intent_data.get("end")
    if not start or not end:
        # 缺起终点不是"错误"，而是信息不完整——用对话式引导，而非报错弹窗
        if not start and not end:
            guide = "想从哪走到哪呢？告诉我起点和终点，我就能帮你规划啦～比如「从珞珈门到樱顶」😊"
            ambiguity = "请指定起点和终点"
        elif not start:
            guide = "从哪出发呢？告诉我起点就好啦～比如「从珞珈门出发」"
            ambiguity = "请指定起点"
        else:
            guide = "要去哪儿呢？告诉我目的地，我帮你规划路线～比如「到樱顶」"
            ambiguity = "请指定终点"
        return _ok({
            "task_type": "unknown",
            "message": guide,
            "start": start,
            "end": end,
            "constraints": intent_data.get("constraints", {}),
            "weights": intent_data.get("weights"),
            "ambiguity": ambiguity,
            "example_queries": ["从珞珈门到樱顶", "从教五到总图书馆", "去樱顶"],
        })

    G, err = _ensure_network()
    if err:
        return err

    # 出行方式优先级：NL 显式关键词（骑车/开车/步行…）> body.travel_mode > intent.mode（含上下文继承）> walk
    final_mode = _resolve_travel_mode(
        query=query,
        body_mode=body.get("travel_mode"),
        intent_mode=intent_data.get("mode"),
    )

    endpoint_result = legacy_route_endpoints.resolve_legacy_chat_endpoints(
        start,
        end,
        query,
        G,
        final_mode,
        dependencies=legacy_route_endpoints.LegacyChatEndpointDependencies(
            find_poi_ambiguous=find_poi_ambiguous,
            generate_poi_guidance=generate_poi_guidance,
            mode_filtered_graph=_mode_filtered_graph,
            endpoint_to_wgs=_endpoint_to_wgs,
            haversine=_haversine,
            get_nearest_node=get_nearest_node,
            route_endpoint_access=_route_endpoint_access,
            ok_response=_ok,
            error_response=_err,
        ),
    )
    if endpoint_result.response is not None:
        return endpoint_result.response
    endpoints = endpoint_result.endpoints
    end_poi = endpoints["end_poi"]
    start_node = endpoints["start_node"]
    end_node = endpoints["end_node"]
    endpoint_access = endpoints["endpoint_access"]

    constraints = intent_data.get("constraints", {})
    # 旧管道仅作为 Agent 不可用时的保险，也必须使用同一策略中心。
    raw_weights = intent_data.get("weights")
    explicit_strategy = intent_data.get("strategy_hint")
    if explicit_strategy is None and raw_weights is not None:
        explicit_strategy = "custom"
    decision = select_route_strategy(
        query=query,
        end_poi=end_poi,
        explicit_strategy=explicit_strategy,
        strategy_source=("explicit_nl" if explicit_strategy else "commute_default"),
        custom_weights=raw_weights,
    )
    weights = decision.weights

    try:
        route_conditions = list_conditions(strict=True)
    except RoadConditionsUnavailableError:
        logger.exception("路况快照不可用，拒绝生成无法核验封路状态的路线")
        return _err("road_conditions_unavailable", "当前路况无法确认，暂时不能可靠规划路线", 503)

    # 实时天气：雨雪天自动避陡坡、高温倾向树荫（失败不影响规划）
    weather_snap = _weather_snapshot()
    weather_info = weather_snap["live"] if weather_snap else None

    computation = route_execution.compute_route_result(
        G,
        start_node=start_node,
        end_node=end_node,
        constraints=constraints,
        travel_mode=final_mode,
        decision=decision,
        road_conditions=route_conditions,
        weather_info=weather_info,
        dependencies=_route_computation_dependencies(),
        road_condition_log_message="回退规划无法将路况事件匹配到当前路网",
    )
    if computation.response is not None:
        return computation.response
    route_result = computation.route_result

    response_dependencies = _route_response_dependencies()
    return build_legacy_chat_route_response(
        G,
        route_result,
        query=query,
        intent_data=intent_data,
        start=start,
        end=end,
        end_poi=end_poi,
        constraints=constraints,
        weights=weights,
        strategy=decision.as_dict(),
        travel_mode=final_mode,
        weather_snapshot=weather_snap,
        endpoint_access=endpoint_access,
        route_conditions=route_conditions,
        fallback_agent_ms=fallback_agent_ms,
        dependencies=LegacyRouteResponseDependencies(
            route_response=response_dependencies,
            generate_explanation=generate_explanation,
            generate_suggestions=generate_suggestions,
            weather_public=_weather_public,
            max_endpoint_snap_m=_MAX_ROUTE_ENDPOINT_SNAP_M,
            route_condition_notices=route_condition_notices,
            get_routing_index=get_routing_index,
            build_route_state=build_route_state,
            current_data_version=_current_data_version,
            current_road_condition_version=_current_road_condition_version,
            normalize_timings=normalize_timings,
            success_response=_ok,
            logger=logger,
        ),
    )


@api_bp.route("/chat", methods=["POST"])
def chat():
    """POST /api/chat — 一站式 NL → 完整流程（解析 + 路径 + 解释）

    入参:
      {
        "query": "我第一次来武大，想看樱花...",
        "context": {...}  // 可选，多轮对话上下文
      }

    出参:
      {
        "task_type": "...",
        "start": {...},
        "end": {...},
        "constraints": {...},
        "weights": {...},
        "recommended": [...],
        "shortest": [...],
        "costs": {...},
        "pois": [...],
        "explanation": "...",
        "filter_status": "...",
        "overlap_rate": 0.35,
        ...
      }
    """
    body = request.get_json(silent=True)
    if body is None:
        return _err("invalid_json", "请求体必须为合法 JSON", 400)

    query = body.get("query")
    if not query or not isinstance(query, str):
        return _err("missing_query", "query 字段必填且为字符串", 400)
    if len(query) > 500:
        return _err("invalid_message", "query 不能超过 500 个字符。", 400)

    context = _normalize_chat_context(body.get("context"))
    agent_started = time.perf_counter()
    fallback_agent_ms = 0.0

    # All inputs enter the model-led dialogue; model/provider failures are returned
    # explicitly so deterministic legacy heuristics cannot mask the failure.
    try:
        from agents.planner import run_agent
        agent_resp = run_agent(
            query,
            context=context,
            coord_start=body.get("coord_start"),
            coord_end=body.get("coord_end"),
            uid=body.get("whu_uid") or body.get("uid"),
            travel_mode=body.get("travel_mode"),
            coord_waypoints=body.get("coord_waypoints"),
        )
        _persist_agent_provenance(agent_resp)
        return _ok(_agent_response_to_legacy(agent_resp,
                    coord_start=body.get("coord_start"),
                    coord_end=body.get("coord_end")))
    except PlannerError as e:
        from agents.dialogue import model_dialogue_enabled
        if model_dialogue_enabled():
            logger.warning("模型对话暂时不可用（%s）", type(e).__name__)
            return _err("model_unavailable", "对话服务暂时不可用，请稍后重试。", 503)
        fallback_agent_ms = (time.perf_counter() - agent_started) * 1000
        logger.warning("Agent 规划器不可用（%s: %s），落回旧管道", type(e).__name__, e)
    except Exception:
        logger.exception("Agent 规划处理发生内部错误")
        return _err("internal_error", "路线规划服务暂时异常，请稍后重试。", 500)

    try:
        intent = parse_query(query, context)
        # GPS 坐标覆盖（WGS-84；前端「从我这/到我这」触发），必须在 model_dump 前完成
        _apply_coord_override(intent, body.get("coord_start"), body.get("coord_end"))
        intent_data = intent.model_dump() if hasattr(intent, "model_dump") else intent.dict()
    except ValueError as e:
        return _err("parse_validation_error", str(e), 400)
    except Exception as e:
        logger.exception("NL 解析失败")
        return _err("parse_failed", f"NL 解析失败: {e}", 500)

    task_type = intent_data.get("task_type")

    # poi_query → 返回景点详情
    if task_type == "poi_query":
        start = intent_data.get("start")
        poi_name = start.get("name") if start else None
        if poi_name:
            poi, alts = find_poi_ambiguous(poi_name)
            if poi:
                desc = (poi.get("description") or "").strip()
                message = desc if desc else f"这是 {poi['name']} 的信息～"
                return _ok({
                    "task_type": "poi_query",
                    "poi": poi,
                    "message": message,
                    # 供前端多轮上下文保存：问「X在哪」后，下一轮「从A怎么去」可把 X 当作终点承接
                    "start": start,
                })
            guidance = generate_poi_guidance(query, poi_name, alternatives=alts)
        else:
            guidance = generate_poi_guidance(query, poi_name)
        return _ok({
            "task_type": "unknown",
            "message": guidance,
            "example_queries": ["樱顶在哪", "从珞珈门到樱顶"],
        })

    # help → 返回功能介绍
    if task_type == "help":
        return _ok({
            "task_type": "help",
            "message": "我可以帮你规划武大校园路线、查询景点、回答校园问题～",
            "features": ["路径规划（支持避开陡坡/风景优先/最短路径）", "景点查询与介绍", "校园生活问答"],
            "example_queries": ["从珞珈门到樱顶，避开陡坡", "樱花开了吗", "哪个食堂好吃"],
        })

    # unknown → 返回引导
    if task_type == "unknown":
        return _ok({
            "task_type": "unknown",
            "message": intent_data.get("ambiguity", "抱歉，我只能回答武大校园相关的问题哦～"),
            "example_queries": ["从珞珈门到樱顶", "樱顶在哪", "樱花开了吗"],
        })

    # chat → 调用 LLM 闲聊回复
    if task_type == "chat":
        chat_reply = generate_chat_response(query)
        return _ok({
            "task_type": "chat",
            "query": query,
            "reply": chat_reply,
        })

    # path_planning → 继续现有逻辑
    if task_type != "path_planning":
        return _err("unsupported_task", f"暂不支持的任务类型: {task_type}", 400)

    return _legacy_chat_route_fallback(
        body=body,
        query=query,
        intent_data=intent_data,
        fallback_agent_ms=fallback_agent_ms,
    )

@api_bp.route("/pois", methods=["GET"])
def list_pois():
    """GET /api/pois — POI 列表

    Query 参数:
      type     — 按类型筛选 (landmark/scenery/study)
      season   — 按季节标签筛选 (spring/summer/autumn/winter)
      keyword  — 关键词模糊搜索

    出参:
      {pois: [...]}
    """
    poi_type = request.args.get("type")
    season = request.args.get("season")
    keyword = request.args.get("keyword", "").strip()

    try:
        if keyword:
            pois = search_pois(keyword, poi_type=poi_type, season=season)
        else:
            pois = list_all_pois(poi_type=poi_type, season=season)
        return _ok({"pois": pois})
    except Exception as e:
        logger.exception("POI 列表获取失败")
        return _err("poi_list_failed", f"POI 列表获取失败: {e}", 500)


@api_bp.route("/course-spatial-reference", methods=["GET"])
def course_spatial_reference():
    """Return the complete school-supplied road/spot reference layer.

    Source geometries remain WGS-84 in the API. The map converts them once to
    GCJ-02 at the display boundary; this endpoint never changes route behavior.
    """
    path = Path(__file__).resolve().parents[1] / "data" / "course_spatial_reference.geojson"
    try:
        with path.open("r", encoding="utf-8") as source_file:
            document = json.load(source_file)
        if document.get("type") != "FeatureCollection":
            raise ValueError("school source layer is not a GeoJSON FeatureCollection")
        response, status = _ok(document)
        response.headers["Cache-Control"] = "no-store"
        return response, status
    except FileNotFoundError:
        return _err("course_spatial_reference_unavailable",
                    "校方空间数据图层尚未发布", 503)
    except (OSError, json.JSONDecodeError, ValueError) as exc:
        logger.exception("校方空间数据图层读取失败")
        return _err("course_spatial_reference_invalid", str(exc), 500)


@api_bp.route("/pois/<name>", methods=["GET"])
def get_single_poi(name):
    """GET /api/pois/<name> — 单 POI 查询（支持模糊匹配）

    出参:
      {poi: {...}}
    """
    if not name or len(name) > 100:
        return _err("invalid_poi_name", "POI 名称参数不合法", 400)

    try:
        poi = get_poi(name, fuzzy=True)
        if poi is None:
            return _err("poi_not_found", f"未找到匹配 '{name}' 的 POI", 404)
        return _ok({"poi": poi})
    except Exception as e:
        logger.exception("POI 查询失败")
        return _err("poi_query_failed", f"POI 查询失败: {e}", 500)


@api_bp.route("/network/init", methods=["POST"])
def network_init():
    """POST /api/network/init — 触发路网加载

    首次调用可能需要下载 OSM 数据（约 30 秒），后续从缓存加载（< 1 秒）。

    出参:
      {status, nodes, edges, cached}
    """
    global _network_initialized

    body = request.get_json(silent=True) or {}
    force = body.get("force", False)

    try:
        if force:
            from spatial.network import reload_network
            G = reload_network()
            _network_initialized = True
            return _ok({
                "status": "loaded",
                "nodes": G.number_of_nodes(),
                "edges": G.number_of_edges(),
                "cached": False,
            })

        G = get_network()
        if G is not None:
            _network_initialized = True
            return _ok({
                "status": "already_loaded",
                "nodes": G.number_of_nodes(),
                "edges": G.number_of_edges(),
                "cached": True,
            })

        from config import ROAD_NETWORK_CACHE
        cache_existed = os.path.exists(ROAD_NETWORK_CACHE)

        G = load_or_download_network()
        _network_initialized = True
        return _ok({
            "status": "loaded",
            "nodes": G.number_of_nodes(),
            "edges": G.number_of_edges(),
            "cached": cache_existed,
        })
    except RuntimeError as e:
        logger.exception("路网加载失败")
        return _err("network_load_failed", str(e), 500)
    except Exception as e:
        logger.exception("路网初始化异常")
        return _err("network_init_failed", f"路网初始化失败: {e}", 500)


# ===========================================================================
# T-022: 场景 3 候选 POI 交互 — POST /api/candidates
# ===========================================================================
@api_bp.route("/candidates", methods=["POST"])
def candidates():
    """POST /api/candidates — scenario 3: find candidate POIs by type near a start point.

    Input: {"start": {"name": "珞珈门"}, "poi_type": "scenery", "keyword": "樱花"}
    Output: {"candidates": [{"name": "...", "type": "...", "scenery_score": N, "distance_m": N}, ...]}
    """
    body = request.get_json(silent=True)
    if body is None:
        return _err("invalid_json", "请求体必须为合法 JSON", 400)

    start = body.get("start")
    if not start or not start.get("name"):
        return _err("missing_start", "start.name 必填", 400)

    start_poi = get_poi(start.get("name"))
    if start_poi is None:
        return _err("poi_not_found", f"起点 '{start.get('name')}' 未找到", 404)

    poi_type = body.get("poi_type")
    keyword = body.get("keyword", "").strip()

    # Get all POIs matching type
    all_pois = list_all_pois(poi_type=poi_type if poi_type else None)

    # Filter by keyword if provided, exclude start POI
    candidates = []
    for poi in all_pois:
        if poi["name"] == start.get("name"):
            continue
        if keyword and keyword not in poi.get("name", "") and keyword not in poi.get("description", ""):
            continue
        candidates.append(poi)

    if not candidates:
        return _err(
            "no_candidates",
            f"未找到匹配的候选POI（类型={poi_type}, 关键词={keyword}）",
            404,
        )

    # Calculate road-network distance from start to each candidate
    G, err = _ensure_network()
    if err:
        # Fallback: use haversine distance if network not loaded
        start_lat = start_poi["lat"]
        start_lon = start_poi["lon"]
        for c in candidates:
            c_lat = c.get("lat", 0)
            c_lon = c.get("lon", 0)
            dist = _haversine(start_lat, start_lon, c_lat, c_lon)
            c["distance_m"] = round(dist, 1)
            c["scenery_score"] = c.get("scenery_score", 3)
    else:
        start_lon_wgs, start_lat_wgs = gcj02_to_wgs84(start_poi["lon"], start_poi["lat"])
        try:
            start_node = get_nearest_node(G, start_lon_wgs, start_lat_wgs)
        except Exception:
            start_node = None

        for c in candidates:
            c_lat = c.get("lat", 0)
            c_lon = c.get("lon", 0)
            if start_node is not None:
                try:
                    c_lon_wgs, c_lat_wgs = gcj02_to_wgs84(c_lon, c_lat)
                    end_node = get_nearest_node(G, c_lon_wgs, c_lat_wgs)
                    try:
                        path = nx.dijkstra_path(G, start_node, end_node, weight="length")
                        dist = _path_length(G, path)
                        c["distance_m"] = round(dist, 1)
                    except Exception:
                        dist = _haversine(start_poi["lat"], start_poi["lon"], c_lat, c_lon)
                        c["distance_m"] = round(dist, 1)
                except Exception:
                    dist = _haversine(start_poi["lat"], start_poi["lon"], c_lat, c_lon)
                    c["distance_m"] = round(dist, 1)
            else:
                dist = _haversine(start_poi["lat"], start_poi["lon"], c_lat, c_lon)
                c["distance_m"] = round(dist, 1)
            c["scenery_score"] = c.get("scenery_score", 3)

    # Sort by scenery_score desc, then distance asc
    candidates.sort(key=lambda p: (-p.get("scenery_score", 3), p.get("distance_m", 9999)))

    # Return top 5
    result = []
    for c in candidates[:5]:
        result.append({
            "name": c["name"],
            "type": c.get("type", "landmark"),
            "scenery_score": c.get("scenery_score", 3),
            "distance_m": c.get("distance_m", 0),
            "description": c.get("description", "")[:80],
        })

    return _ok({"candidates": result, "start": start})


# ===================== 路况管理 =====================

def _parse_time_input(value):
    """把时间入参解析为 Unix 时间戳（秒）。

    支持：None/空串/0 → None；数字 → 秒级时间戳；
    ISO 字符串（如 "2026-09-10T08:00"）→ 本地时间时间戳。
    """
    if value is None or value == "" or value == 0:
        return None
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str):
        try:
            return float(value)
        except ValueError:
            pass
        from datetime import datetime
        try:
            return datetime.fromisoformat(value).timestamp()
        except ValueError:
            raise ValueError(f"时间格式无法识别: {value}（请用 YYYY-MM-DDTHH:MM 或时间戳）")
    raise ValueError(f"时间参数类型无效: {type(value)}")


@api_bp.route("/road-conditions", methods=["GET"])
def get_road_conditions():
    """GET /api/road-conditions — 返回当前生效的路况事件列表

    管理员（session 或 Token）带 ?all=1 时返回全部事件（含未开始/已过期），并附加 status。
    """
    include_all = request.args.get("all") in ("1", "true", "yes")
    is_admin = _is_admin() if include_all else False
    try:
        from spatial import live_traffic

        response_data = road_condition_query.build_road_condition_response_data(
            include_all=include_all,
            is_admin=is_admin,
            version_only=request.args.get("version_only") in ("1", "true", "yes"),
            include_route_data_version=request.args.get("include_route_data_version") == "1",
            include_live_traffic=request.args.get("include_live_traffic") in ("1", "true", "yes"),
            dependencies=road_condition_query.RoadConditionQueryDependencies(
                list_conditions=list_conditions,
                purge_revoked_conditions=purge_revoked_conditions,
                condition_labels=CONDITION_LABELS,
                current_condition_version=_current_road_condition_version,
                current_data_version=_current_data_version,
                fetch_live_traffic=live_traffic.fetch_live_traffic,
                match_traffic_roads=live_traffic.match_traffic_roads,
                traffic_condition_version=live_traffic.condition_version,
                get_network=get_network,
                load_network=load_or_download_network,
                get_routing_index=get_routing_index,
                log_mapping_warning=lambda error_name: logger.warning(
                    "实时交通版本核对失败 (%s)", error_name,
                ),
            ),
        )
    except RoadConditionsUnavailableError:
        logger.exception("路况查询无法读取有效数据")
        return _err("road_conditions_unavailable", "路况数据暂时不可用", 503)
    return _ok(response_data)


def _road_binding_token(graph, snap: dict, direction: str) -> str:
    """Identify the road, direction and graph a user saw before publishing."""
    payload = {name: snap.get(name) for name in ("u", "v", "key", "edges", "geometry_gcj")}
    payload["data_version"] = current_data_version(graph)
    payload["direction"] = direction
    raw = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _parse_edge_ref(value):
    """Return a strict road-edge triple; never trust browser-provided geometry."""
    if not isinstance(value, dict) or set(value) != {"u", "v", "key"}:
        raise ValueError("invalid edge reference")
    values = (value["u"], value["v"], value["key"])
    if any(isinstance(item, bool) or not isinstance(item, int) for item in values):
        raise ValueError("invalid edge reference")
    return values


@api_bp.route("/road-conditions/snap", methods=["GET"])
def snap_road_condition():
    """GET /api/road-conditions/snap?lng=&lat= — 管理员选点预览：把点击点吸附到最近路段。

    返回边标识、吸附点(GCJ-02)、道路名、距离与边几何，供前端把标记移到路上并画线。
    """
    auth_error = _require_admin()
    if auth_error:
        return auth_error
    parsed = prepare_road_condition_snap_request(
        request.args,
        dependencies=RoadConditionSnapRequestDependencies(
            condition_effects=CONDITION_EFFECTS,
            condition_directions=CONDITION_DIRECTIONS,
            condition_actions=CONDITION_ACTIONS,
            travel_modes=TRAVEL_MODES,
            parse_edge_ref=_parse_edge_ref,
        ),
    )
    if isinstance(parsed, RoadConditionSnapRequestError):
        return _err(parsed.code, parsed.message, parsed.status)
    cond_type = parsed.condition_type
    direction = parsed.direction
    action = parsed.action
    affected_modes = parsed.affected_modes
    cost_multiplier = parsed.cost_multiplier
    lng = parsed.longitude
    lat = parsed.latitude
    edge_ref = parsed.edge_ref

    G, err = _ensure_network()
    if err:
        return err
    if edge_ref is not None and not G.has_edge(*edge_ref):
        return _err("road_binding_changed", "道路已变化，请重新选择。", 409)
    snap = snap_to_edge(G, lng, lat, edge_ref=edge_ref) if edge_ref is not None else snap_to_edge(G, lng, lat)
    if snap is None:
        return _err(
            "too_far_from_road",
            f"点击位置离最近道路超过 {int(SNAP_MAX_DIST_M)} 米，请放大地图点在道路上",
            400,
        )
    if direction != "both":
        try:
            if not _directional_corridor_edges(G, snap, direction):
                return _err("direction_unavailable", "所选方向没有可确认的路网路段，请重新核对。", 422)
        except RoadConditionBindingError:
            return _err("direction_unverifiable", "无法可靠确认所选方向，请重新选路段。", 422)
    snap["binding_token"] = _road_binding_token(G, snap, direction)
    response = {"snap": snap, "max_dist_m": SNAP_MAX_DIST_M}
    if cond_type:
        requested_modes = request.args.getlist("blocked_modes")
        blocked_modes = requested_modes if requested_modes else list(TRAVEL_MODE_KEYS)
        try:
            response["impact_preview"] = _build_road_condition_impact_preview(
                G, snap, cond_type, action=action, affected_modes=affected_modes,
                cost_multiplier=cost_multiplier, blocked_modes=blocked_modes, direction=direction,
            )
        except RoadConditionsUnavailableError:
            logger.exception("路况预览无法读取有效事件快照")
            return _err("road_conditions_unavailable", "当前路况数据不可用，无法生成可靠的发布影响预览", 503)
        except ValueError as error:
            return _err("invalid_impact_preview", str(error), 400)
    return _ok(response)


def _build_road_condition_impact_preview(
    G, snap: dict, cond_type: str, *, action=None, affected_modes=None,
    cost_multiplier=1.5, blocked_modes=None, direction="both",
) -> dict:
    """Build a preview through the isolated road-event calculation module."""
    return road_condition_preview.build_preview(
        G, snap, cond_type,
        action=action, affected_modes=affected_modes,
        cost_multiplier=cost_multiplier, blocked_modes=blocked_modes,
        direction=direction,
        list_conditions=list_conditions,
        directional_corridor_edges=_directional_corridor_edges,
        compute_route=compute_route,
        road_condition_version=_current_road_condition_version,
    )


def _load_vision_job_for_condition(job_id: str):
    from storage import database, vision_repository

    database_url = current_app.config.get("DATABASE_URL")
    database.initialize(database_url)
    return vision_repository.get_job(database_url, job_id)



@api_bp.route("/road-conditions", methods=["POST"])
def create_road_condition():
    """POST /api/road-conditions — 新增路况事件（需管理员 session 或 Token）

    事件由服务端吸附到最近路段，不接受"半径"参数：
    Input: {
        "type": "closure|construction|event|flooding|accident",
        "name": "樱花大道施工",
        "lng": 114.365,          # 管理员点击点（GCJ-02）
        "lat": 30.536,
        "description": "施工期间禁止通行",
        "start_time": "2026-09-10T08:00",  # 可选，缺省=立即生效
        "end_time": "2026-09-12T18:00"     # 可选，缺省=长期有效
    }
    """
    auth_error = _require_admin()
    if auth_error:
        return auth_error
    identity = _admin_identity()

    body = request.get_json(silent=True)
    if body is None:
        return _err("invalid_json", "请求体必须为合法 JSON", 400)

    # Public manager events are live. Never silently discard a submitted
    # simulation marker and turn the fixture into an ordinary manager report.
    # Live vision sources use source_vision_job_id and are checked below.
    if isinstance(body, dict) and any(key in body for key in (
            "source", "simulation_location", "simulation_clock", "simulated",
            "simulation_id", "experiment_id", "source_dataset")):
        return _err("simulation_not_allowed", "模拟事件仅可在隔离的实验环境中使用。", 400)

    try:
        creation = road_condition_creation.prepare_road_condition_create(
            body,
            dependencies=road_condition_creation.RoadConditionCreateDependencies(
                condition_directions=CONDITION_DIRECTIONS,
                condition_effects=CONDITION_EFFECTS,
                condition_actions=CONDITION_ACTIONS,
                resolve_vision_source=resolve_vision_condition_source,
                vision_source_dependencies=VisionConditionSourceDependencies(
                    load_job=_load_vision_job_for_condition,
                    valid_review_only_candidate=_valid_review_only_candidate,
                    iso_review_time=_iso_review_time,
                    review_evidence=_vision_review_evidence,
                    worker_capabilities=lambda: _vision_worker_capabilities(
                        current_app.config.get("DATABASE_URL")
                    ),
                    flood_assistance_ready=_vision_flood_assistance_ready,
                    file_sha256=_file_sha256,
                    flood_model_path=config.VISION_FLOOD_MODEL_PATH,
                    flood_model_revision=config.VISION_FLOOD_REVISION,
                    max_event_age_seconds=config.VISION_MAX_EVENT_AGE_SECONDS,
                    now=time.time,
                ),
            ),
        )
        if isinstance(creation, road_condition_creation.RoadConditionCreateRejection):
            return _err(creation.code, creation.message, creation.status)
    except VisionConditionSourceStorageUnavailable:
        logger.exception("影像来源验证暂时不可用")
        return _err("vision_storage_unavailable", "影像任务暂时无法核对，请稍后重试。", 503)
    except VisionConditionSourceError as error:
        return _err(error.code, str(error), error.status)
    try:
        result = road_condition_publish.publish_road_condition(
            creation.body,
            identity=identity,
            cond_type=creation.condition_type,
            name=creation.name,
            source=creation.source,
            source_job_id=creation.source_job_id,
            assisted_flood_source=creation.assisted_flood_source,
            dependencies=road_condition_publish.RoadConditionPublishDependencies(
                condition_actions=CONDITION_ACTIONS,
                travel_mode_keys=TRAVEL_MODE_KEYS,
                snap_max_dist_m=SNAP_MAX_DIST_M,
                ensure_network=_ensure_network,
                parse_edge_ref=_parse_edge_ref,
                parse_time_input=_parse_time_input,
                snap_to_edge=snap_to_edge,
                road_binding_token=_road_binding_token,
                directional_corridor_edges=_directional_corridor_edges,
                binding_error_type=RoadConditionBindingError,
                add_condition=add_condition,
                already_published_error_type=VisionConditionAlreadyPublishedError,
                condition_labels=CONDITION_LABELS,
                now=time.time,
            ),
        )
    except RoadConditionsUnavailableError:
        logger.exception("路况存储无效，拒绝新增以免覆盖既有事件")
        return _err("road_conditions_unavailable", "现有路况数据无效，已拒绝修改；请先修复数据文件", 503)
    except ValueError as e:
        return _err("invalid_field", str(e), 400)
    except Exception as e:
        logger.exception("新增路况失败")
        return _err("create_failed", f"新增失败: {e}", 500)

    if isinstance(result, road_condition_publish.RoadConditionPublishRejected):
        return _err(result.code, result.message, result.status)
    if isinstance(result, road_condition_publish.RoadConditionNetworkUnavailable):
        return result.response
    if result.already_published:
        return _ok({
            "condition": result.condition,
            "snap": result.snap,
            "already_published": True,
        }, status=200)
    return _ok({"condition": result.condition, "snap": result.snap}, status=201)


@api_bp.route("/road-conditions/<cond_id>/review", methods=["POST"])
def post_road_condition_review(cond_id):
    """Record a human review and set the next reminder; routing state is unchanged."""
    auth_error = _require_admin()
    if auth_error:
        return auth_error
    body = request.get_json(silent=True)
    if not isinstance(body, dict):
        return _err("invalid_body", "请求体必须为 JSON 对象。", 400)
    note = str(body.get("note") or "").strip()
    if not 8 <= len(note) <= 300:
        return _err("review_note_required", "复核记录须为 8 到 300 字。", 400)
    try:
        due = _parse_time_input(body.get("review_due_at"))
        if due is None:
            return _err("review_due_required", "请设置未来的下次复核时间。", 400)
        updated = review_condition(
            cond_id, note=note, review_due_at=due,
            actor=_admin_identity() or "unknown",
        )
    except RoadConditionsUnavailableError:
        logger.exception("读取路况事件失败，拒绝记录复核")
        return _err("road_conditions_unavailable", "路况数据暂不可用，无法记录复核。", 503)
    except ValueError as error:
        return _err("invalid_review", str(error), 400)
    if updated is None:
        return _err("not_found", f"路况事件 {cond_id} 不存在", 404)
    updated["type_label"] = CONDITION_LABELS.get(updated.get("type"), updated.get("type"))
    return _ok({"condition": updated})


@api_bp.route("/road-conditions/<cond_id>", methods=["PATCH"])
def patch_road_condition(cond_id):
    """PATCH /api/road-conditions/<id> — 更新路况（需管理员）

    支持：
      {"action": "end"}                         立即结束（end_time=now，保留记录可审计）
      {"name": "..."} / {"description": "..."}  改名/补充描述
      {"start_time": ..., "end_time": ...}      调整生效时段（ISO 或时间戳）
      {"end_time": null}                         普通事件改为长期有效；影像来源事件仍必须设置到期时间
    """
    auth_error = _require_admin()
    if auth_error:
        return auth_error
    body = request.get_json(silent=True)
    if not isinstance(body, dict):
        return _err("invalid_body", "请求体必须为 JSON 对象。", 400)

    if "road_point" in body:
        return road_condition_rebind.rebind_road_condition(
            cond_id,
            body,
            _admin_identity() or "unknown",
            dependencies=road_condition_rebind.RoadConditionRebindDependencies(
                list_conditions=list_conditions,
                ensure_network=_ensure_network,
                snap_to_edge=snap_to_edge,
                snap_max_dist_m=SNAP_MAX_DIST_M,
                rebind_vision_condition_edge=rebind_vision_condition_edge,
                road_conditions_unavailable_error=RoadConditionsUnavailableError,
                condition_labels=CONDITION_LABELS,
                error_response=_err,
                success_response=_ok,
                logger=logger,
            ),
        )
    return road_condition_update.update_road_condition_fields(
        cond_id,
        body,
        _admin_identity() or "unknown",
        dependencies=road_condition_update.RoadConditionUpdateDependencies(
            parse_time_input=_parse_time_input,
            list_conditions=list_conditions,
            update_condition=update_condition,
            road_conditions_unavailable_error=RoadConditionsUnavailableError,
            condition_labels=CONDITION_LABELS,
            error_response=_err,
            success_response=_ok,
            logger=logger,
        ),
    )


@api_bp.route("/road-conditions/<cond_id>", methods=["DELETE"])
def delete_road_condition(cond_id):
    """DELETE /api/road-conditions/<id> — permanently remove the road restriction."""
    auth_error = _require_admin()
    if auth_error:
        return auth_error
    identity = _admin_identity() or "unknown"
    try:
        # Lock order is always clue store → road-condition store so an event
        # deletion and its clue write-back cannot deadlock with adoption.
        with road_clues.clue_store_lock():
            success = remove_condition(cond_id, actor=identity)
            if success:
                road_clues.detach_condition(cond_id, actor=identity)
    except RoadConditionsUnavailableError:
        logger.exception("路况存储无效，拒绝删除")
        return _err("road_conditions_unavailable", "现有路况数据无效，已拒绝修改；请先修复数据文件", 503)
    except ClueStoreUnavailable as error:
        logger.exception("事件已删除但线索关联回写失败")
        return _err("clue_store_unavailable",
                    f"事件已删除，但线索关联回写失败：{error}。请刷新线索列表以触发修复。", 503)
    if not success:
        return _err("not_found", f"路况事件 {cond_id} 不存在", 404)
    return _ok({"message": "已永久删除路段管制", "id": cond_id})


# ===================== 路况线索（采集 → 复核 → 采纳） =====================

_NOTICE_IMAGE_MAX_BYTES = 8 * 1024 * 1024
_NOTICE_IMAGE_MIMES = {"image/png", "image/jpeg", "image/webp", "image/gif"}
_NOTICE_IMAGE_EXTENSIONS = {
    "image/png": "png", "image/jpeg": "jpg", "image/webp": "webp", "image/gif": "gif",
}


def _store_notice_image(image_bytes: bytes, mime_type: str) -> str:
    """Persist verified notice evidence by content hash under the private media root."""
    extension = _NOTICE_IMAGE_EXTENSIONS.get(mime_type)
    if not extension:
        raise ValueError("截图格式不支持")
    root = (Path(config.DATA_DIR) / "road_clue_media").resolve()
    root.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256(image_bytes).hexdigest()
    name = f"{digest}.{extension}"
    target = root / name
    if target.parent != root:
        raise ValueError("截图文件名无效")
    if not target.exists():
        temp_name = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="wb", prefix=".notice-", suffix=".tmp", dir=root, delete=False,
            ) as stream:
                temp_name = stream.name
                stream.write(image_bytes)
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temp_name, target)
        finally:
            if temp_name and os.path.exists(temp_name):
                os.unlink(temp_name)
    return f"/api/manager/clue-media/{name}"


@api_bp.route("/manager/clue-media/<media_name>", methods=["GET"])
def manager_clue_media(media_name):
    auth_error = _require_admin()
    if auth_error:
        return auth_error
    match = re.fullmatch(r"([0-9a-f]{64})\.(png|jpg|webp|gif)", str(media_name or ""))
    if not match:
        return _err("media_not_found", "通知截图不存在。", 404)
    root = (Path(config.DATA_DIR) / "road_clue_media").resolve()
    path = root / media_name
    if path.parent != root or path.is_symlink() or not path.is_file():
        return _err("media_not_found", "通知截图不存在。", 404)
    mime_type = {
        "png": "image/png", "jpg": "image/jpeg", "webp": "image/webp", "gif": "image/gif",
    }[match.group(2)]
    response = send_file(path, mimetype=mime_type, as_attachment=False,
                         download_name=media_name, conditional=False)
    response.headers["Cache-Control"] = "private, max-age=3600"
    response.headers["X-Content-Type-Options"] = "nosniff"
    return response


def _notice_image_ref(body: dict):
    """Return a model-readable screenshot reference, or None if none was given."""
    from agents import web_evidence

    raw_url = body.get("image_url")
    if isinstance(raw_url, str) and raw_url.strip():
        safe = web_evidence._public_url(raw_url.strip())
        if not safe:
            raise ValueError("截图链接必须是公开的 http/https 地址")
        return safe
    inline = next((
        value for key in ("image_base64", "image", "screenshot", "media_base64")
        if isinstance((value := body.get(key)), str) and value.strip()
    ), None)
    if inline:
        limit = _NOTICE_IMAGE_MAX_BYTES * 4 // 3 + 4096
        if inline.startswith("data:image/"):
            if len(inline) > limit:
                raise ValueError("截图过大，请压缩到 8MB 以内")
            return inline
        if len(inline) > limit:
            raise ValueError("截图过大，请压缩到 8MB 以内")
        mime = str(body.get("image_mime") or "image/png").strip().lower()
        if mime not in _NOTICE_IMAGE_MIMES:
            mime = "image/png"
        return f"data:{mime};base64,{inline}"
    media = body.get("media_ref")
    if isinstance(media, str) and re.match(r"^https?://", media.strip(), re.IGNORECASE):
        return web_evidence._public_url(media.strip())
    return None


def _clue_public(row: dict, *, detail: bool = False) -> dict:
    visible = {
        key: row.get(key) for key in (
            "clue_id", "kind", "trust_level", "status", "summary", "source_label",
            "source_lineage_id", "source_lineage_basis", "source_independence_status",
            "source_tags", "search_query", "reported_at", "valid_from", "valid_to",
            "draft", "edge_candidates", "condition_ids", "confidence", "need_human",
            "duplicate_of", "vision_job_id", "vision_candidate_index", "location",
            "created_at", "updated_at",
        )
    }
    if not detail:
        visible["draft"] = {
            key: (row.get("draft") or {}).get(key) for key in (
                "event_type", "name", "description", "place", "road_hint",
                "road_segments",
                "direction", "action", "blocked_modes", "affected_modes",
                "cost_multiplier", "valid_from", "valid_to",
            )
        }
        visible["edge_candidates"] = [{
            key: candidate.get(key) for key in (
                "u", "v", "key", "road_name", "distance_m", "chain_length_m",
            )
        } for candidate in (row.get("edge_candidates") or [])]
    visible["status_label"] = road_clues.STATUS_LABELS.get(row.get("status"), row.get("status"))
    visible["candidate_count"] = len(row.get("edge_candidates") or [])
    if detail:
        visible.update({
            "raw_text": row.get("raw_text", ""),
            "source_url": row.get("source_url"),
            "media_ref": row.get("media_ref"),
            "review_note": row.get("review_note", ""),
            "audit": row.get("audit") or [],
            "source_relationship_reviews": road_clues.source_relationship_reviews_for(
                row.get("clue_id", "")),
            "input_crs": row.get("input_crs"),
            "vision_flags": row.get("vision_flags"),
            "adoption_in_progress": bool(row.get("adoption")),
        })
    return visible


def _clue_failure(error: Exception):
    if isinstance(error, NoticeImageUnavailable):
        return _err("image_extraction_unavailable", str(error), 503)
    from spatial import notice_ocr
    if isinstance(error, notice_ocr.NoticeOCRUnavailable):
        return _err("image_extraction_unavailable", str(error), 503)
    if isinstance(error, notice_ocr.NoticeOCRFailed):
        return _err("image_extraction_failed", str(error), 502)
    if isinstance(error, notice_ocr.NoticeImageInvalid):
        return _err("invalid_image", str(error), 400)
    if isinstance(error, ClueStoreUnavailable):
        return _err("clue_store_unavailable", str(error), 503)
    if isinstance(error, ClueSourceUnavailable):
        return _err("clue_source_unavailable", str(error), 503)
    if isinstance(error, ClueExtractionError):
        return _err("notice_extraction_failed", str(error), 502)
    if isinstance(error, ClueNotPublishable):
        return _err("clue_source_not_publishable", str(error), 409)
    if isinstance(error, KeyError):
        return _err("clue_not_found", "线索不存在", 404)
    return _err("invalid_field", str(error), 400)


def _candidate_from_snap(snap: dict, distance=None) -> dict:
    distance = snap.get("dist_m", 0) if distance is None else distance
    return {
        "u": int(snap["u"]),
        "v": int(snap["v"]),
        "key": int(snap.get("key", 0)),
        "road_name": str(snap.get("road_name") or ""),
        "distance_m": round(float(distance), 1),
        "edges": [[int(a), int(b), int(k)] for a, b, k in (snap.get("edges") or [])],
        "chain_length_m": round(float(snap.get("chain_length_m") or 0), 1),
        "geometry_gcj": [[float(point[0]), float(point[1])]
                         for point in (snap.get("geometry_gcj") or [])],
        "snap_lng_gcj": snap.get("snap_lng_gcj"),
        "snap_lat_gcj": snap.get("snap_lat_gcj"),
    }


def _edge_midpoint_wgs(G, u, v, data):
    from spatial.road_conditions import _edge_line
    point = _edge_line(G, u, v, data).interpolate(0.5, normalized=True)
    return float(point.x), float(point.y)


def _edge_candidates_from_name(G, hint: str, limit: int = 5) -> list:
    needle = re.sub(r"\s+", "", str(hint or "")).casefold()
    if len(needle) < 2:
        return []
    from spatial.road_conditions import _road_name_of
    seen, results = set(), []
    for u, v, key, data in G.edges(keys=True, data=True):
        name = _road_name_of(data)
        normalized = re.sub(r"\s+", "", name).casefold()
        if not normalized or (needle not in normalized and normalized not in needle):
            continue
        identity = (min(u, v), max(u, v), key)
        if identity in seen:
            continue
        seen.add(identity)
        try:
            lng_wgs, lat_wgs = _edge_midpoint_wgs(G, u, v, data)
            lng_gcj, lat_gcj = wgs84_to_gcj02(lng_wgs, lat_wgs)
            snap = snap_to_edge(G, lng_gcj, lat_gcj, edge_ref=(u, v, key))
        except (ValueError, TypeError, KeyError, IndexError):
            continue
        if snap is None:
            continue
        results.append(_candidate_from_snap(snap))
        if len(results) >= limit:
            break
    return results


def _notice_edge_candidates(G, draft: dict) -> list:
    if draft.get("binding_scope") in {"maneuver", "gate_access"}:
        return []
    hint = str(draft.get("road_hint") or "").strip()
    if not hint:
        hint = "；".join(
            str(item.get("road_hint") or "").strip()
            for item in (draft.get("road_segments") or [])
            if isinstance(item, dict) and item.get("road_hint")
        )
    candidates = []
    if hint:
        from spatial.road_conditions import _road_name_of

        normalized_hint = re.sub(r"\s+", "", hint).casefold()
        road_names = {}
        for _u, _v, _key, data in G.edges(keys=True, data=True):
            road_name = str(_road_name_of(data) or "").strip()
            normalized_name = re.sub(r"\s+", "", road_name).casefold()
            if len(normalized_name) < 2 or normalized_name not in normalized_hint:
                continue
            position = normalized_hint.find(normalized_name)
            road_names.setdefault(normalized_name, (position, road_name))

        hints = [name for _position, name in sorted(road_names.values())]
        if hints:
            seen = set()
            for road_hint in hints:
                for candidate in _edge_candidates_from_name(G, road_hint):
                    identity = (
                        candidate.get("u"), candidate.get("v"), candidate.get("key", 0),
                    )
                    if identity not in seen:
                        seen.add(identity)
                        candidates.append(candidate)
                    if len(candidates) >= 12:
                        return candidates
        else:
            candidates = _edge_candidates_from_name(G, hint)
        if candidates:
            return candidates[:12]

    place = str(draft.get("place") or "").strip()
    if not place:
        return []
    try:
        from spatial.poi import find_poi_ambiguous
        poi, alternatives = find_poi_ambiguous(place)
    except Exception:
        logger.warning("官方通知地点解析失败", exc_info=True)
        return []
    if not poi or alternatives:
        return []
    try:
        return [_candidate_from_snap(item) for item in nearest_edges(
            G, float(poi["lon"]), float(poi["lat"]), max_dist_m=SNAP_MAX_DIST_M)]
    except (ValueError, TypeError, KeyError, IndexError):
        return []


def _create_clues(candidates: list, identity: str) -> list:
    return [road_clues.create_clue(candidate, actor=identity) for candidate in candidates]


@api_bp.route("/manager/clues", methods=["GET"])
def get_manager_clues():
    auth_error = _require_admin()
    if auth_error:
        return auth_error
    status = (request.args.get("status") or "").strip() or None
    statuses = None
    if status == "unverified":
        statuses = {"pending", "reviewing"}
    elif status is not None and status not in road_clues.STATUSES:
        return _err("invalid_status", "线索状态筛选无效", 400)
    kind = (request.args.get("kind") or "").strip() or None
    if kind is not None and kind not in road_clues.registry:
        return _err("invalid_kind", "线索来源筛选无效", 400)
    try:
        limit = int(request.args.get("limit", "200"))
    except ValueError:
        return _err("invalid_limit", "条数上限无效", 400)
    try:
        rows = road_clues.list_clues(
            status=status if statuses is None else None,
            statuses=statuses,
            kind=kind,
            keyword=(request.args.get("keyword") or "").strip() or None,
            clue_id=(request.args.get("clue_id") or "").strip() or None,
            limit=max(1, min(limit, 500)),
        )
    except ClueStoreUnavailable as error:
        return _clue_failure(error)
    return _ok({
        "clues": [_clue_public(row) for row in rows],
        "count": len(rows),
        "sources": road_clues.source_catalog(),
    })


@api_bp.route("/manager/clues", methods=["POST"])
def create_manager_clue():
    auth_error = _require_admin()
    if auth_error:
        return auth_error
    identity = _admin_identity() or "unknown"
    body = request.get_json(silent=True)
    if not isinstance(body, dict):
        return _err("invalid_json", "请求体必须为合法 JSON", 400)
    kind = body.get("kind")
    if kind not in {"official_notice", "management_registry", "web", "ugc_report",
                    "whu_public_notice"}:
        return _err("invalid_kind", "线索来源无效；影像候选请使用 from-vision 入口", 400)
    from api.road_clue_submission import ManagerClueSubmissionDependencies, submit_manager_clue

    return submit_manager_clue(
        body,
        identity,
        dependencies=ManagerClueSubmissionDependencies(
            ensure_network=_ensure_network,
            notice_edge_candidates=_notice_edge_candidates,
            create_clues=_create_clues,
            clue_public=_clue_public,
            notice_image_ref=_notice_image_ref,
            store_notice_image=_store_notice_image,
            clue_failure=_clue_failure,
            error_response=_err,
            success_response=_ok,
        ),
    )



def _vision_clue_blocker(clue: dict):
    """Re-check the image task at adoption time; return (message, status) or None."""
    if clue.get("kind") != "vision":
        return None
    flags = clue.get("vision_flags") or {}
    blocker = vision_flag_blocker(flags)
    if blocker is not None:
        return blocker.message, blocker.status
    job_id = clue.get("vision_job_id")
    try:
        job_id = str(uuid.UUID(str(job_id)))
    except (ValueError, TypeError, AttributeError):
        return "影像任务标识无效。", 409
    try:
        from storage import database, vision_repository
        database.initialize(current_app.config.get("DATABASE_URL"))
        job = vision_repository.get_job(current_app.config.get("DATABASE_URL"), job_id)
    except Exception:
        logger.exception("影像线索采纳前核对失败")
        raise ClueSourceUnavailable("影像任务暂时无法核对，请稍后重试")
    blocker = job_publication_blocker(job, clue.get("vision_candidate_index"))
    if blocker is not None:
        return blocker.message, blocker.status
    return None


@api_bp.route("/manager/clues/from-vision", methods=["POST"])
@api_bp.route("/manager/clues/from-vision", methods=["POST"])
def create_manager_vision_clue():
    auth_error = _require_admin()
    if auth_error:
        return auth_error
    identity = _admin_identity() or "unknown"
    body = request.get_json(silent=True)
    if not isinstance(body, dict):
        return _err("invalid_json", "请求体必须为合法 JSON", 400)
    candidate_index = body.get("candidate_index")
    if isinstance(candidate_index, bool) or not isinstance(candidate_index, int):
        return _err("invalid_candidate", "请明确选择影像候选编号", 400)
    from api.vision_candidate_clue_submission import (
        VisionCandidateClueDependencies, submit_vision_candidate_clue,
    )
    from api.vision_clue_draft import build_vision_clue_draft

    return submit_vision_candidate_clue(
        body.get("job_id"), candidate_index, identity,
        dependencies=VisionCandidateClueDependencies(
            ensure_network=_ensure_network,
            valid_review_only_candidate=_valid_review_only_candidate,
            parse_edge_ref=_parse_edge_ref,
            snap_to_edge=snap_to_edge,
            vision_suggested_edges_for_job=_vision_suggested_edges_for_job,
            vision_suggestion_error=_VisionSuggestionError,
            database_url=current_app.config.get("DATABASE_URL"),
            upload_root=Path(config.VISION_UPLOAD_DIR),
            max_event_age_seconds=config.VISION_MAX_EVENT_AGE_SECONDS,
            build_vision_clue_draft=build_vision_clue_draft,
            candidate_from_snap=_candidate_from_snap,
            vision_review_evidence=_vision_review_evidence,
            create_clues=_create_clues,
            clue_public=_clue_public,
            clue_failure=_clue_failure,
            error_response=_err,
            success_response=_ok,
        ),
    )



@api_bp.route("/manager/clues/<clue_id>", methods=["GET"])
def manager_clue_detail(clue_id):
    auth_error = _require_admin()
    if auth_error:
        return auth_error
    try:
        clue = road_clues.get_clue(clue_id)
        visible = _clue_public(clue, detail=True) if clue is not None else None
    except ClueStoreUnavailable as error:
        return _clue_failure(error)
    if clue is None:
        return _err("clue_not_found", "线索不存在", 404)
    return _ok({"clue": visible})


@api_bp.route("/manager/clues/<clue_id>/source-relationships", methods=["POST"])
def review_manager_clue_source_relationship(clue_id):
    auth_error = _require_admin()
    if auth_error:
        return auth_error
    body = request.get_json(silent=True)
    if not isinstance(body, dict):
        return _err("invalid_json", "请求体必须为合法 JSON", 400)
    try:
        road_clues.review_source_relationship(
            clue_id,
            body.get("other_clue_id"),
            status=body.get("status"),
            note=body.get("note"),
            actor=_admin_identity() or "unknown",
        )
        left = road_clues.get_clue(clue_id)
        right = road_clues.get_clue(str(body.get("other_clue_id") or ""))
        relationship = road_clues.source_relationships([left, right])[0]
    except KeyError:
        return _err("clue_not_found", "线索不存在", 404)
    except ClueStoreUnavailable as error:
        return _clue_failure(error)
    except (TypeError, ValueError) as error:
        return _err("invalid_source_relationship", str(error), 400)
    return _ok({"relationship": relationship})


@api_bp.route("/manager/clues/<clue_id>", methods=["PATCH"])
def patch_manager_clue_detail(clue_id):
    auth_error = _require_admin()
    if auth_error:
        return auth_error
    body = request.get_json(silent=True)
    identity = _admin_identity() or "unknown"
    return road_clue_candidate_update.update_manager_clue_candidates(
        clue_id,
        body,
        identity,
        dependencies=road_clue_candidate_update.RoadClueCandidateUpdateDependencies(
            get_clue=road_clues.get_clue,
            ensure_network=_ensure_network,
            parse_edge_ref=_parse_edge_ref,
            snap_to_edge=snap_to_edge,
            snap_max_dist_m=SNAP_MAX_DIST_M,
            candidate_from_snap=_candidate_from_snap,
            update_clue=road_clues.update_clue,
            clue_public=_clue_public,
            clue_failure=_clue_failure,
            clue_store_unavailable_error=ClueStoreUnavailable,
            error_response=_err,
            success_response=_ok,
        ),
    )


@api_bp.route("/manager/clues/<clue_id>/adopt", methods=["POST"])
def adopt_manager_clue(clue_id):
    auth_error = _require_admin()
    if auth_error:
        return auth_error
    identity = _admin_identity() or "unknown"
    body = request.get_json(silent=True)
    if not isinstance(body, dict):
        return _err("invalid_json", "请求体必须为合法 JSON", 400)
    try:
        options = parse_condition_adoption_options(body)
    except InvalidConditionAdoption as error:
        return _err(error.code, str(error), 400)
    return road_clue_adoption.adopt_road_clue(
        clue_id,
        body,
        identity,
        options,
        dependencies=road_clue_adoption.RoadClueAdoptionDependencies(
            ensure_network=_ensure_network,
            parse_edge_ref=_parse_edge_ref,
            snap_to_edge=snap_to_edge,
            snap_max_dist_m=SNAP_MAX_DIST_M,
            directional_corridor_edges=_directional_corridor_edges,
            binding_error_type=RoadConditionBindingError,
            road_binding_token=_road_binding_token,
            vision_clue_blocker=_vision_clue_blocker,
            condition_labels=CONDITION_LABELS,
            clue_public=_clue_public,
            clue_failure=_clue_failure,
            error_response=_err,
            success_response=_ok,
        ),
    )


@api_bp.route("/manager/clues/<clue_id>/reject", methods=["POST"])
def reject_manager_clue(clue_id):
    auth_error = _require_admin()
    if auth_error:
        return auth_error
    body = request.get_json(silent=True)
    if not isinstance(body, dict):
        return _err("invalid_json", "请求体必须为合法 JSON", 400)
    reason = str(body.get("reason") or "").strip()
    if not reason:
        return _err("missing_reason", "驳回线索必须填写依据", 400)
    try:
        clue = road_clues.update_clue(
            clue_id, {"status": "rejected", "review_note": reason[:1000]},
            actor=_admin_identity() or "unknown",
        )
    except KeyError:
        return _err("clue_not_found", "线索不存在", 404)
    except (ClueStoreUnavailable, ValueError) as error:
        return _clue_failure(error)
    return _ok({"clue": _clue_public(clue, detail=True)})
















def _public_vision_job(job: dict) -> dict:
    visible = {key: value for key, value in job.items()
               if key not in {"media_path", "sha256", "checkpoint"}}
    if visible.get("job_id"):
        visible["media_url"] = f"/api/manager/vision-jobs/{visible['job_id']}/media"
        stored_result = visible.get("result")
        if isinstance(stored_result, dict):
            # Frame-level overlays are fetched only when an administrator opens
            # a video preview. Avoid copying or returning them in status responses.
            result = {key: value for key, value in stored_result.items()
                      if key not in {"preview_frames", "preview_frame_interval_seconds"}}
            candidates = result.get("candidates")
            if isinstance(candidates, list):
                result["candidates"] = json.loads(json.dumps(candidates))
            visible["result"] = result
            candidates = result.get("candidates")
            if isinstance(candidates, list):
                for candidate_index, candidate in enumerate(candidates):
                    evidence = candidate.get("evidence") if isinstance(candidate, dict) else None
                    clips = evidence.get("clips") if isinstance(evidence, dict) else None
                    if not isinstance(clips, list):
                        continue
                    for clip_index, clip in enumerate(clips):
                        expected = f"{visible['job_id']}-evidence-c{candidate_index}-s{clip_index}.webm"
                        if isinstance(clip, dict) and clip.get("filename") == expected:
                            clip["media_url"] = (
                                f"/api/manager/vision-jobs/{visible['job_id']}/media"
                                f"?clip={candidate_index}:{clip_index}"
                            )
                            clip.pop("filename", None)
    return visible


def _purge_tombstoned_vision_jobs(database_url, jobs: list[dict]) -> int:
    """Retry physical cleanup without ever making an explicitly deleted job visible."""
    from storage import vision_repository

    upload_dir = Path(config.VISION_UPLOAD_DIR).resolve()
    removed_media_ids = []
    retry_ids = []
    pending_count = 0
    for job in jobs:
        job_id = str(job.get("job_id") or "")
        stored_path = str(job.get("media_path") or "")
        media_name = Path(stored_path)
        if (not job_id or not stored_path or media_name.is_absolute()
                or media_name.name != stored_path or stored_path in {".", ".."}):
            logger.error("拒绝清理不安全的影像存储路径: job_id=%s", job_id or "unknown")
            pending_count += 1
            if job_id:
                retry_ids.append(job_id)
            continue

        media_path = upload_dir / media_name
        if media_path.parent != upload_dir or media_path.is_symlink():
            logger.error("拒绝清理越界的影像存储路径: job_id=%s", job_id)
            pending_count += 1
            retry_ids.append(job_id)
            continue
        try:
            media_path.unlink(missing_ok=True)
            for clip_path in upload_dir.glob(f"{job_id}-evidence-c*-s*.webm"):
                if clip_path.parent == upload_dir and not clip_path.is_symlink():
                    clip_path.unlink(missing_ok=True)
        except OSError:
            logger.exception("删除影像文件失败，记录保持隐藏并等待重试: job_id=%s", job_id)
            pending_count += 1
            retry_ids.append(job_id)
            continue
        removed_media_ids.append(job_id)

    if removed_media_ids:
        finalized = vision_repository.finalize_delete_jobs(database_url, removed_media_ids)
        pending_count += max(0, len(removed_media_ids) - finalized)
        if finalized < len(removed_media_ids):
            retry_ids.extend(removed_media_ids)
    if retry_ids:
        vision_repository.mark_delete_retry_attempts(database_url, retry_ids)
    return pending_count


def _vision_inference_readiness(database_url=None) -> tuple[bool, bool, bool, bool]:
    import importlib.util

    weights_ready = bool(config.VISION_MODEL_PATH and Path(config.VISION_MODEL_PATH).is_file())
    dependencies_ready = all(
        importlib.util.find_spec(name)
        for name in ("onnxruntime", "numpy", "cv2", "PIL")
    )
    worker_ready = False
    if weights_ready and dependencies_ready:
        try:
            from storage import database, vision_repository
            database.initialize(database_url)
            worker_ready = vision_repository.has_ready_worker(database_url, role="operational")
        except Exception:
            logger.info("Vision worker is not ready or its heartbeat is unavailable", exc_info=True)
    return weights_ready and dependencies_ready and worker_ready, weights_ready, dependencies_ready, worker_ready


def _vision_worker_capabilities(database_url=None) -> dict:
    from storage import database, vision_repository

    try:
        database.initialize(database_url)
        workers = vision_repository.ready_worker_statuses(database_url)
        decoded = []
        for worker in workers:
            try:
                detail = json.loads(worker.get("status_detail") or "{}")
            except (TypeError, ValueError):
                continue
            if isinstance(detail, dict):
                decoded.append((worker.get("worker_role", "shared"), detail))
        operational = next((detail for role, detail in decoded if role in {"shared", "operational"}), {})
        trial = next((detail for role, detail in decoded if role in {"shared", "trial"} and (
            detail.get("trial_accident_supported") is True or detail.get("trial_flood_supported") is True
            or detail.get("trial_traffic_supported") is True
            or detail.get("flood_assistance_supported") is True)), {})
        return {**{key: value for key, value in operational.items() if not key.startswith("trial_")},
                **{key: value for key, value in trial.items()
                   if key.startswith(("trial_", "flood_assistance_"))}}
    except Exception:
        logger.info("Optional vision capability status is unavailable", exc_info=True)
        return {}


def _vision_submission_purpose(value):
    purpose = "operational" if value is None or value == "" else value
    if not isinstance(purpose, str) or purpose not in {"operational", "trial"}:
        return None, _err("invalid_vision_purpose", "影像任务类型无效。", 400)
    if purpose == "trial":
        capabilities = _vision_worker_capabilities(current_app.config.get("DATABASE_URL"))
        trial_model_ready = capabilities.get("trial_traffic_supported") is True or (
            config.VISION_TRIAL_ENABLED and (
                capabilities.get("trial_accident_supported") is True
                or capabilities.get("trial_flood_supported") is True
            )
        ) or _vision_flood_assistance_ready(capabilities)
        if not trial_model_ready:
            return None, _err("vision_trial_not_ready", "影像试用模型尚未就绪。", 503)
    return purpose, None


def _vision_trial_mode(purpose, value):
    mode, issue = vision_submission_policy.parse_trial_mode(purpose, value)
    if issue:
        return None, _err(issue.code, issue.message, issue.status)
    return mode, None


def _validate_trial_regions(purpose, regions, media_kind, trial_mode="legacy"):
    if purpose != "trial":
        return None
    capabilities = _vision_worker_capabilities(current_app.config.get("DATABASE_URL"))
    kinds = {region.get("kind") for region in regions or []}
    if trial_mode == "traffic":
        if capabilities.get("trial_traffic_supported") is not True:
            return _err("trial_traffic_not_ready", "公开影像人车识别尚未就绪。", 503)
        if not _vision_inference_readiness(current_app.config.get("DATABASE_URL"))[0]:
            return _err("vision_not_ready", "人车识别模型或工作进程尚未就绪。", 503)
        return None
    if trial_mode == "flood":
        if media_kind != "image":
            return _err("trial_image_required", "公开影像积水识别仅支持图片。", 400)
        if capabilities.get("trial_flood_supported") is not True:
            return _err("trial_flood_not_ready", "公开影像积水识别尚未就绪。", 503)
        if "road_surface" not in kinds and capabilities.get("trial_flood_automatic_supported") is not True:
            return _err("trial_region_required", "请圈选需要检查的路面。", 400)
        return None
    temporal = (capabilities.get("trial_accident_supported") is True and
                capabilities.get("trial_accident_media") == "video")
    flood_image_only = capabilities.get("trial_flood_media") == "image"
    if flood_image_only and media_kind == "video" and not temporal:
        return _err("trial_image_required", "当前积水模型只支持图片。", 400)
    if temporal and media_kind == "image" and capabilities.get("trial_flood_supported") is not True:
        return _err("trial_video_required", "当前事故试用模型只支持视频。", 400)
    usable = (temporal and media_kind == "video") or (not temporal and capabilities.get("trial_accident_supported") is True
              and bool(kinds & {"vehicle_lane", "road_surface"})) or (
        capabilities.get("trial_flood_supported") is True and "road_surface" in kinds)
    usable = usable or (media_kind == "image" and capabilities.get("trial_flood_supported") is True
                        and capabilities.get("trial_flood_automatic_supported") is True)
    if not usable:
        return _err("trial_region_required", "请圈选机动车道或路面；积水检查须圈选路面。", 400)
    return None


def _vision_optional_model_ready(path_key: str, enabled_key: str, capability_key: str,
                                 inference_ready: bool, worker_capabilities: dict) -> bool:
    model_path = getattr(config, path_key, "")
    release_key = capability_key.replace("_supported", "_release_status")
    return bool(
        getattr(config, enabled_key, False) and inference_ready
        and model_path and Path(model_path).is_file()
        and worker_capabilities.get(capability_key) is True
        and worker_capabilities.get(release_key) == "approved"
    )


def _vision_flood_assistance_ready(worker_capabilities: dict) -> bool:
    return bool(
        config.VISION_FLOOD_ENABLED
        and config.VISION_FLOOD_RELEASE_MODE == "assisted_review"
        and config.VISION_FLOOD_MODEL_PATH
        and Path(config.VISION_FLOOD_MODEL_PATH).is_file()
        and worker_capabilities.get("flood_assistance_supported") is True
        and worker_capabilities.get("flood_assistance_release_status") == "approved"
        and worker_capabilities.get("flood_assistance_model_id") == "doodleverse-floodnet-resunet-v7"
    )


def _file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _parse_flood_assistance_flag(value):
    requested, issue = vision_submission_policy.parse_flood_assistance_flag(value)
    if issue:
        return requested, _err(issue.code, issue.message, issue.status)
    return requested, None


def _validate_flood_assistance_request(requested, purpose, regions, media_kind,
                                       worker_capabilities):
    if not requested:
        return None
    if purpose != "operational":
        return _err("flood_assistance_operational_only", "积水辅助识别仅适用于校园巡查影像。", 400)
    if media_kind != "image":
        return _err("flood_assistance_image_only", "积水辅助识别仅支持单张图片。", 415)
    if not _vision_flood_assistance_ready(worker_capabilities):
        return _err("flood_assistance_not_ready", "积水辅助识别尚未就绪，请稍后重试。", 503)
    if (not any(region.get("kind") == "road_surface" for region in regions or [])
            and worker_capabilities.get("flood_assistance_automatic_supported") is not True):
        return _err("flood_automatic_not_ready", "自动积水识别暂未就绪，请稍后重试。", 503)
    return None


_tag_public_trial_mode = vision_submission_policy.tag_public_trial_mode
_tag_assisted_flood_regions = vision_submission_policy.tag_assisted_flood_regions


@api_bp.route("/manager/vision-scenes", methods=["GET"])
def manager_vision_scenes():
    auth_error = _require_admin()
    if auth_error:
        return auth_error
    try:
        from storage import database
        database_url = current_app.config.get("DATABASE_URL")
        database.initialize(database_url)
        scenes = vision_scene_repository.list_scenes(database_url)
        return _ok({"scenes": [_scene_public(scene) for scene in scenes]})
    except Exception:
        logger.exception("读取无人机观察场景失败")
        return _err("vision_scene_unavailable", "观察场景暂时无法读取。", 503)


@api_bp.route("/manager/vision-scenes", methods=["POST"])
def save_manager_vision_scene():
    auth_error = _require_admin()
    if auth_error:
        return auth_error
    body = request.get_json(silent=True)
    if body is None:
        body = {}
    from vision.scene_signature import normalize_signature
    scene_request, request_error = prepare_vision_scene_request(
        body,
        dependencies=VisionSceneRequestDependencies(
            error_response=_err,
            valid_anchor=_valid_scene_anchor,
            normalize_signature=normalize_signature,
            parse_regions=_parse_scene_regions,
            scene_error_type=_VisionSceneError,
            linked_region_kinds=_VISION_SCENE_LINKED_REGION_KINDS,
        ),
    )
    if request_error:
        return request_error
    name = scene_request["name"]
    update_scene_id = scene_request["update_scene_id"]
    anchor_gcj = scene_request["anchor_gcj"]
    signature = scene_request["signature"]
    regions = scene_request["regions"]
    linked_regions = scene_request["linked_regions"]
    camera_stabilized = scene_request["camera_stabilized"]
    from storage import database
    database_url = current_app.config.get("DATABASE_URL")
    try:
        database.initialize(database_url)
        existing = vision_scene_repository.list_scenes(database_url)
        if update_scene_id and not any(str(item.get("scene_id")) == update_scene_id for item in existing):
            return _err("vision_scene_not_found", "观察场景已删除，请刷新列表后重新保存。", 404)
        if any(str(item.get("scene_id")) != update_scene_id
               and str(item.get("name", "")).casefold() == name.casefold() for item in existing):
            return _err("vision_scene_name_conflict", "已有同名观察场景，请换一个名称或先删除旧场景。", 409)
        if linked_regions:
            graph, _ = _ensure_network()
            try:
                attach_scene_road_links(
                    linked_regions,
                    graph,
                    campus_bounds=config.WHU_BBOX,
                    max_snap_distance_m=SNAP_MAX_DIST_M,
                    snap_to_edge=snap_to_edge,
                )
            except VisionSceneRoadLinkError as error:
                return _err(error.code, str(error), error.status)
        if update_scene_id:
            scene = vision_scene_repository.update_scene(
                database_url, update_scene_id, name=name, anchor_gcj=anchor_gcj,
                camera_stabilized=camera_stabilized,
                frame_signature=signature, observation_regions=regions,
            )
            if not scene:
                return _err("vision_scene_not_found", "观察场景已删除，请刷新列表后重新保存。", 404)
        else:
            scene = vision_scene_repository.create_scene(
                database_url, name=name, created_by=_admin_identity() or "unknown",
                anchor_gcj=anchor_gcj, camera_stabilized=camera_stabilized,
                frame_signature=signature, observation_regions=regions,
            )
        return _ok({"scene": _scene_public(scene)}, status=200 if update_scene_id else 201)
    except Exception as error:
        from psycopg.errors import UniqueViolation
        if isinstance(error, UniqueViolation):
            return _err("vision_scene_name_conflict", "已有同名观察场景，请刷新列表或换一个名称。", 409)
        logger.exception("保存无人机观察场景失败")
        return _err("vision_scene_unavailable", "观察场景保存失败，请稍后重试。", 503)


@api_bp.route("/manager/vision-scenes/<scene_id>", methods=["DELETE"])
def delete_manager_vision_scene(scene_id):
    auth_error = _require_admin()
    if auth_error:
        return auth_error
    try:
        uuid.UUID(scene_id)
    except (ValueError, TypeError, AttributeError):
        return _err("vision_scene_not_found", "观察场景不存在。", 404)
    try:
        from storage import database
        database_url = current_app.config.get("DATABASE_URL")
        database.initialize(database_url)
        if not vision_scene_repository.delete_scene(database_url, scene_id):
            return _err("vision_scene_not_found", "观察场景不存在。", 404)
        return _ok({"deleted": True})
    except Exception:
        logger.exception("删除无人机观察场景失败")
        return _err("vision_scene_unavailable", "观察场景删除失败，请稍后重试。", 503)


def _vision_optional_model_status(path_key: str, enabled_key: str, capability_key: str,
                                  inference_ready: bool, worker_capabilities: dict) -> str:
    model_path = getattr(config, path_key, "")
    if not model_path:
        return "not_configured"
    if not getattr(config, enabled_key, False):
        return "disabled"
    if not Path(model_path).is_file():
        return "file_missing"
    if not inference_ready:
        return "worker_not_ready"
    release_key = capability_key.replace("_supported", "_release_status")
    release_status = worker_capabilities.get(release_key)
    if worker_capabilities.get(capability_key) is True:
        return "ready" if release_status == "approved" else "disabled"
    if release_status == "model_load_failed":
        return "load_failed"
    if release_status and release_status not in {"disabled", "approved"}:
        return "disabled"
    return "load_failed"


@api_bp.route("/manager/vision-status", methods=["GET"])
def manager_vision_status():
    auth_error = _require_admin()
    if auth_error:
        return auth_error
    inference_ready, weights_ready, dependencies_ready, worker_ready = _vision_inference_readiness(
        current_app.config.get("DATABASE_URL"),
    )
    worker_capabilities = _vision_worker_capabilities(current_app.config.get("DATABASE_URL"))
    flood_assistance_ready = _vision_flood_assistance_ready(worker_capabilities)
    payload = build_vision_status_payload(
        inference_ready=inference_ready,
        weights_ready=weights_ready,
        dependencies_ready=dependencies_ready,
        worker_ready=worker_ready,
        worker_capabilities=worker_capabilities,
        flood_assistance_ready=flood_assistance_ready,
        calibration=vision_calibration_status(),
        accident_recognition_supported=_vision_optional_model_ready(
            "VISION_ACCIDENT_MODEL_PATH", "VISION_ACCIDENT_ENABLED",
            "accident_recognition_supported", inference_ready, worker_capabilities,
        ),
        flood_segmentation_supported=_vision_optional_model_ready(
            "VISION_FLOOD_MODEL_PATH", "VISION_FLOOD_ENABLED",
            "flood_segmentation_supported", inference_ready, worker_capabilities,
        ),
        accident_status=_vision_optional_model_status(
            "VISION_ACCIDENT_MODEL_PATH", "VISION_ACCIDENT_ENABLED",
            "accident_recognition_supported", inference_ready, worker_capabilities,
        ),
        flood_status=_vision_optional_model_status(
            "VISION_FLOOD_MODEL_PATH", "VISION_FLOOD_ENABLED",
            "flood_segmentation_supported", inference_ready, worker_capabilities,
        ),
    )
    return _ok(payload)


@api_bp.route("/manager/vision-uploads", methods=["POST"])
def start_manager_vision_upload():
    auth_error = _require_admin()
    if auth_error:
        return auth_error
    body = request.get_json(silent=True)
    if body is None:
        body = {}
    database_url = current_app.config.get("DATABASE_URL")
    parsed, request_error = prepare_resumable_vision_upload(
        body,
        dependencies=ResumableVisionUploadDependencies(
            database_url=database_url,
            video_extensions=_VISION_VIDEO_EXTENSIONS,
            max_video_bytes=config.VISION_MAX_VIDEO_BYTES,
            chunk_bytes=config.VISION_CHUNK_BYTES,
            campus_bounds=config.WHU_BBOX,
            error_response=_err,
            flood_assistance_flag=_parse_flood_assistance_flag,
            inference_readiness=_vision_inference_readiness,
            submission_purpose=_vision_submission_purpose,
            trial_mode=_vision_trial_mode,
            secure_filename=secure_filename,
            parse_capture_time=_parse_vision_capture_time,
            parse_capture_provenance=_parse_vision_capture_provenance,
            initialize_database=_initialize_vision_database,
            scene_exists=lambda url, scene_id: bool(
                vision_scene_repository.get_scene(url, scene_id)
            ),
            parse_scene_regions=_parse_scene_regions,
            parse_observation_regions=_parse_vision_observation_regions,
            validate_trial_regions=_validate_trial_regions,
            tag_trial_mode=_tag_public_trial_mode,
            parse_camera_pose=_parse_vision_camera_pose,
        ),
    )
    if request_error:
        return request_error
    try:
        metadata = {
            "filename": parsed["safe_name"][:180],
            "extension": parsed["extension"],
            "size": parsed["size"],
            "anchor_gcj": parsed["anchor_gcj"],
            "camera_stabilized": parsed["camera_stabilized"],
            "captured_at": (
                parsed["captured_at"].timestamp() if parsed["captured_at"] else None
            ),
            "purpose": parsed["purpose"],
            "capture_time_source": parsed["capture_time_source"],
            "capture_timezone": parsed["capture_timezone"],
            "observation_regions": parsed["observation_regions"],
            "camera_pose": parsed["camera_pose"],
            "scene_id": parsed["scene_id"],
            "created_by": _admin_identity() or "unknown",
        }
        upload = create_vision_upload_session(
            metadata,
            upload_dir=Path(config.VISION_UPLOAD_DIR),
            chunk_size=config.VISION_CHUNK_BYTES,
        )
        return _ok(upload, status=201)
    except OSError:
        logger.exception("影像续传会话初始化失败")
        return _err("vision_upload_unavailable", "无法创建视频上传任务，请稍后重试。", 503)


@api_bp.route("/manager/vision-uploads/<upload_id>", methods=["GET"])
def manager_vision_upload_status(upload_id):
    auth_error = _require_admin()
    if auth_error:
        return auth_error
    try:
        return _ok(get_vision_upload_status(upload_id))
    except VisionUploadSessionError as error:
        return _err(error.code, str(error), error.status)
    except OSError:
        logger.exception("读取影像续传状态失败")
        return _err("vision_upload_unavailable", "暂时无法读取视频上传进度，请稍后重试。", 503)


@api_bp.route("/manager/vision-uploads/<upload_id>/chunks", methods=["PUT"])
def append_manager_vision_upload_chunk(upload_id):
    auth_error = _require_admin()
    if auth_error:
        return auth_error
    session_dir = _vision_upload_session_dir(upload_id)
    if session_dir is None or not session_dir.is_dir():
        return _err("upload_not_found", "视频续传任务不存在或已过期，请重新选择视频。", 404)
    try:
        requested_offset = int(request.headers.get("Upload-Offset", "-1"))
    except (TypeError, ValueError):
        return _err("invalid_upload_offset", "视频分块位置无效。", 400)
    try:
        return _ok(append_vision_upload_chunk(
            upload_id,
            requested_offset=requested_offset,
            content_length=request.content_length,
            stream=request.stream,
        ))
    except VisionUploadSessionError as error:
        return _err(error.code, str(error), error.status)
    except OSError:
        logger.exception("写入视频分块失败")
        return _err("vision_upload_unavailable", "保存视频分块失败，请重试当前上传。", 503)


@api_bp.route("/manager/vision-uploads/<upload_id>/complete", methods=["POST"])
def complete_manager_vision_upload(upload_id):
    auth_error = _require_admin()
    if auth_error:
        return auth_error
    session_dir = _vision_upload_session_dir(upload_id)
    if session_dir is None or not session_dir.is_dir():
        return _err("upload_not_found", "视频续传任务不存在或已过期，请重新选择视频。", 404)
    completed_job = None
    try:
        with _lock_vision_upload(session_dir):
            metadata = _read_vision_upload(session_dir)
            if not metadata:
                return _err("upload_not_found", "视频续传任务不存在或已过期，请重新选择视频。", 404)
            if time.time() - float(metadata.get("updated_at", 0)) > _VISION_UPLOAD_TTL_SECONDS:
                return _err("upload_expired", "视频续传任务已过期，请重新选择视频。", 410)
            if metadata.get("completed_job"):
                return _ok({"job": metadata["completed_job"]}, status=202)
            purpose, purpose_error = _vision_submission_purpose(metadata.get("purpose"))
            if purpose_error:
                return purpose_error
            if int(metadata.get("offset", 0)) != int(metadata.get("size", -1)):
                return _err("upload_incomplete", "视频尚未上传完整，请继续上传后再提交分析。", 409)
            part_path = session_dir / "upload.part"
            if not part_path.is_file() or part_path.stat().st_size != int(metadata["size"]):
                return _err("upload_data_unavailable", "视频文件不完整，请重新上传。", 409)
            from storage import database, vision_repository
            completed_job = vision_job_submission.submit_completed_video_upload(
                session_dir,
                metadata,
                purpose,
                dependencies=VideoUploadSubmissionDependencies(
                    upload_dir=Path(config.VISION_UPLOAD_DIR).resolve(),
                    database_url=current_app.config.get("DATABASE_URL"),
                    initialize_database=database.initialize,
                    create_job=vision_repository.create_job,
                    resolve_scene=_resolve_vision_scene,
                    prepare_camera_pose=_prepare_vision_camera_pose,
                    new_job_id=uuid.uuid4,
                    move_file=os.replace,
                    video_header_valid=_vision_video_header_valid,
                ),
            )
            public_job = json.loads(current_app.json.dumps(_public_vision_job(completed_job)))
            metadata["completed_job"] = public_job
            metadata["updated_at"] = time.time()
            try:
                _write_vision_upload(session_dir, metadata)
            except OSError:
                # The queued job and media are already durable. Keep the successful
                # response even if the small resumable-session marker cannot be updated.
                logger.exception("影像任务已入队，但无法保存上传完成标记")
        return _ok({"job": _public_vision_job(completed_job)}, status=202)
    except _VisionSceneError as error:
        logger.info("视频未通过观察场景复用校验: %s", error.code)
        return _err(error.code, str(error), error.status)
    except ValueError as error:
        return _err("invalid_media", str(error), 400)
    except RuntimeError:
        logger.exception("影像任务存储不可用")
        return _err("vision_storage_unavailable", "影像任务暂时不可用，请稍后重试。", 503)
    except OSError:
        logger.exception("完成视频上传失败")
        return _err("vision_upload_unavailable", "完成视频上传失败，请重试。", 503)
    except Exception:
        logger.exception("影像任务入队失败")
        return _err("vision_enqueue_failed", "影像任务暂时无法入队，请稍后重试。", 503)


@api_bp.route("/manager/vision-jobs", methods=["GET"])
def manager_vision_jobs():
    auth_error = _require_admin()
    if auth_error:
        return auth_error
    try:
        from storage import database, vision_repository
        database.initialize(current_app.config.get("DATABASE_URL"))
        database_url = current_app.config.get("DATABASE_URL")
        pending_deletions = vision_repository.list_pending_deletions(database_url, limit=200)
        if pending_deletions:
            _purge_tombstoned_vision_jobs(database_url, pending_deletions)
        try:
            limit = int(request.args.get("limit", "50"))
        except (TypeError, ValueError):
            return _err("invalid_limit", "limit 必须是 1 到 200 之间的整数。", 400)
        if not 1 <= limit <= 200:
            return _err("invalid_limit", "limit 必须是 1 到 200 之间的整数。", 400)
        items = vision_repository.list_jobs(current_app.config.get("DATABASE_URL"), limit=limit)
        return _ok({"jobs": [_public_vision_job(item) for item in items]})
    except RuntimeError:
        logger.exception("影像任务列表存储不可用")
        return _err("vision_storage_unavailable", "影像任务暂时不可用，请稍后重试。", 503)


@api_bp.route("/manager/vision-jobs", methods=["POST"])
def submit_manager_vision_job():
    auth_error = _require_admin()
    if auth_error:
        return auth_error
    from api.vision_upload_request import (
        VisionUploadRequestDependencies, validate_vision_upload_request,
    )

    parsed, request_error = validate_vision_upload_request(
        request.form,
        request.files.get("media"),
        dependencies=VisionUploadRequestDependencies(
            database_url=current_app.config.get("DATABASE_URL"),
            image_extensions=_VISION_IMAGE_EXTENSIONS,
            video_extensions=_VISION_VIDEO_EXTENSIONS,
            campus_bounds=config.WHU_BBOX,
            error_response=_err,
            submission_purpose=_vision_submission_purpose,
            trial_mode=_vision_trial_mode,
            flood_assistance_flag=_parse_flood_assistance_flag,
            worker_capabilities=_vision_worker_capabilities,
            flood_assistance_ready=_vision_flood_assistance_ready,
            inference_readiness=_vision_inference_readiness,
            secure_filename=secure_filename,
            parse_capture_time=_parse_vision_capture_time,
            parse_capture_provenance=_parse_vision_capture_provenance,
            initialize_database=_initialize_vision_database,
            scene_exists=lambda database_url, scene_id: bool(
                vision_scene_repository.get_scene(database_url, scene_id)
            ),
            parse_scene_regions=_parse_scene_regions,
            parse_observation_regions=_parse_vision_observation_regions,
            validate_trial_regions=_validate_trial_regions,
            validate_flood_assistance_request=_validate_flood_assistance_request,
        ),
    )
    if request_error:
        return request_error
    purpose = parsed["purpose"]
    trial_mode = parsed["trial_mode"]
    flood_assistance = parsed["flood_assistance"]
    uploaded = parsed["uploaded"]
    safe_name = parsed["safe_name"]
    extension = parsed["extension"]
    image_extensions = parsed["image_extensions"]
    video_extensions = parsed["video_extensions"]
    captured_at = parsed["captured_at"]
    capture_time_source = parsed["capture_time_source"]
    capture_timezone = parsed["capture_timezone"]
    scene_id = parsed["scene_id"]
    observation_regions = parsed["observation_regions"]
    anchor_gcj = parsed["anchor_gcj"]
    try:
        from storage import database, vision_repository
        job = vision_job_submission.submit_uploaded_vision_job(
            uploaded.stream,
            safe_name=safe_name,
            extension=extension,
            purpose=purpose,
            trial_mode=trial_mode,
            flood_assistance=flood_assistance,
            captured_at=captured_at,
            capture_time_source=capture_time_source,
            capture_timezone=capture_timezone,
            scene_id=scene_id,
            observation_regions=observation_regions,
            anchor_gcj=anchor_gcj,
            camera_stabilized=parsed["camera_stabilized"],
            camera_pose=parsed["camera_pose"],
            dependencies=vision_job_submission.DirectVisionJobSubmissionDependencies(
                upload_dir=Path(config.VISION_UPLOAD_DIR),
                database_url=current_app.config.get("DATABASE_URL"),
                max_media_bytes=config.VISION_MAX_MEDIA_BYTES,
                image_extensions=frozenset(image_extensions),
                video_extensions=frozenset(video_extensions),
                store_media=store_uploaded_vision_media,
                initialize_database=database.initialize,
                resolve_scene=_resolve_vision_scene,
                tag_assisted_regions=_tag_assisted_flood_regions,
                tag_trial_mode=_tag_public_trial_mode,
                create_job=vision_repository.create_job,
                admin_identity=_admin_identity,
                prepare_camera_pose=_prepare_vision_camera_pose,
            ),
        )
        return _ok({"job": _public_vision_job(job)}, status=202)
    except _VisionSceneError as error:
        return _err(error.code, str(error), error.status)
    except vision_job_submission.FloodAssistanceAnchorRequired as error:
        return _err("flood_assistance_anchor_required", str(error), 400)
    except OverflowError:
        return _err("media_too_large", f"文件超过 {round(config.VISION_MAX_MEDIA_BYTES / (1024 * 1024))} MB。", 413)
    except ValueError as error:
        return _err("invalid_media", str(error), 400)
    except RuntimeError:
        logger.exception("影像任务存储不可用")
        return _err("vision_storage_unavailable", "影像任务暂时不可用，请稍后重试。", 503)
    except Exception:
        logger.exception("影像任务入队失败")
        return _err("vision_enqueue_failed", "影像任务暂时无法入队，请稍后重试。", 503)


@api_bp.route("/manager/vision-jobs/<job_id>", methods=["GET", "DELETE"])
def manager_vision_job(job_id):
    auth_error = _require_admin()
    if auth_error:
        return auth_error
    try:
        uuid.UUID(job_id)
        from storage import database, vision_repository
        database.initialize(current_app.config.get("DATABASE_URL"))
        if request.method == "DELETE":
            database_url = current_app.config.get("DATABASE_URL")
            jobs = vision_repository.begin_delete_jobs(database_url, job_id)
            if not jobs:
                return _ok({"deleted": True, "already_deleted": True})
            pending_count = _purge_tombstoned_vision_jobs(database_url, jobs)
            if pending_count:
                return _ok(
                    {"deleted": True, "job_id": job_id, "deleted_count": len(jobs),
                     "cleanup_pending": True, "cleanup_pending_count": pending_count},
                    status=202,
                )
            return _ok({"deleted": True, "job_id": job_id, "deleted_count": len(jobs)})
        job = vision_repository.get_job(current_app.config.get("DATABASE_URL"), job_id)
    except (ValueError, RuntimeError) as error:
        if isinstance(error, ValueError):
            return _err("invalid_job_id", "影像任务标识无效。", 400)
        logger.exception("影像任务读取失败")
        return _err("vision_storage_unavailable", "影像任务暂时不可用，请稍后重试。", 503)
    if not job:
        return _err("job_not_found", "影像任务不存在。", 404)
    return _ok({"job": _public_vision_job(job)})


def _vision_suggested_edges_for_job(job: dict, G) -> dict:
    """Shared road-candidate suggestion used by the preview and clue endpoints."""
    anchor = job.get("anchor_gcj")
    if not isinstance(anchor, dict) or "lng" not in anchor or "lat" not in anchor:
        anchor = None
    camera_pose = job.get("camera_pose")
    mode = getattr(config, "VISION_AUTO_LOCALIZATION", "off")
    if mode not in {"nominal", "calibrated"}:
        if anchor is None:
            raise _VisionSuggestionError(
                "suggestion_anchor_missing", "该影像未标注校园位置，无法推荐路段。", 400)
        try:
            lng = float(anchor["lng"])
            lat = float(anchor["lat"])
        except (TypeError, ValueError):
            raise _VisionSuggestionError(
                "suggestion_anchor_missing", "该影像未标注校园位置，无法推荐路段。", 400) from None
        try:
            return {"suggested_edges": [
                {**item, "score": 0.0, "basis": "radius_only"}
                for item in nearest_edges(G, lng, lat)
            ], "basis": "radius_only", "auto_localization": "off",
                "anchor_source": "manual", "pose_source": None,
                "calibration_status": "nominal", "calibration_residual_m": None}
        except Exception:
            logger.exception("邻近道路建议失败")
            raise _VisionSuggestionError(
                "road_suggestions_unavailable", "邻近道路暂时不可用，请重试。", 503) from None
    if anchor is None and not isinstance(camera_pose, dict):
        raise _VisionSuggestionError(
            "suggestion_anchor_missing", "该影像没有姿态或位置信息，请先标注校园区域。", 400)
    result_data = job.get("result") if isinstance(job.get("result"), dict) else {}
    media = result_data.get("media") if isinstance(result_data.get("media"), dict) else None
    candidates = result_data.get("candidates")
    profile = resolve_camera_profile()
    calibration = vision_calibration_status(profile)
    try:
        result = score_suggested_edges(
            G, anchor, camera_pose=camera_pose, media=media, candidates=candidates,
            camera_profile=profile, calibration=calibration,
        )
    except ValueError as error:
        if "anchor or camera pose required" in str(error):
            raise _VisionSuggestionError(
                "suggestion_anchor_missing", "该影像没有姿态或位置信息，请先标注校园区域。", 400) from None
        logger.exception("影像道路建议参数无效")
        raise _VisionSuggestionError(
            "road_suggestions_unavailable", "邻近道路暂时不可用，请重试。", 503) from None
    except Exception:
        logger.exception("影像道路建议失败")
        raise _VisionSuggestionError(
            "road_suggestions_unavailable", "邻近道路暂时不可用，请重试。", 503) from None
    result["auto_localization"] = mode
    return result


@api_bp.route("/manager/vision-jobs/<job_id>/suggested-edges", methods=["GET"])
def manager_vision_suggested_edges(job_id):
    auth_error = _require_admin()
    if auth_error:
        return auth_error
    try:
        uuid.UUID(job_id)
        from storage import database, vision_repository
        database.initialize(current_app.config.get("DATABASE_URL"))
        job = vision_repository.get_job(current_app.config.get("DATABASE_URL"), job_id)
    except ValueError:
        return _err("invalid_job_id", "影像任务标识无效。", 400)
    except Exception:
        logger.exception("读取影像建议路段失败")
        return _err("vision_storage_unavailable", "影像任务暂时不可用，请稍后重试。", 503)
    if not job:
        return _err("job_not_found", "影像任务不存在。", 404)
    G, err = _ensure_network()
    if err is not None:
        return err
    try:
        result = _vision_suggested_edges_for_job(job, G)
    except _VisionSuggestionError as error:
        return _err(error.code, str(error), error.status)
    return _ok(result)


@api_bp.route("/manager/vision-jobs/<job_id>/preview-frames", methods=["GET"])
def manager_vision_preview_frames(job_id):
    auth_error = _require_admin()
    if auth_error:
        return auth_error
    try:
        uuid.UUID(job_id)
        from storage import database, vision_repository
        database.initialize(current_app.config.get("DATABASE_URL"))
        job = vision_repository.get_job(current_app.config.get("DATABASE_URL"), job_id)
    except ValueError:
        return _err("invalid_job_id", "影像任务标识无效。", 400)
    except Exception:
        logger.exception("读取视频抽样检测框失败")
        return _err("vision_storage_unavailable", "视频检测框暂时无法读取，请稍后重试。", 503)
    if not job:
        return _err("job_not_found", "影像任务不存在。", 404)
    if job.get("media_kind") != "video":
        return _err("preview_frames_unavailable", "只有视频任务包含按时间抽样的检测框。", 409)
    result = job.get("result") if isinstance(job.get("result"), dict) else {}
    media = result.get("media") if isinstance(result.get("media"), dict) else {}
    frames = result.get("preview_frames")
    previews = []
    for frame in frames[:180] if isinstance(frames, list) else []:
        if not isinstance(frame, dict):
            continue
        when = frame.get("time_seconds")
        detections = frame.get("detections")
        if (isinstance(when, bool) or not isinstance(when, (int, float))
                or not math.isfinite(float(when)) or not isinstance(detections, list)):
            continue
        previews.append({
            "time_seconds": round(float(when), 3),
            "detections": [
                {
                    "label": item["label"],
                    "box": item["box"],
                    "confidence": item["confidence"],
                    **({"track_id": item["track_id"]} if item.get("track_id") is not None else {}),
                }
                for item in detections[:80]
                if isinstance(item, dict)
                and isinstance(item.get("label"), str)
                and isinstance(item.get("box"), list) and len(item["box"]) == 4
                and isinstance(item.get("confidence"), (int, float))
                and not isinstance(item.get("confidence"), bool)
                and all(isinstance(value, (int, float)) and not isinstance(value, bool)
                        and math.isfinite(float(value)) and 0 <= value <= 1
                        for value in item["box"])
                and math.isfinite(float(item["confidence"]))
                and 0 <= item["confidence"] <= 1
            ],
        })
    interval = result.get("preview_frame_interval_seconds", 1.0)
    if (isinstance(interval, bool) or not isinstance(interval, (int, float))
            or not math.isfinite(float(interval)) or interval <= 0):
        interval = 1.0
    return _ok({
        "media": {"width": media.get("width"), "height": media.get("height")},
        "preview_frame_interval_seconds": round(float(interval), 3),
        "preview_frames": previews,
    })


@api_bp.route("/manager/vision-jobs/<job_id>/cancel", methods=["POST"])
def cancel_manager_vision_job(job_id):
    auth_error = _require_admin()
    if auth_error:
        return auth_error
    try:
        uuid.UUID(job_id)
        from storage import database, vision_repository
        database.initialize(current_app.config.get("DATABASE_URL"))
        result = vision_repository.request_cancel_job(current_app.config.get("DATABASE_URL"), job_id)
    except ValueError:
        return _err("invalid_job_id", "影像任务标识无效。", 400)
    except Exception:
        logger.exception("取消影像任务失败")
        return _err("vision_storage_unavailable", "影像任务暂时不可用，请稍后重试。", 503)
    if not result:
        return _err("job_not_cancellable", "任务已结束或不存在，无法取消。", 409)
    return _ok({"job": result})


@api_bp.route("/manager/vision-jobs/<job_id>/retry", methods=["POST"])
def retry_manager_vision_job(job_id):
    auth_error = _require_admin()
    if auth_error:
        return auth_error
    try:
        uuid.UUID(job_id)
        from storage import database, vision_repository
        database.initialize(current_app.config.get("DATABASE_URL"))
        result = vision_repository.retry_job(current_app.config.get("DATABASE_URL"), job_id)
    except ValueError:
        return _err("invalid_job_id", "影像任务标识无效。", 400)
    except Exception:
        logger.exception("重新排队影像任务失败")
        return _err("vision_storage_unavailable", "影像任务暂时不可用，请稍后重试。", 503)
    if not result:
        return _err("job_not_retryable", "只有失败或已取消的任务可以重新排队。", 409)
    return _ok({"job": result})


@api_bp.route("/manager/vision-jobs/<job_id>/media", methods=["GET"])
def manager_vision_media(job_id):
    auth_error = _require_admin()
    if auth_error:
        return auth_error
    try:
        uuid.UUID(job_id)
        from storage import database, vision_repository
        database.initialize(current_app.config.get("DATABASE_URL"))
        job = vision_repository.get_job(current_app.config.get("DATABASE_URL"), job_id)
    except (ValueError, RuntimeError) as error:
        if isinstance(error, ValueError):
            return _err("invalid_job_id", "影像任务标识无效。", 400)
        logger.exception("影像媒体读取失败")
        return _err("vision_storage_unavailable", "影像任务暂时不可用，请稍后重试。", 503)
    if not job:
        return _err("job_not_found", "影像任务不存在。", 404)
    root = Path(config.VISION_UPLOAD_DIR).resolve()
    clip_query = request.args.get("clip")
    if clip_query is not None:
        match = re.fullmatch(r"(\d{1,4}):(\d{1,2})", clip_query)
        if not match:
            return _err("media_not_found", "影像证据片段不存在。", 404)
        candidate_index, clip_index = map(int, match.groups())
        candidates = (job.get("result") or {}).get("candidates")
        try:
            clips = candidates[candidate_index]["evidence"]["clips"]
            clip = clips[clip_index]
        except (IndexError, KeyError, TypeError):
            return _err("media_not_found", "影像证据片段不存在。", 404)
        expected_name = (
            f"{str(uuid.UUID(job_id))}-evidence-c{candidate_index}-s{clip_index}.webm"
        )
        if not isinstance(clip, dict) or clip.get("filename") != expected_name:
            return _err("media_not_found", "影像证据片段不存在。", 404)
        path = (root / expected_name).resolve()
        if path.parent != root or path.is_symlink() or not path.is_file():
            return _err("media_not_found", "影像证据片段不存在。", 404)
        return send_file(path, mimetype="video/webm", as_attachment=False,
                         download_name=f"vision-evidence-{candidate_index}-{clip_index}.webm")

    stored_name = str(job.get("media_path") or "")
    if not stored_name or Path(stored_name).name != stored_name:
        return _err("media_not_found", "影像文件不存在。", 404)
    path = root / stored_name
    if path.parent != root or path.is_symlink() or not path.is_file():
        return _err("media_not_found", "影像文件不存在。", 404)
    return send_file(path, mimetype=mimetypes.guess_type(job["original_name"])[0],
                     as_attachment=False, download_name=job["original_name"])


@api_bp.route("/manager/vision-jobs/<job_id>/trial-feedback", methods=["POST"])
def add_manager_vision_trial_feedback(job_id):
    auth_error = _require_admin()
    if auth_error:
        return auth_error
    body = request.get_json(silent=True)
    if not isinstance(body, dict):
        return _err("invalid_feedback", "请填写漏检类型和说明。", 400)
    kind = body.get("kind")
    note = str(body.get("note") or "").strip()
    time_seconds = body.get("time_seconds")
    if kind not in ("possible_accident", "possible_flooding") or not 8 <= len(note) <= 1000:
        return _err("invalid_feedback", "请选择事故或积水，并填写 8 至 1000 字说明。", 400)
    if time_seconds is not None and (isinstance(time_seconds, bool)
            or not isinstance(time_seconds, (int, float)) or not math.isfinite(time_seconds)
            or time_seconds < 0):
        return _err("invalid_feedback_time", "时间应为不小于零的秒数。", 400)
    try:
        uuid.UUID(job_id)
        from storage import database, vision_repository
        database.initialize(current_app.config.get("DATABASE_URL"))
        result = vision_repository.add_trial_feedback(
            current_app.config.get("DATABASE_URL"), job_id, kind=kind, note=note,
            recorded_by=_admin_identity() or "unknown", time_seconds=time_seconds,
        )
    except ValueError:
        return _err("invalid_job_id", "影像任务标识无效。", 400)
    except Exception:
        logger.exception("记录试用影像漏检失败")
        return _err("vision_storage_unavailable", "记录暂时无法保存，请重试。", 503)
    if not result:
        return _err("trial_feedback_unavailable", "只有已完成的试用影像可以补充漏检。", 409)
    return _ok({"job": result})


@api_bp.route("/manager/vision-jobs/<job_id>/review", methods=["POST"])
def review_manager_vision_job(job_id):
    auth_error = _require_admin()
    if auth_error:
        return auth_error
    body = request.get_json(silent=True) or {}
    review_status = body.get("status")
    if review_status not in {"confirmed", "dismissed"}:
        return _err("invalid_review", "审核状态只能为 confirmed 或 dismissed。", 400)
    try:
        uuid.UUID(job_id)
    except ValueError:
        return _err("invalid_job_id", "影像任务标识无效。", 400)
    try:
        from storage import database, vision_repository
        database.initialize(current_app.config.get("DATABASE_URL"))
        existing_job = vision_repository.get_job(current_app.config.get("DATABASE_URL"), job_id)
    except RuntimeError:
        logger.exception("影像审核存储不可用")
        return _err("vision_storage_unavailable", "影像任务暂时不可用，请稍后重试。", 503)
    if (not existing_job or existing_job.get("status") != "needs_review"
            or existing_job.get("review_status") is not None):
        return _err("job_not_reviewable", "任务不存在，或当前状态不可审核。", 409)

    review_note = str(body.get("note") or "").strip()
    if len(review_note) < 8 or len(review_note) > 1000:
        return _err("review_note_required", "请填写影像复核依据（8 至 1000 字）。", 400)
    candidate_index = body.get("candidate_index")
    if review_status == "confirmed" and (
        isinstance(candidate_index, bool) or not isinstance(candidate_index, int)
        or candidate_index < 0
    ):
        return _err("invalid_candidate", "请选择要确认的具体影像候选。", 400)
    if review_status == "dismissed":
        candidate_index = None
    try:
        if review_status == "confirmed":
            candidates = (existing_job.get("result") or {}).get("candidates")
            if (not isinstance(candidates, list)
                    or candidate_index >= len(candidates)
                    or not _valid_review_only_candidate(candidates[candidate_index])):
                return _err("vision_candidate_invalid", "影像候选记录无效。", 409)
        result = vision_repository.review_job(
            current_app.config.get("DATABASE_URL"), job_id,
            review_status=review_status,
            review_note=review_note,
            reviewed_by=_admin_identity() or "unknown",
            candidate_index=candidate_index,
        )
    except (ValueError, RuntimeError) as error:
        if isinstance(error, ValueError):
            return _err("invalid_job_id", "影像任务标识无效。", 400)
        logger.exception("影像审核存储不可用")
        return _err("vision_storage_unavailable", "影像任务暂时不可用，请稍后重试。", 503)
    if not result:
        return _err("job_not_reviewable", "任务不存在，或当前状态不可审核。", 409)
    return _ok({"job": result})


@api_bp.route("/manager/vision-jobs/<job_id>/candidates/<int:candidate_index>/review", methods=["POST"])
def review_manager_vision_candidate(job_id, candidate_index):
    auth_error = _require_admin()
    if auth_error:
        return auth_error
    body = request.get_json(silent=True) or {}
    review_status = body.get("status")
    if review_status not in {"confirmed", "dismissed"}:
        return _err("invalid_review", "审核状态只能是确认或排除。", 400)
    review_note = str(body.get("note") or "").strip()
    if len(review_note) < 8 or len(review_note) > 1000:
        return _err("review_note_required", "请填写影像复核依据（8 至 1000 字）。", 400)
    try:
        uuid.UUID(job_id)
        from storage import database, vision_repository
        database.initialize(current_app.config.get("DATABASE_URL"))
        job = vision_repository.get_job(current_app.config.get("DATABASE_URL"), job_id)
        candidates = (job.get("result") or {}).get("candidates") if job else None
        if (not isinstance(candidates, list) or candidate_index >= len(candidates)
                or not _valid_review_only_candidate(candidates[candidate_index])):
            return _err("vision_candidate_invalid", "影像候选记录无效。", 409)
        result = vision_repository.review_candidate(
            current_app.config.get("DATABASE_URL"), job_id,
            candidate_index=candidate_index, review_status=review_status,
            review_note=review_note, reviewed_by=_admin_identity() or "unknown",
        )
    except ValueError:
        return _err("invalid_job_id", "影像任务标识无效。", 400)
    except Exception:
        logger.exception("独立复核影像候选失败")
        return _err("vision_storage_unavailable", "影像任务暂时不可用，请稍后重试。", 503)
    if not result:
        return _err("candidate_already_reviewed", "候选已复核、任务已结束或索引无效，请刷新任务列表。", 409)
    return _ok({"job": result})


# ===== 行为埋点（P4：用户画像学习 + 产品观测）=====

_TELEMETRY_PATH = Path(__file__).parent.parent / "data" / "telemetry.jsonl"
_ROUTE_SIGNAL_EVENTS = {
    "route_shown", "strategy_selected", "strategy_abandoned",
    "navigation_started", "navigation_completed",
}
_TELEMETRY_EVENTS = {
    *_ROUTE_SIGNAL_EVENTS, "candidate_click",
    "clarify_answer", "chat", "error",
}


@api_bp.route("/telemetry", methods=["POST"])
def telemetry():
    """POST /api/telemetry — 前端行为埋点。

    路线信号必须同时携带 route_id、strategy、strategy_source、applied_weights。
    曝光和策略点选只作统计；只有显式休闲策略开始/完成导航才更新画像。
    所有事件追加写入 data/telemetry.jsonl 供离线分析。
    埋点是锦上添花：任何失败都返回 ok，绝不影响前端主流程。
    """
    body = request.get_json(silent=True) or {}
    uid = body.get("uid") or body.get("whu_uid")
    event = body.get("event")

    if not uid or event not in _TELEMETRY_EVENTS:
        return _ok({"recorded": False})

    if event in _ROUTE_SIGNAL_EVENTS:
        route_id = body.get("route_id")
        strategy = body.get("strategy")
        strategy_source = body.get("strategy_source")
        weights = body.get("applied_weights")
        if not all(isinstance(value, str) and value for value in (
            route_id, strategy, strategy_source,
        )) or not isinstance(weights, dict):
            return _ok({"recorded": False})

    record = {
        "ts": time.time(),
        "uid": uid,
        "event": event,
        "payload": {k: v for k, v in body.items() if k not in ("uid", "whu_uid", "event")},
    }
    try:
        with open(_TELEMETRY_PATH, "a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
    except Exception as e:
        logger.warning("埋点写入失败: %s", e)

    # 画像学习：只由已验证的路线信号入口决定是否更新。
    try:
        from agents import profile
        if event in _ROUTE_SIGNAL_EVENTS:
            profile.record_strategy_signal(
                uid=uid,
                route_id=body["route_id"],
                strategy=body["strategy"],
                strategy_source=body["strategy_source"],
                applied_weights=body["applied_weights"],
                signal=event,
            )
    except Exception as e:
        logger.warning("画像更新失败: %s", e)

    return _ok({"recorded": True})
