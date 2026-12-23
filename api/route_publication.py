"""Publication checks for directly planned route alternatives."""

import logging
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class RoutePublicationDependencies:
    response_dependencies: Any
    verify_display_geometry: Callable[..., dict[str, Any]]
    prepare_response_parts: Callable[..., Any]
    convert_response_coordinates: Callable[..., Any]
    build_route_steps: Callable[..., Any]
    build_response_fields: Callable[..., dict[str, Any]]
    weather_public: Callable[..., dict[str, Any] | None]
    current_condition_version: Callable[[list[dict[str, Any]]], str]
    route_condition_notices: Callable[..., tuple[list[dict[str, Any]], Any]]
    get_routing_index: Callable[[Any], Any]
    issue_reuse_certificate: Callable[..., dict[str, Any]]
    authenticated_proof_identity: Callable[[], Any]
    normalize_timings: Callable[..., dict[str, float]]
    max_snap_m: float


@dataclass(frozen=True)
class RoutePublicationResult:
    response: dict[str, Any] | None
    error_payload: dict[str, Any] | None = None
    error_status: int | None = None


def build_verified_route_publication(
    graph: Any,
    route_result: dict[str, Any],
    route_state: dict[str, Any],
    route_verification: dict[str, Any],
    road_conditions: list[dict[str, Any]],
    *,
    travel_mode: str,
    end_name: str,
    weather_snapshot: dict[str, Any] | None,
    endpoint_access: dict[str, Any],
    strategy: dict[str, Any],
    response_started: float,
    api_graph_prepare_ms: float,
    poi_resolution_ms: float,
    dependencies: RoutePublicationDependencies,
) -> RoutePublicationResult:
    """Prepare, verify, and publish the direct route response as one boundary."""
    response_parts = dependencies.prepare_response_parts(
        graph,
        route_result,
        travel_mode=travel_mode,
        end_name=end_name,
        dependencies=dependencies.response_dependencies,
    )
    response_parts = dependencies.convert_response_coordinates(
        response_parts, dependencies.response_dependencies,
    )
    geometry_report = verify_displayed_route_geometry(
        graph,
        [
            ("recommended", response_parts.recommended_edges, response_parts.recommended_coords),
            ("shortest", response_parts.shortest_edges, response_parts.shortest_coords),
        ],
        verify_display_geometry=dependencies.verify_display_geometry,
    )
    if geometry_report["status"] != "pass":
        unknown = geometry_report["status"] == "unknown"
        return RoutePublicationResult(
            response=None,
            error_payload={
                "error": "route_verification_unknown" if unknown else "route_verification_failed",
                "message": "路线画线与实际选用道路无法核对，暂时不能可靠展示。",
                "route_verification": {
                    **route_verification,
                    "status": geometry_report["status"],
                    "path": geometry_report["path"],
                    "issues": geometry_report["issues"],
                },
            },
            error_status=503,
        )
    route_verification["display_geometry_checked"] = geometry_report["checked_paths"]

    response_parts = dependencies.build_route_steps(
        response_parts,
        graph,
        route_result,
        travel_mode=travel_mode,
        end_name=end_name,
        dependencies=dependencies.response_dependencies,
    )
    response = dependencies.build_response_fields(
        route_result,
        response_parts,
        weather=dependencies.weather_public(weather_snapshot),
        endpoint_access=endpoint_access,
        max_snap_m=dependencies.max_snap_m,
        strategy=strategy,
        mode=route_result["mode"],
        road_condition_version=dependencies.current_condition_version(road_conditions),
        include_road_condition_version=True,
    )
    response["route_verification"] = route_verification
    response["route_events"], _ = dependencies.route_condition_notices(
        dependencies.get_routing_index(graph).for_mode(travel_mode).graph,
        road_conditions,
        travel_mode,
        response["recommended_edge_ids"],
    )
    response["route_state"] = dependencies.issue_reuse_certificate(
        route_state,
        response,
        graph,
        road_conditions,
        verified=True,
        proof_identity=dependencies.authenticated_proof_identity(),
    )

    timings = dependencies.normalize_timings(route_result.get("timings_ms"))
    timings["graph_prepare"] += api_graph_prepare_ms
    timings["poi_resolution"] += poi_resolution_ms
    timings["response_build"] += (time.perf_counter() - response_started) * 1000
    response["timings_ms"] = dependencies.normalize_timings(timings, agent=0.0)
    return RoutePublicationResult(response=response)


def verify_direct_route_paths(
    graph: Any,
    route_result: dict[str, Any],
    route_state: dict[str, Any],
    *,
    road_conditions: list[dict[str, Any]],
    start_node: Any,
    end_node: Any,
    weather_info: dict[str, Any] | None,
    verify_route_result: Callable[..., dict[str, Any]],
) -> dict[str, Any]:
    """Verify both displayed alternatives before the route can be published."""
    verification = None
    for path_name, edge_field, length_field in (
        ("recommended", "recommended_edges", "recommended_length_m"),
        ("shortest", "shortest_edges", "shortest_length_m"),
    ):
        audit_input = {
            "recommended_edge_ids": route_result.get(edge_field),
            "recommended_length_m": route_result.get(length_field),
            "duration_min": route_result.get(
                "duration_min" if path_name == "recommended" else "shortest_duration_min"
            ),
            "mode": route_result.get("mode"),
            "route_state": route_state,
            "road_condition_version": route_state["road_condition_version"],
        }
        try:
            report = verify_route_result(
                graph, audit_input, road_conditions=road_conditions,
                expected_start_node=start_node, expected_end_node=end_node,
                enforce_budgets=(
                    path_name == "recommended"
                    or route_result.get("shortest_baseline_feasible") is not False
                ),
                duration_context_available=True, weather_info=weather_info,
            )
        except Exception:
            logger.exception("直达路线结果核验不可用，拒绝发布")
            report = {
                "status": "unknown", "valid": False,
                "issues": ["verification_unavailable"],
                "scope": "internal_graph_and_event_snapshot",
                "data_version_scope": "metadata_only",
                "field_truth_verified": False,
                "endpoint_status": "unknown",
            }
        if report["status"] != "pass":
            verification = {**report, "path": path_name}
            break
        if verification is None:
            verification = report
    else:
        verification = {**verification, "checked_paths": ["recommended", "shortest"]}
    return verification


def verify_displayed_route_geometry(
    graph: Any,
    paths: list[tuple[str, list[Any], list[dict[str, Any]]]],
    *,
    verify_display_geometry: Callable[..., dict[str, Any]],
) -> dict[str, Any]:
    """Check that both public route polylines follow their selected road edges."""
    checked_paths = []
    for path_name, edge_ids, coordinates in paths:
        report = verify_display_geometry(graph, edge_ids, coordinates)
        if report["status"] != "pass":
            return {
                "status": report["status"],
                "path": path_name,
                "issues": report["issues"],
            }
        checked_paths.append(path_name)
    return {"status": "pass", "checked_paths": checked_paths}
