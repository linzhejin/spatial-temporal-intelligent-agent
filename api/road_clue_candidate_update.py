"""Validate road bindings before updating manager clue candidates."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable


@dataclass(frozen=True)
class RoadClueCandidateUpdateDependencies:
    get_clue: Callable[[str], dict | None]
    ensure_network: Callable[[], tuple[Any, Any]]
    parse_edge_ref: Callable[[Any], tuple[int, int, int]]
    snap_to_edge: Callable[..., dict | None]
    snap_max_dist_m: float
    candidate_from_snap: Callable[[dict], dict]
    update_clue: Callable[..., dict]
    clue_public: Callable[..., dict]
    clue_failure: Callable[[Exception], Any]
    clue_store_unavailable_error: type[Exception]
    error_response: Callable[..., Any]
    success_response: Callable[..., Any]


def update_manager_clue_candidates(
    clue_id: str,
    body: Any,
    identity: str,
    *,
    dependencies: RoadClueCandidateUpdateDependencies,
) -> Any:
    """Validate candidate geometry against the current graph, then update once."""
    if not isinstance(body, dict):
        return dependencies.error_response("invalid_json", "请求体必须为合法 JSON", 400)

    try:
        candidate_to_add = None
        clue = dependencies.get_clue(clue_id)
        if clue is None:
            return dependencies.error_response("clue_not_found", "线索不存在", 404)
        if "candidate_point" in body:
            point = body.get("candidate_point")
            try:
                longitude, latitude = float(point["lng"]), float(point["lat"])
            except (TypeError, KeyError, ValueError):
                return dependencies.error_response(
                    "invalid_candidate_point", "补充候选路段的坐标无效", 400,
                )
            graph, error = dependencies.ensure_network()
            if error:
                return error
            snap = dependencies.snap_to_edge(graph, longitude, latitude)
            if snap is None:
                return dependencies.error_response(
                    "too_far_from_road",
                    f"点击位置离最近道路超过 {int(dependencies.snap_max_dist_m)} 米",
                    400,
                )
            candidate_to_add = {"lng": longitude, "lat": latitude, "snap": snap}

        if "edge_candidates" in body:
            if not isinstance(body["edge_candidates"], list):
                return dependencies.error_response(
                    "invalid_candidates", "候选路段必须是数组", 400,
                )
            graph, error = dependencies.ensure_network()
            if error:
                return error
            fallback = clue.get("location") or {}
            verified = []
            for item in body["edge_candidates"]:
                if not isinstance(item, dict):
                    return dependencies.error_response(
                        "invalid_candidates", "候选路段格式无效", 400,
                    )
                try:
                    edge_ref = dependencies.parse_edge_ref({
                        "u": item.get("u"), "v": item.get("v"), "key": item.get("key", 0),
                    })
                except ValueError:
                    return dependencies.error_response(
                        "invalid_candidates", "候选路段标识无效", 400,
                    )
                if not graph.has_edge(*edge_ref):
                    return dependencies.error_response(
                        "road_binding_changed", "候选道路已变化，请重新选择", 409,
                    )
                try:
                    longitude = float(item.get("lng", fallback.get("lng")))
                    latitude = float(item.get("lat", fallback.get("lat")))
                except (TypeError, ValueError):
                    return dependencies.error_response(
                        "invalid_candidates", "候选路段缺少可核验的位置", 400,
                    )
                snap = dependencies.snap_to_edge(
                    graph, longitude, latitude, edge_ref=edge_ref,
                )
                if snap is None:
                    return dependencies.error_response(
                        "too_far_from_road", "候选路段吸附距离超过限制", 400,
                    )
                verified.append(dependencies.candidate_from_snap(snap))
            body = {**body, "edge_candidates": verified}
            body.pop("candidate_point", None)

        clue = dependencies.update_clue(
            clue_id,
            {key: value for key, value in body.items() if key != "candidate_point"},
            actor=identity,
            add_candidate=candidate_to_add,
        )
        return dependencies.success_response({
            "clue": dependencies.clue_public(clue, detail=True),
        })
    except KeyError:
        return dependencies.error_response("clue_not_found", "线索不存在", 404)
    except dependencies.clue_store_unavailable_error as error:
        return dependencies.clue_failure(error)
    except ValueError as error:
        return dependencies.clue_failure(error)
