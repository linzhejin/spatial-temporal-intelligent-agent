"""Focused validation tests for reusable vision-scene requests."""

from __future__ import annotations

from dataclasses import replace

from api.vision_scene_request import (
    VisionSceneRequestDependencies,
    prepare_vision_scene_request,
)


class SceneRequestValidationError(ValueError):
    code = "invalid_anchor"
    status = 400


def _dependencies():
    def error_response(code, message, status):
        return {"code": code, "message": message, "status": status}

    return VisionSceneRequestDependencies(
        error_response=error_response,
        valid_anchor=lambda value: value,
        normalize_signature=lambda value: value,
        parse_regions=lambda value: value or [],
        scene_error_type=SceneRequestValidationError,
        linked_region_kinds={"vehicle_lane", "pedestrian", "road_surface"},
    )


def test_prepare_vision_scene_request_normalizes_scene_fields():
    regions = [
        {"kind": "vehicle_lane", "id": "road"},
        {"kind": "exclude", "id": "mask"},
    ]

    prepared, error = prepare_vision_scene_request({
        "name": "  东门机位  ",
        "scene_id": "",
        "anchor_gcj": {"lng": 114.36, "lat": 30.54},
        "frame_signature": "0123456789abcdef",
        "observation_regions": regions,
        "camera_stabilized": True,
    }, dependencies=_dependencies())

    assert error is None
    assert prepared["name"] == "东门机位"
    assert prepared["update_scene_id"] is None
    assert prepared["regions"] is regions
    assert prepared["linked_regions"] == [regions[0]]
    assert prepared["camera_stabilized"] is True


def test_prepare_vision_scene_request_returns_http_error_for_non_object_json():
    prepared, error = prepare_vision_scene_request([], dependencies=_dependencies())

    assert prepared is None
    assert error == {
        "code": "invalid_observation_metadata",
        "message": "观察场景请求内容无效。",
        "status": 400,
    }


def test_prepare_vision_scene_request_maps_scene_validation_errors():
    def reject_anchor(_value):
        raise SceneRequestValidationError("观察点不在校园附近。")

    dependencies = replace(_dependencies(), valid_anchor=reject_anchor)

    prepared, error = prepare_vision_scene_request({
        "name": "机位", "observation_regions": [{"kind": "exclude"}],
    }, dependencies=dependencies)

    assert prepared is None
    assert error["code"] == "invalid_anchor"
    assert error["status"] == 400
