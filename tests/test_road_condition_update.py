"""Focused tests for road-condition field updates and expiry rules."""

from __future__ import annotations

from types import SimpleNamespace

from api.road_condition_update import (
    RoadConditionUpdateDependencies,
    update_road_condition_fields,
)


def _dependencies(**overrides):
    values = {
        "parse_time_input": lambda value: None if value is None else float(value),
        "list_conditions": lambda **_kwargs: [],
        "update_condition": lambda *_args, **_kwargs: {
            "id": "condition-1", "type": "closure",
        },
        "road_conditions_unavailable_error": RuntimeError,
        "condition_labels": {"closure": "封路"},
        "error_response": lambda code, message, status: {
            "code": code, "message": message, "status": status,
        },
        "success_response": lambda data: {"data": data},
        "logger": SimpleNamespace(exception=lambda *_args: None),
    }
    values.update(overrides)
    return RoadConditionUpdateDependencies(**values)


def test_update_road_condition_fields_persists_named_time_changes():
    calls = []
    dependencies = _dependencies(
        update_condition=lambda *args, **kwargs: calls.append((args, kwargs)) or {
            "id": args[0], "type": "closure",
        },
    )

    response = update_road_condition_fields(
        "condition-1", {"name": " 施工点 ", "start_time": "100", "end_time": "200"},
        "manager", dependencies=dependencies,
    )

    assert calls == [(("condition-1", {"name": " 施工点 ", "start_time": 100.0,
                                         "end_time": 200.0}), {
        "actor": "manager", "action": "updated",
    })]
    assert response["data"]["condition"]["type_label"] == "封路"


def test_update_road_condition_fields_rejects_removing_vision_event_expiry():
    dependencies = _dependencies(list_conditions=lambda **_kwargs: [{
        "id": "condition-1", "source": {"kind": "vision_job"},
    }])

    response = update_road_condition_fields(
        "condition-1", {"end_time": None}, "manager", dependencies=dependencies,
    )

    assert response["code"] == "vision_event_expiry_required"
    assert response["status"] == 400


def test_update_road_condition_fields_rejects_empty_or_non_object_changes():
    dependencies = _dependencies()

    empty = update_road_condition_fields(
        "condition-1", {}, "manager", dependencies=dependencies,
    )
    invalid = update_road_condition_fields(
        "condition-1", [], "manager", dependencies=dependencies,
    )

    assert empty["code"] == "empty_changes"
    assert invalid["code"] == "invalid_body"
