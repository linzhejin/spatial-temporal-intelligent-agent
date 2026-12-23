from __future__ import annotations

from types import SimpleNamespace

from api.road_condition_creation import (
    RoadConditionCreateDependencies,
    RoadConditionCreateRejection,
    RoadConditionCreateRequest,
    prepare_road_condition_create,
)


def _prepare(body, *, resolve=None):
    return prepare_road_condition_create(
        body,
        dependencies=RoadConditionCreateDependencies(
            condition_directions={"both", "forward", "reverse"},
            condition_effects={"closure": {}},
            condition_actions={"notice", "slowdown", "closure"},
            resolve_vision_source=resolve or (
                lambda _body, _condition_type, _dependencies: SimpleNamespace(
                    source={"kind": "manager_record"},
                    job_id=None,
                    assisted_flood_source=None,
                )
            ),
            vision_source_dependencies=object(),
        ),
    )


def test_prepare_road_condition_create_normalizes_and_keeps_request_source():
    body = {
        "type": "closure",
        "name": "  自强大道施工  ",
        "lng": 114.36,
        "lat": 30.53,
        "direction": "forward",
    }

    result = _prepare(body)

    assert isinstance(result, RoadConditionCreateRequest)
    assert result.body is body
    assert result.condition_type == "closure"
    assert result.name == "自强大道施工"
    assert result.source == {"kind": "manager_record"}
    assert result.source_job_id is None


def test_prepare_road_condition_create_rejects_non_object_and_bad_values():
    assert _prepare([]) == RoadConditionCreateRejection(
        "invalid_body", "请求体必须为 JSON 对象", 400,
    )
    assert _prepare({"type": "closure", "name": [], "lng": 1, "lat": 2}).code == "missing_fields"
    assert _prepare({"type": "closure", "name": "封闭", "lng": 1, "lat": 2,
                     "direction": []}).code == "invalid_direction"
    assert _prepare({"type": ["closure"], "name": "封闭", "lng": 1, "lat": 2}).code == "invalid_type"
    assert _prepare({"type": "closure", "name": "封闭", "lng": 1, "lat": 2,
                     "action": {}}).code == "invalid_action"


def test_prepare_road_condition_create_passes_vision_source_dependencies():
    source_dependencies = object()
    calls = []

    def resolve(body, condition_type, dependencies):
        calls.append((body, condition_type, dependencies))
        return SimpleNamespace(
            source={"kind": "vision_job"},
            job_id="vision-job-1",
            assisted_flood_source={"model": "reviewed"},
        )

    result = prepare_road_condition_create(
        {"type": "closure", "name": "封闭", "lng": 1, "lat": 2},
        dependencies=RoadConditionCreateDependencies(
            condition_directions={"both"},
            condition_effects={"closure": {}},
            condition_actions={"closure"},
            resolve_vision_source=resolve,
            vision_source_dependencies=source_dependencies,
        ),
    )

    assert isinstance(result, RoadConditionCreateRequest)
    assert calls == [(result.body, "closure", source_dependencies)]
    assert result.source_job_id == "vision-job-1"
    assert result.assisted_flood_source == {"model": "reviewed"}
