from __future__ import annotations

from api.road_condition_publish import (
    RoadConditionPublishDependencies,
    RoadConditionPublishRejected,
    RoadConditionPublishResult,
    publish_road_condition,
)


class _Graph:
    def has_edge(self, *_edge_ref):
        return True


class _AlreadyPublished(Exception):
    def __init__(self, condition):
        super().__init__("already published")
        self.condition = condition


def _dependencies(*, add_condition=None, token_for_call=None):
    calls = {"add_condition": [], "ensure_network": 0}
    graph = _Graph()
    snap = {"u": 1, "v": 2, "key": 0, "road_name": "珞珈路"}

    def ensure_network():
        calls["ensure_network"] += 1
        return graph, None

    def add(**values):
        calls["add_condition"].append(values)
        if add_condition is not None:
            return add_condition(**values)
        return {"id": "condition-1", "type": values["cond_type"]}

    dependencies = RoadConditionPublishDependencies(
        condition_actions={"notice", "slowdown", "closure"},
        travel_mode_keys=("walk", "bike", "drive"),
        snap_max_dist_m=30.0,
        ensure_network=ensure_network,
        parse_edge_ref=lambda _value: (1, 2, 0),
        parse_time_input=lambda value: value,
        snap_to_edge=lambda _graph, _lng, _lat, **_kwargs: snap,
        road_binding_token=(
            token_for_call or (lambda *_args: "a" * 64)
        ),
        directional_corridor_edges=lambda *_args: [(1, 2, 0)],
        binding_error_type=RuntimeError,
        add_condition=add,
        already_published_error_type=_AlreadyPublished,
        condition_labels={"closure": "封路"},
        now=lambda: 1_800_000_000.0,
    )
    return dependencies, calls


def _request(**overrides):
    body = {
        "lng": 114.36,
        "lat": 30.53,
        "action": "closure",
        "affected_modes": ["walk"],
        "edge_ref": {"u": 1, "v": 2, "key": 0},
        "binding_token": "a" * 64,
    }
    body.update(overrides)
    return body


def test_publish_road_condition_passes_verified_edge_and_response_label():
    dependencies, calls = _dependencies()

    result = publish_road_condition(
        _request(),
        identity="web",
        cond_type="closure",
        name="道路施工临时封闭",
        source=None,
        source_job_id=None,
        assisted_flood_source=False,
        dependencies=dependencies,
    )

    assert isinstance(result, RoadConditionPublishResult)
    assert result.condition == {"id": "condition-1", "type": "closure", "type_label": "封路"}
    assert result.snap == {"u": 1, "v": 2, "key": 0, "road_name": "珞珈路"}
    assert calls["ensure_network"] == 1
    assert calls["add_condition"][0]["edge"] == result.snap
    assert calls["add_condition"][0]["created_by"] == "web"


def test_publish_rejects_missing_route_effect_before_loading_network():
    dependencies, calls = _dependencies()
    body = _request(action=None, affected_modes=None)

    result = publish_road_condition(
        body,
        identity="token",
        cond_type="closure",
        name="道路施工临时封闭",
        source=None,
        source_job_id=None,
        assisted_flood_source=False,
        dependencies=dependencies,
    )

    assert isinstance(result, RoadConditionPublishRejected)
    assert (result.code, result.status) == ("route_effect_required", 400)
    assert calls["ensure_network"] == 0
    assert calls["add_condition"] == []


def test_publish_rechecks_binding_after_direction_validation():
    tokens = iter(("a" * 64, "b" * 64))
    dependencies, calls = _dependencies(token_for_call=lambda *_args: next(tokens))

    result = publish_road_condition(
        _request(direction="forward"),
        identity="token",
        cond_type="closure",
        name="道路施工临时封闭",
        source=None,
        source_job_id=None,
        assisted_flood_source=False,
        dependencies=dependencies,
    )

    assert isinstance(result, RoadConditionPublishRejected)
    assert (result.code, result.status) == ("road_binding_changed", 409)
    assert calls["add_condition"] == []


def test_publish_reports_idempotent_vision_event_with_verified_snap():
    existing = {"id": "condition-existing", "type": "closure"}

    def already_published(**_values):
        raise _AlreadyPublished(existing)

    dependencies, _calls = _dependencies(add_condition=already_published)
    result = publish_road_condition(
        _request(),
        identity="web",
        cond_type="closure",
        name="道路施工临时封闭",
        source=None,
        source_job_id=None,
        assisted_flood_source=False,
        dependencies=dependencies,
    )

    assert isinstance(result, RoadConditionPublishResult)
    assert result.already_published is True
    assert result.condition is existing
    assert result.snap["road_name"] == "珞珈路"
