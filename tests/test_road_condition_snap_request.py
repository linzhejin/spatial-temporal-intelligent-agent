"""Tests for validating road-condition snap-preview query parameters."""

from __future__ import annotations

import pytest

from api.road_condition_snap_request import (
    RoadConditionSnapRequestError,
    RoadConditionSnapRequestDependencies,
    prepare_road_condition_snap_request,
)


def _dependencies():
    return RoadConditionSnapRequestDependencies(
        condition_effects={"flooding": {}, "closure": {}},
        condition_directions={"both", "forward", "reverse"},
        condition_actions={"notice", "slowdown", "closure"},
        travel_modes={"walk", "bike", "drive"},
        parse_edge_ref=lambda value: (value["u"], value["v"], value["key"]),
    )


def test_prepare_road_condition_snap_request_parses_preview_fields():
    parsed = prepare_road_condition_snap_request({
        "type": "flooding", "direction": "forward", "action": "slowdown",
        "modes": "walk,bike", "cost_multiplier": "2.5",
        "lng": "114.36", "lat": "30.54", "u": "11", "v": "12", "key": "0",
    }, dependencies=_dependencies())

    assert parsed.condition_type == "flooding"
    assert parsed.direction == "forward"
    assert parsed.action == "slowdown"
    assert parsed.affected_modes == ["walk", "bike"]
    assert parsed.cost_multiplier == 2.5
    assert (parsed.longitude, parsed.latitude) == (114.36, 30.54)
    assert parsed.edge_ref == (11, 12, 0)


@pytest.mark.parametrize(("query", "code"), [
    ({"lng": "114.36", "lat": "30.54", "direction": "sideways"}, "invalid_direction"),
    ({"lng": "nan", "lat": "30.54"}, "invalid_lnglat"),
    ({"lng": "114.36", "lat": "30.54", "action": "slowdown"}, "invalid_modes"),
    ({"lng": "114.36", "lat": "30.54", "action": "slowdown", "modes": "walk", "cost_multiplier": "6"}, "invalid_cost_multiplier"),
    ({"lng": "114.36", "lat": "30.54", "u": "11"}, "invalid_edge_ref"),
])
def test_prepare_road_condition_snap_request_returns_typed_validation_errors(query, code):
    result = prepare_road_condition_snap_request(query, dependencies=_dependencies())

    assert isinstance(result, RoadConditionSnapRequestError)
    assert result.code == code
    assert result.status == 400
