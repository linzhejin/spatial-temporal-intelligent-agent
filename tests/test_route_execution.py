from types import SimpleNamespace

from api.route_execution import (
    RouteComputationDependencies,
    RouteExecutionDependencies,
    execute_verified_route,
)


class BudgetSearchIncomplete(RuntimeError):
    pass


class RoadConditionsUnavailableError(RuntimeError):
    pass


class _Logger:
    def __init__(self):
        self.messages = []

    def exception(self, message):
        self.messages.append(message)


def _dependencies(**overrides):
    calls = {"compute": [], "state": [], "verify": []}
    logger = _Logger()
    values = {
        "compute_route": lambda **kwargs: calls["compute"].append(kwargs) or {"mode": "walk"},
        "budget_search_incomplete_error": BudgetSearchIncomplete,
        "road_conditions_unavailable_error": RoadConditionsUnavailableError,
        "build_route_state": lambda **kwargs: calls["state"].append(kwargs) or {"state": 1},
        "current_data_version": lambda _graph: "network-v1",
        "current_road_condition_version": lambda _conditions: "conditions-v1",
        "verify_direct_route_paths": lambda *_args, **_kwargs: calls["verify"].append(True) or {
            "status": "pass",
        },
        "verify_route_result": lambda *_args: {"status": "pass"},
        "route_verification_message": lambda report: f"verification {report['status']}",
        "make_verification_response": lambda payload: (payload, 503),
        "logger": logger,
    }
    values.update(overrides)
    computation = RouteComputationDependencies(
        compute_route=values.pop("compute_route"),
        budget_search_incomplete_error=values.pop("budget_search_incomplete_error"),
        road_conditions_unavailable_error=values.pop("road_conditions_unavailable_error"),
        make_error=lambda code, message, status: (code, message, status),
        logger=values.pop("logger"),
    )
    return RouteExecutionDependencies(computation=computation, **values), calls, logger


def _request(**overrides):
    values = {
        "query": "从南门到图书馆",
        "start": {"name": "南门"},
        "end": {"name": "图书馆"},
        "start_node": 1,
        "end_node": 2,
        "constraints": {"avoid_steps": True},
        "travel_mode": "walk",
        "decision": SimpleNamespace(
            weights={"distance": 1.0},
            name="distance_first",
            detour_cap=1.2,
            as_dict=lambda: {"name": "distance_first"},
        ),
        "road_conditions": [],
        "weather_info": None,
    }
    values.update(overrides)
    return values


def test_verified_route_keeps_search_inputs_and_versions_in_route_state():
    dependencies, calls, _logger = _dependencies()

    result = execute_verified_route(object(), dependencies=dependencies, **_request())

    assert result.response is None
    assert result.route_result == {"mode": "walk"}
    assert result.route_state == {"state": 1}
    assert result.route_verification == {"status": "pass"}
    assert calls["compute"][0]["weights"] == {"distance": 1.0}
    assert calls["compute"][0]["constraints"] == {"avoid_steps": True}
    assert calls["state"][0]["data_version"] == "network-v1"
    assert calls["state"][0]["road_condition_version"] == "conditions-v1"
    assert calls["verify"] == [True]


def test_search_failures_keep_existing_api_error_codes():
    dependencies, _calls, _logger = _dependencies(
        compute_route=lambda **_kwargs: (_ for _ in ()).throw(ValueError("不可达")),
    )

    result = execute_verified_route(object(), dependencies=dependencies, **_request())

    assert result.response == ("route_not_found", "不可达", 404)
    assert result.route_state is None


def test_nonpassing_route_verification_blocks_response_building():
    dependencies, _calls, _logger = _dependencies(
        verify_direct_route_paths=lambda *_args, **_kwargs: {
            "status": "unknown", "issues": ["edge mismatch"],
        },
    )

    result = execute_verified_route(object(), dependencies=dependencies, **_request())

    assert result.response == ({
        "error": "route_verification_unknown",
        "message": "verification unknown",
        "route_verification": {"status": "unknown", "issues": ["edge mismatch"]},
    }, 503)
    assert result.route_result is None
