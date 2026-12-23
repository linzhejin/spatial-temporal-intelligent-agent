"""Compute a direct route and verify it against the request snapshots."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable


@dataclass(frozen=True)
class RouteComputationDependencies:
    compute_route: Callable[..., dict]
    budget_search_incomplete_error: type[Exception]
    road_conditions_unavailable_error: type[Exception]
    make_error: Callable[..., Any]
    logger: Any


@dataclass(frozen=True)
class RouteExecutionDependencies:
    computation: RouteComputationDependencies
    build_route_state: Callable[..., dict]
    current_data_version: Callable[..., Any]
    current_road_condition_version: Callable[..., Any]
    verify_direct_route_paths: Callable[..., dict]
    verify_route_result: Callable[..., Any]
    route_verification_message: Callable[..., str]
    make_verification_response: Callable[..., Any]


@dataclass(frozen=True)
class RouteExecutionResult:
    route_result: dict | None = None
    route_state: dict | None = None
    route_verification: dict | None = None
    response: Any = None


@dataclass(frozen=True)
class RouteComputationResult:
    route_result: dict | None = None
    response: Any = None


def compute_route_result(
    graph: Any,
    *,
    start_node: Any,
    end_node: Any,
    constraints: dict,
    travel_mode: str,
    decision: Any,
    road_conditions: list,
    weather_info: dict | None,
    dependencies: RouteComputationDependencies,
    road_condition_log_message: str,
) -> RouteComputationResult:
    """Run the shared route search and preserve the API's established errors."""
    try:
        result = dependencies.compute_route(
            G=graph,
            start_node=start_node,
            end_node=end_node,
            constraints=constraints,
            weights=decision.weights,
            mode=travel_mode,
            weather_info=weather_info,
            road_conditions=road_conditions,
            strategy_name=decision.name,
            detour_cap=decision.detour_cap,
        )
    except dependencies.budget_search_incomplete_error as error:
        return RouteComputationResult(response=dependencies.make_error(
            "route_search_incomplete", str(error), 503,
        ))
    except ValueError as error:
        return RouteComputationResult(response=dependencies.make_error(
            "route_not_found", str(error), 404,
        ))
    except dependencies.road_conditions_unavailable_error:
        dependencies.logger.exception(road_condition_log_message)
        return RouteComputationResult(response=dependencies.make_error(
            "road_conditions_unavailable", "当前管制信息无法与路网对应，暂时不能可靠规划路线", 503,
        ))
    except Exception as error:
        dependencies.logger.exception("路径计算异常")
        return RouteComputationResult(response=dependencies.make_error(
            "route_computation_failed", f"路径计算失败: {error}", 500,
        ))
    return RouteComputationResult(route_result=result)


def execute_verified_route(
    graph: Any,
    *,
    query: str,
    start: dict,
    end: dict,
    start_node: Any,
    end_node: Any,
    constraints: dict,
    travel_mode: str,
    decision: Any,
    road_conditions: list,
    weather_info: dict | None,
    dependencies: RouteExecutionDependencies,
    road_condition_log_message: str = "路况事件无法匹配当前路网，拒绝生成路线",
) -> RouteExecutionResult:
    """Run route search, then verify directed edges before response building."""
    computation = compute_route_result(
        graph,
        start_node=start_node,
        end_node=end_node,
        constraints=constraints,
        travel_mode=travel_mode,
        decision=decision,
        road_conditions=road_conditions,
        weather_info=weather_info,
        dependencies=dependencies.computation,
        road_condition_log_message=road_condition_log_message,
    )
    if computation.response is not None:
        return RouteExecutionResult(response=computation.response)
    route_result = computation.route_result

    route_state = dependencies.build_route_state(
        route_kind="direct",
        original_query=query,
        start=start,
        end=end,
        travel_mode=travel_mode,
        hard_constraints=constraints,
        strategy=decision.as_dict(),
        data_version=dependencies.current_data_version(graph),
        road_condition_version=dependencies.current_road_condition_version(road_conditions),
    )
    route_verification = dependencies.verify_direct_route_paths(
        graph,
        route_result,
        route_state,
        road_conditions=road_conditions,
        start_node=start_node,
        end_node=end_node,
        weather_info=weather_info,
        verify_route_result=dependencies.verify_route_result,
    )
    if route_verification["status"] != "pass":
        unknown = route_verification["status"] == "unknown"
        return RouteExecutionResult(response=dependencies.make_verification_response({
            "error": "route_verification_unknown" if unknown else "route_verification_failed",
            "message": dependencies.route_verification_message(route_verification),
            "route_verification": route_verification,
        }))

    return RouteExecutionResult(
        route_result=route_result,
        route_state=route_state,
        route_verification=route_verification,
    )
