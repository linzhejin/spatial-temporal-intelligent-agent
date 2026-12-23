"""Assemble a planner response from completed tool-loop observations."""

import re
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from agents import reflection
from agents.place_request import _ordered_candidate_tail
from agents.planner_tool_observations import PlannerToolObservations
from agents.route_messages import (
    _build_route_comparison_message,
    _detour_feedback,
    _road_condition_feedback,
    _route_verification_failure_response,
)
from agents.timings import normalize_timings
from agents.tool_response_summary import _mixed_evidence_summary
from agents.vision_feedback import _vision_condition_summary


@dataclass(slots=True)
class PlannerResponseState:
    query: str
    context: dict | None
    coord_start: dict | None
    coord_end: dict | None
    travel_mode: str | None
    uid: str | None
    active_task_request: str | None
    agent_elapsed_ms: float
    observations: PlannerToolObservations
    turns: int
    verification_diagnosis: Any
    verification_failure: Any
    verification_retry_exhausted: bool
    execute_tool: Callable
    weather_in_structured_answer: bool
    final_message: str


@dataclass(frozen=True, slots=True)
class PlannerResponseHooks:
    with_provenance: Callable[[dict], dict]
    build_route_message: Callable[[dict], str]
    sanitize_message: Callable[[str], str]
    verified_continuation_start: Callable
    recheck_route_candidate_stage: Callable
    planner_error: type[Exception]


@dataclass(slots=True)
class PlannerRouteContinuation:
    pending_place_request: dict | None
    candidates: list[dict] | None
    clarify: dict | None
    final_message: str
    failure_question: str | None = None


def _prepare_route_continuation(
    state: PlannerResponseState,
    hooks: PlannerResponseHooks,
    artifact_route: dict | None,
    artifact_candidates: list[dict] | None,
    final_message: str,
) -> PlannerRouteContinuation:
    pending_place_request = None
    continuation_clarify = None
    compound_query = (state.active_task_request or "") + " " + state.query
    route_state = artifact_route.get("route_state") if isinstance(artifact_route, dict) else None
    ordered_tail = _ordered_candidate_tail(compound_query)
    ordered_direct = (
        ordered_tail if not isinstance(route_state, dict)
        or route_state.get("route_kind") == "direct" else None
    )
    executed_tool_names = state.observations.executed_tool_names
    if not artifact_route or not (
        artifact_candidates or ordered_direct
        or executed_tool_names & {"search_poi_candidates", "find_reachable_places"}
    ):
        return PlannerRouteContinuation(
            pending_place_request, artifact_candidates, continuation_clarify, final_message,
        )

    if ordered_direct:
        try:
            prefix, _ = ordered_direct
            hooks.verified_continuation_start(
                prefix, compound_query, artifact_route,
                state.coord_start, state.coord_end, state.travel_mode,
            )
        except Exception as error:
            question = "首段路线未能核验或不符合你的条件，未展示路线；请重新确认需求后重试。"
            if isinstance(error, ValueError) and re.search(r"[\u4e00-\u9fff]", str(error)):
                question = f"{str(error)[:100]}，未展示首段路线；请重新确认需求后重试。"
            return PlannerRouteContinuation(
                None, None, None, final_message, failure_question=question,
            )
        try:
            pending_place_request, artifact_candidates, failure = (
                hooks.recheck_route_candidate_stage(
                    compound_query,
                    artifact_route,
                    state.coord_start,
                    state.coord_end,
                    state.travel_mode,
                    state.uid,
                    state.execute_tool,
                    task_revision=(state.context or {}).get("task_revision")
                    if isinstance(state.context, dict) else None,
                )
            )
        except (ValueError, KeyError, TypeError) as error:
            artifact_candidates = None
            failure = str(error) or "下一站无法可靠确认"
        except Exception:
            artifact_candidates = None
            failure = "下一站检索暂时不可用"
        if failure:
            question = f"首段路线已生成，但{failure}；请重新确认或稍后重试。"
            continuation_clarify = {"question": question, "options": []}
        else:
            question = "请选择下一站，继续规划完整行程。"
            if (pending_place_request.get("constraints") or {}).get("max_duration_s"):
                question += "候选估时未计入天气，选择后仍需核验整程时间。"
            continuation_clarify = {"question": question, "options": []}

    observations = state.observations
    final_message = _mixed_evidence_summary(
        continuation_clarify["question"] if continuation_clarify else "",
        route=artifact_route,
        candidates=artifact_candidates,
        place_results=list(observations.place_detail_results.values()),
        resolved_results=list(observations.resolved_poi_results.values()),
        last_tool_results=observations.last_tool_results,
        weather_result=observations.weather_result,
        weather_failed=observations.weather_tool_failed,
        tools_used=executed_tool_names,
        query=state.query,
    )
    return PlannerRouteContinuation(
        pending_place_request, artifact_candidates, continuation_clarify, final_message,
    )


def _apply_road_condition_feedback(state: PlannerResponseState, final_message: str):
    weather_in_structured_answer = state.weather_in_structured_answer
    artifact_route = state.observations.artifact_route
    artifact_candidates = state.observations.artifact_candidates
    weather_result = state.observations.weather_result
    weather_tool_failed = state.observations.weather_tool_failed
    executed_tool_names = state.observations.executed_tool_names
    query = state.query

    if state.observations.road_condition_failed:
        unavailable = "本次路况查询失败，无法确认最新路况，请稍后重试。"
        pure_condition_query = (
            not artifact_route and not artifact_candidates
            and executed_tool_names <= {"list_road_conditions", "get_weather"}
        )
        final_message = (
            unavailable if pure_condition_query else _mixed_evidence_summary(
                unavailable,
                route=artifact_route,
                candidates=artifact_candidates,
                place_results=list(state.observations.place_detail_results.values()),
                resolved_results=list(state.observations.resolved_poi_results.values()),
                last_tool_results=state.observations.last_tool_results,
                weather_result=weather_result,
                weather_failed=weather_tool_failed,
                tools_used=executed_tool_names,
                query=query,
            )
        )
        weather_in_structured_answer = (
            not pure_condition_query and "get_weather" in executed_tool_names
        )
        if pure_condition_query and "get_weather" in executed_tool_names:
            if weather_result:
                description = weather_result["weather"]
                temperature = weather_result.get("temperature")
                if isinstance(temperature, (int, float)) and not isinstance(temperature, bool):
                    description += f"、{temperature:g}°C"
                final_message += f"\n天气参考：{description}。"
                advice = weather_result.get("advice")
                if isinstance(advice, str) and advice.strip():
                    final_message += f"{advice.strip()}。"
            elif weather_tool_failed:
                final_message += "\n天气暂时获取不到。"
        return final_message, weather_in_structured_answer

    if state.observations.road_condition_result is None:
        return final_message, weather_in_structured_answer

    condition_result = state.observations.road_condition_result
    condition_summary = _vision_condition_summary(
        condition_result, (state.active_task_request or "") + query,
    )
    if (condition_summary and condition_result.get("conditions") == []
            and isinstance(artifact_route, dict)
            and ((type(artifact_route.get("road_conditions_applied")) is int
                  and artifact_route["road_conditions_applied"] > 0)
                 or bool(artifact_route.get("road_condition_overview")))):
        condition_summary = "查询与路线规划时的路况记录不一致，可能发生了变化，请重新查询。"
    elif (condition_summary and condition_result.get("conditions") == []
          and isinstance(artifact_route, dict)
          and (type(artifact_route.get("road_conditions_applied")) is not int
               or not isinstance(artifact_route.get("road_condition_overview"), list))):
        condition_summary = "路况查询未返回记录，但路线规划时的路况无法核实，请重新查询。"
    if not condition_summary:
        return final_message, weather_in_structured_answer

    pure_condition_query = (
        not artifact_route and not artifact_candidates
        and executed_tool_names <= {"list_road_conditions", "get_weather"}
    )
    final_message = (
        condition_summary if pure_condition_query else _mixed_evidence_summary(
            condition_summary,
            route=artifact_route,
            candidates=artifact_candidates,
            place_results=list(state.observations.place_detail_results.values()),
            resolved_results=list(state.observations.resolved_poi_results.values()),
            last_tool_results=state.observations.last_tool_results,
            weather_result=weather_result,
            weather_failed=weather_tool_failed,
            tools_used=executed_tool_names,
            query=query,
        )
    )
    weather_in_structured_answer = (
        not pure_condition_query and "get_weather" in executed_tool_names
    )
    if pure_condition_query and "get_weather" in executed_tool_names:
        if weather_result:
            description = weather_result["weather"]
            temperature = weather_result.get("temperature")
            if isinstance(temperature, (int, float)) and not isinstance(temperature, bool):
                description += f"、{temperature:g}°C"
            final_message += f"\n天气参考：{description}。"
            advice = weather_result.get("advice")
            if isinstance(advice, str) and advice.strip():
                final_message += f"{advice.strip()}。"
        elif weather_tool_failed:
            final_message += "\n天气暂时获取不到。"
    return final_message, weather_in_structured_answer


def finalize_response(state: PlannerResponseState, hooks: PlannerResponseHooks) -> dict:
    query = state.query
    active_task_request = state.active_task_request
    agent_elapsed_ms = state.agent_elapsed_ms
    observations = state.observations
    artifact_clarify = observations.artifact_clarify
    artifact_route = observations.artifact_route
    artifact_route_comparison = observations.artifact_route_comparison
    artifact_suggestions = observations.artifact_suggestions
    artifact_candidates = observations.artifact_candidates
    route_kind = observations.route_kind
    turns = state.turns
    verification_diagnosis = state.verification_diagnosis
    verification_failure = state.verification_failure
    verification_retry_exhausted = state.verification_retry_exhausted
    no_path_result = observations.no_path_result
    multiple_route_artifacts = observations.multiple_route_artifacts
    weather_result = observations.weather_result
    weather_tool_failed = observations.weather_tool_failed
    weather_in_structured_answer = state.weather_in_structured_answer
    final_message = state.final_message
    _with_provenance = hooks.with_provenance
    _build_route_message = hooks.build_route_message
    _sanitize_message = hooks.sanitize_message
    PlannerError = hooks.planner_error

    # ---- 收尾：组装响应 ----
    if verification_retry_exhausted:
        reason = reflection.summarize(verification_diagnosis or {})
        prefix = f"{reason}，" if reason else ""
        return _with_provenance(_route_verification_failure_response(
            verification_failure,
            message=f"{prefix}路线未通过独立核验且已无可执行的修正，没有展示路线。",
            turns=turns,
        ))

    if (no_path_result is not None and artifact_route is None
            and artifact_clarify is None and artifact_route_comparison is None):
        route_request = no_path_result["route_request"]
        start_name = str((route_request.get("start") or {}).get("name") or "起点")
        end_name = str((route_request.get("end") or {}).get("name") or "终点")
        mode_name = {"walk": "步行", "bike": "骑行", "drive": "驾车"}.get(
            route_request.get("travel_mode"), "当前出行方式",
        )
        hard_constraints = route_request.get("hard_constraints")
        avoid_steps = isinstance(hard_constraints, dict) and hard_constraints.get("avoid_steps") is True
        conditions = f"{mode_name}且避开已标注台阶" if avoid_steps else mode_name
        feedback = _road_condition_feedback({
            "no_route": True,
            "mode": route_request.get("travel_mode"),
            "road_conditions_applied": no_path_result.get("road_conditions_applied"),
            "road_condition_overview": no_path_result.get("road_condition_overview"),
        }, query)
        return _with_provenance({
            "response_kind": "no_route",
            "message": (f"按当前路网和已记录路况，从{start_name}到{end_name}"
                        f"在{conditions}条件下未找到可通行的完整路线。"
                        "现场通行状态未单独核实。" + feedback),
            "route": None, "route_kind": None,
            "route_state": route_request,
            "no_path_evidence": {"reason_code": "graph_no_path"},
            "candidates": None, "clarify": None, "suggestions": None,
            "turns": turns,
        })

    if multiple_route_artifacts and verification_failure is None:
        message = "完整行程暂未能确认，已计算的单段路线不会作为全程显示，请稍后重试。"
        return _with_provenance({
            "response_kind": "clarify", "message": message,
            "route": None, "route_kind": None, "candidates": None,
            "clarify": {"question": message, "options": []},
            "needs_input": True, "suggestions": None, "turns": turns,
        })

    if artifact_route:
        artifact_route["timings_ms"] = normalize_timings(
            artifact_route.get("timings_ms"), agent=agent_elapsed_ms
        )
    if artifact_clarify:
        return _with_provenance({
            "response_kind": "clarify",
            "message": _sanitize_message(final_message) or artifact_clarify["question"],
            "route": artifact_route, "route_kind": route_kind,
            "candidates": artifact_candidates,
            "clarify": artifact_clarify,
            "suggestions": artifact_suggestions,
            "route_verification": (verification_failure or {}).get("route_verification"),
            "turns": turns,
        })

    if artifact_route_comparison:
        return _with_provenance({
            "response_kind": "route_comparison",
            "message": _build_route_comparison_message(artifact_route_comparison),
            "route": None,
            "route_kind": None,
            "route_comparison": artifact_route_comparison,
            "candidates": None,
            "clarify": None,
            "suggestions": None,
            "turns": turns,
        })

    # A verification failure on the final available turn must not fall through
    # to the API's legacy parser fallback, which does not carry this proof report.
    if verification_failure is not None and artifact_route is None:
        reason = reflection.summarize(verification_diagnosis or {})
        prefix = f"{reason}，" if reason else ""
        return _with_provenance(_route_verification_failure_response(
            verification_failure,
            message=f"{prefix}本轮无法完成修正，没有展示路线。",
            turns=turns,
        ))

    continuation = _prepare_route_continuation(
        state, hooks, artifact_route, artifact_candidates, final_message,
    )
    if continuation.failure_question:
        question = continuation.failure_question
        return _with_provenance({
            "response_kind": "clarify", "message": question,
            "route": None, "route_kind": None, "candidates": None,
            "clarify": {"question": question, "options": []}, "needs_input": True,
            "place_request": None, "suggestions": None, "turns": turns,
        })
    pending_place_request = continuation.pending_place_request
    artifact_candidates = continuation.candidates
    continuation_clarify = continuation.clarify
    final_message = continuation.final_message

    # 防御：LLM 直出文本里若混入 DSML 标记，剥掉
    final_message = _sanitize_message(final_message)

    if not final_message:
        # 循环耗尽/超时但 LLM 没给结论：基于已有 artifact 兜底生成
        if artifact_route:
            final_message = _build_route_message(artifact_route)
        elif artifact_candidates:
            final_message = "帮你找到这些候选地点，选一个我帮你规划路线～"
        else:
            raise PlannerError("Agent 循环结束但没有产出任何结果")

    final_message, weather_in_structured_answer = _apply_road_condition_feedback(
        state, final_message,
    )

    delivered_weather = weather_result if weather_in_structured_answer else None
    if artifact_route and not weather_in_structured_answer and re.search(r"天气|气温|现在.*(?:下雨|下雪)",
                                    (active_task_request or "") + query):
        if weather_result:
            description = weather_result["weather"]
            temperature = weather_result.get("temperature")
            if isinstance(temperature, (int, float)):
                description += f"、{temperature:g}°C"
            final_message += f" 天气参考：{description}。"
            delivered_weather = weather_result
        elif weather_tool_failed:
            final_message += " 天气暂时获取不到；本次路线没有依据天气调整。"
        else:
            final_message += " 本次未取得天气信息；路线仅依据现有道路数据。"

    if artifact_route:
        detour_feedback = _detour_feedback(artifact_route, (active_task_request or "") + " " + query)
        if detour_feedback and detour_feedback not in final_message:
            final_message += detour_feedback
        final_message += _road_condition_feedback(
            artifact_route, (active_task_request or "") + query,
        )

    if continuation_clarify and continuation_clarify["question"] not in final_message:
        final_message += "\n" + continuation_clarify["question"]

    response_kind = "chat"
    if artifact_route:
        response_kind = "route"
    elif artifact_candidates:
        response_kind = "candidates"

    return _with_provenance({
        "response_kind": response_kind,
        "message": final_message,
        "route": artifact_route,
        "weather": delivered_weather,
        "route_kind": route_kind,
        "candidates": artifact_candidates,
        "clarify": continuation_clarify,
        "needs_input": bool(continuation_clarify),
        "place_request": pending_place_request,
        "suggestions": artifact_suggestions,
        "turns": turns,
    })
