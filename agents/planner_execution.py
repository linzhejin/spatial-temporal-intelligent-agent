"""执行 Agent 的模型调用、工具调用和路线核验重试循环。"""

import logging
import re
from dataclasses import dataclass
from typing import Callable

from agents.planner_tool_observations import PlannerToolObservations


@dataclass(frozen=True)
class PlannerLoopRequest:
    query: str
    context: object
    history: object
    coord_start: object
    coord_end: object
    coord_waypoints: object
    travel_mode: str | None
    uid: str | None
    active_task_request: str
    constraint_query: str
    allow_preferences: bool
    active_weights: object
    avoid_slope: bool
    avoid_steps: bool
    tool_runtime: object
    tool_trace_callback: Callable[[dict], None] | None
    provenance_recorder: object
    client: object
    messages: list
    started_monotonic: float


@dataclass(frozen=True)
class PlannerLoopHooks:
    model: str
    tool_schemas: list
    route_tools: set[str]
    max_turns: int
    time_budget_s: float
    max_reflection_attempts: int
    reflection_min_budget_s: float
    llm_max_tokens: int
    manual_map_start_ref: Callable[[object], dict | None]
    explicit_start_name: Callable[[str], str | None]
    asks_for_origin: Callable[[str], bool]
    serialize_result: Callable[[object], str]
    diagnose_route_failure: Callable[[dict], dict]
    build_reflection_message: Callable[[dict, int], str]
    route_verification_failure_response: Callable[..., dict]
    planner_error: type[Exception]
    logger: logging.Logger
    monotonic: Callable[[], float]
    perf_counter: Callable[[], float]


@dataclass(frozen=True)
class PlannerLoopResult:
    observations: PlannerToolObservations
    weather_in_structured_answer: bool
    final_message: str
    turns: int
    agent_elapsed_ms: float
    verification_diagnosis: dict | None
    verification_failure: dict | None
    verification_retry_exhausted: bool
    direct_response: dict | None = None


def execute_loop(request: PlannerLoopRequest, hooks: PlannerLoopHooks) -> PlannerLoopResult:
    """运行模型与工具交替循环，并返回供响应组装使用的状态。"""
    started = request.started_monotonic
    client = request.client
    messages = request.messages

    observations = PlannerToolObservations()
    weather_in_structured_answer = False
    final_message = ""
    turns = 0
    agent_elapsed_ms = 0.0
    verification_repair_attempts = 0
    verification_failure = None
    verification_diagnosis = None
    verification_retry_exhausted = False
    active_weights = request.active_weights
    avoid_slope = request.avoid_slope

    def reflection_budget_available() -> bool:
        """剩余轮次与时间是否还够一次定向修正。"""
        if turns >= hooks.max_turns - 1:
            return False
        return (
            hooks.monotonic() - started
            <= hooks.time_budget_s - hooks.reflection_min_budget_s
        )

    for _ in range(hooks.max_turns):
        if hooks.monotonic() - started > hooks.time_budget_s:
            hooks.logger.warning(
                "Agent 循环超时（%.1fs），基于已有结果收尾",
                hooks.monotonic() - started,
            )
            break
        turns += 1

        try:
            llm_started = hooks.perf_counter()
            response = client.chat.completions.create(
                model=hooks.model,
                messages=messages,
                tools=hooks.tool_schemas,
                temperature=0.0,
                max_tokens=hooks.llm_max_tokens,
            )
            agent_elapsed_ms += (hooks.perf_counter() - llm_started) * 1000
        except Exception as error:
            agent_elapsed_ms += (hooks.perf_counter() - llm_started) * 1000
            if verification_failure is not None:
                return PlannerLoopResult(
                    observations=observations,
                    weather_in_structured_answer=weather_in_structured_answer,
                    final_message="",
                    turns=turns,
                    agent_elapsed_ms=agent_elapsed_ms,
                    verification_diagnosis=verification_diagnosis,
                    verification_failure=verification_failure,
                    verification_retry_exhausted=verification_retry_exhausted,
                    direct_response=hooks.route_verification_failure_response(
                        verification_failure,
                        message="路线未通过独立核验，定向修正请求失败，没有显示路线。",
                        turns=turns,
                    ),
                )
            raise hooks.planner_error(
                f"LLM 调用失败: {type(error).__name__}: {error}"
            ) from error

        message = response.choices[0].message
        tool_calls = getattr(message, "tool_calls", None)

        if not tool_calls:
            final_message = (message.content or "").strip()
            break

        messages.append(message.model_dump(exclude_none=True))

        add_verification_repair_instruction = False
        for call_index, tool_call in enumerate(tool_calls):
            name = tool_call.function.name
            is_verification_repair = False
            if name in hooks.route_tools and verification_failure is not None:
                if (
                    verification_repair_attempts >= hooks.max_reflection_attempts
                    or not reflection_budget_available()
                ):
                    verification_retry_exhausted = True
                    result = {
                        "error": "route_verification_retry_exhausted",
                        "message": "定向修正机会已用完，本次路线调用未执行。",
                    }
                    messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": tool_call.id,
                            "content": hooks.serialize_result(result),
                        }
                    )
                    if request.tool_trace_callback:
                        request.tool_trace_callback(
                            {
                                "tool_name": name,
                                "argument_keys": [],
                                "outcome": "skipped_after_route_verification_retry",
                                "artifact_kind": None,
                            }
                        )
                    request.tool_runtime.append_skipped_tool_results(
                        messages,
                        tool_calls[call_index + 1 :],
                        error_code="not_executed_after_route_verification_failure",
                        message="路线修正机会已用完，本轮后续工具调用未执行。",
                        trace_outcome="skipped_after_route_verification_retry",
                        serialize_result=hooks.serialize_result,
                    )
                    break
                verification_repair_attempts += 1
                is_verification_repair = True

            manual_start = hooks.manual_map_start_ref(request.coord_start)
            # 本轮明确给出的起点优先，未补充起点时沿用原任务中的地点。
            explicit_start = (
                hooks.explicit_start_name(request.query)
                or hooks.explicit_start_name(request.active_task_request)
            )
            manual_start_applies = bool(
                manual_start
                and (not explicit_start or explicit_start == manual_start["name"])
            )
            result, artifact, args, active_weights, avoid_slope = (
                request.tool_runtime.execute_model_call(
                    name,
                    tool_call.function.arguments,
                    route_tools=hooks.route_tools,
                    tool_query=request.constraint_query if name in hooks.route_tools else request.query,
                    uid=request.uid,
                    manual_start=manual_start,
                    manual_start_applies=manual_start_applies,
                    asks_for_origin=hooks.asks_for_origin,
                    allow_preferences=request.allow_preferences,
                    active_weights=active_weights,
                    avoid_slope=avoid_slope,
                    avoid_steps=request.avoid_steps,
                )
            )

            observations.record_tool_result(
                name,
                args,
                result,
                artifact,
                route_tool=name in hooks.route_tools,
                sequential_route_request=bool(
                    re.search(
                        r"(?:先|首先).*?(?:再|然后|接着|随后|最后)",
                        request.active_task_request + request.query,
                    )
                ),
            )

            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": tool_call.id,
                    "content": hooks.serialize_result(result),
                }
            )

            observations.record_no_path_result(name, result, verification_failure)

            if (
                name in hooks.route_tools
                and isinstance(result, dict)
                and result.get("error")
                in {"route_verification_failed", "route_verification_unknown"}
            ):
                observations.discard_unverified_route()
                verification_failure = result
                verification_diagnosis = hooks.diagnose_route_failure(
                    result.get("route_verification") or result
                )
                request.provenance_recorder.add_influence(
                    verification_diagnosis.get("primary_conflict")
                )
                if (
                    verification_repair_attempts >= hooks.max_reflection_attempts
                    or not reflection_budget_available()
                    or verification_diagnosis.get("should_give_up")
                ):
                    verification_retry_exhausted = True
                else:
                    add_verification_repair_instruction = True
                request.tool_runtime.append_skipped_tool_results(
                    messages,
                    tool_calls[call_index + 1 :],
                    error_code="not_executed_after_route_verification_failure",
                    message="前一条路线未通过独立核验，本轮其余工具调用未执行。",
                    trace_outcome="skipped_after_route_verification_failure",
                    serialize_result=hooks.serialize_result,
                )
                break

            if is_verification_repair:
                if not observations.artifact_route and not observations.artifact_clarify:
                    verification_retry_exhausted = True
                request.tool_runtime.append_skipped_tool_results(
                    messages,
                    tool_calls[call_index + 1 :],
                    error_code="not_executed_after_route_verification_retry",
                    message="路线修正调用已完成，本轮后续工具调用未执行。",
                    trace_outcome="skipped_after_route_verification_retry",
                    serialize_result=hooks.serialize_result,
                )
                break

        if add_verification_repair_instruction:
            messages.append(
                {
                    "role": "system",
                    "content": hooks.build_reflection_message(
                        verification_diagnosis or {}, verification_repair_attempts + 1
                    ),
                }
            )

        if verification_retry_exhausted:
            break
        if (
            observations.no_path_result is not None
            and observations.artifact_route is None
            and observations.artifact_clarify is None
            and observations.artifact_route_comparison is None
        ):
            break
        if observations.artifact_clarify:
            break
        if observations.artifact_route:
            break
        if observations.artifact_route_comparison:
            break

    return PlannerLoopResult(
        observations=observations,
        weather_in_structured_answer=weather_in_structured_answer,
        final_message=final_message,
        turns=turns,
        agent_elapsed_ms=agent_elapsed_ms,
        verification_diagnosis=verification_diagnosis,
        verification_failure=verification_failure,
        verification_retry_exhausted=verification_retry_exhausted,
    )
