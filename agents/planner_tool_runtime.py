"""Per-run tool execution state and safe activity tracing for the planner."""

import logging
import json
import re
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

logger = logging.getLogger(__name__)


@dataclass
class PlannerToolRuntime:
    """Keep tool snapshots and trace state scoped to one planner invocation."""

    execute_backend: Callable
    provenance_recorder: Any
    external_trace_callback: Callable[[dict], None] | None = None
    context: dict | None = None
    proof_identity: dict | None = None
    weather_state: dict = field(default_factory=dict)
    scene_collection_attempts: list = field(default_factory=list)
    scene_collection_source_attempts: dict = field(default_factory=dict)

    def trace(self, payload: dict) -> None:
        try:
            payload = payload if isinstance(payload, dict) else {}
            self.provenance_recorder.add_activity(
                payload.get("tool_name"),
                argument_keys=payload.get("argument_keys"),
                outcome=payload.get("outcome"),
                artifact_kind=payload.get("artifact_kind"),
            )
        except Exception:
            logger.warning("溯源活动登记失败（忽略）", exc_info=True)
        if self.external_trace_callback is not None:
            self.external_trace_callback(payload)

    def record_tool_result(self, name, args, result, artifact) -> None:
        artifact_kind = next(
            (kind for key, kind in (("route", "route"),
                                    ("candidates", "candidates"),
                                    ("clarify", "clarify"),
                                    ("suggestions", "suggestions"),
                                    ("route_comparison", "route_comparison"))
             if isinstance(artifact, dict) and key in artifact),
            None,
        )
        trace_item = {
            "tool_name": name,
            "argument_keys": sorted(args) if isinstance(args, dict) else [],
            "outcome": "tool_error" if isinstance(result, dict) and result.get("error")
            else "success",
            "artifact_kind": artifact_kind,
        }
        if (name in {"plan_route", "plan_via_route", "plan_itinerary",
                     "plan_tour", "plan_multimodal_route"}
                and trace_item["outcome"] == "tool_error"
                and isinstance(result, dict)
                and result.get("error") == "route_not_found"
                and result.get("reason_code") == "graph_no_path"
                and isinstance(result.get("request_digest"), str)
                and re.fullmatch(r"[0-9a-f]{64}", result["request_digest"])):
            trace_item["error_code"] = "graph_no_path"
            trace_item["request_digest"] = result["request_digest"]
        if (name == "list_road_conditions" and trace_item["outcome"] == "success"
                and isinstance(result, dict)
                and isinstance(result.get("conditions"), list)):
            conditions = result["conditions"]
            ids = [item.get("id") for item in conditions if isinstance(item, dict)]
            if (len(conditions) <= 128 and len(ids) == len(conditions)
                    and all(isinstance(value, str) and 0 < len(value) <= 80 for value in ids)
                    and len(set(ids)) == len(ids)):
                trace_item["road_event_ids"] = sorted(ids)
        self.trace(trace_item)

    def finish_response(
        self,
        response: Any,
        *,
        verification_getter: Callable[[dict], dict | None],
        on_finished: Callable[[dict], None] | None = None,
    ) -> Any:
        """Attach the run provenance record before handing off a final response."""
        if not isinstance(response, dict):
            return response
        try:
            verification = verification_getter(response)
            response["provenance"] = self.provenance_recorder.finish(
                response_kind=response.get("response_kind"),
                artifact_kinds=[
                    kind for kind, present in (
                        ("route", response.get("route")),
                        ("candidates", response.get("candidates")),
                        ("clarify", response.get("clarify")),
                        ("suggestions", response.get("suggestions")),
                        ("route_comparison", response.get("route_comparison")),
                    ) if present
                ],
                verification_status=verification.get("status")
                if isinstance(verification, dict) else None,
                turns=response.get("turns"),
            )
        except Exception:
            logger.warning("溯源记录封口失败（忽略）", exc_info=True)
        if on_finished is not None:
            on_finished(response)
        return response

    def execute_model_call(
        self,
        name: str,
        raw_arguments: str | None,
        *,
        route_tools: set[str],
        tool_query: str,
        uid: str | None,
        manual_start: dict | None,
        manual_start_applies: bool,
        asks_for_origin: Callable[[str], bool],
        allow_preferences: bool,
        active_weights: Any,
        avoid_slope: bool,
        avoid_steps: bool,
    ) -> tuple[Any, Any, Any, Any, bool]:
        """Parse and execute one model tool call with route safeguards applied."""
        args = {}
        try:
            args = json.loads(raw_arguments or "{}")
        except json.JSONDecodeError:
            result = {"error": "invalid_args", "message": "参数不是合法 JSON，请修正后重试"}
            self.trace({
                "tool_name": name,
                "argument_keys": [],
                "outcome": "invalid_args",
                "artifact_kind": None,
            })
            return result, None, args, active_weights, avoid_slope

        if (name == "ask_user" and manual_start_applies and isinstance(args, dict)
                and asks_for_origin(args.get("question", ""))):
            result = {
                "message": "用户已经在地图上手动选定起点，精确坐标已随请求提供。"
                           "请直接以该坐标作为起点继续处理，不要再次询问起点。"
            }
            artifact = None
        else:
            if name in route_tools and isinstance(args, dict):
                if manual_start_applies:
                    args["start"] = manual_start
                if not allow_preferences:
                    args.pop("weights", None)
                elif active_weights and "weights" not in args:
                    args["weights"] = active_weights
                elif args.get("weights"):
                    active_weights = args["weights"]
                constraints = args.get("constraints")
                if isinstance(constraints, dict):
                    avoid_slope = avoid_slope or constraints.get("slope") == "avoid"
                if avoid_slope:
                    args["constraints"] = {
                        **(constraints if isinstance(constraints, dict) else {}),
                        "slope": "avoid",
                    }
                if avoid_steps:
                    args["constraints"] = {
                        **(args.get("constraints") or {}),
                        "avoid_steps": True,
                    }
            try:
                result, artifact = self.execute(
                    name,
                    args,
                    {"query": tool_query, "uid": uid},
                    record_trace=False,
                )
            except Exception:
                self.trace({
                    "tool_name": name,
                    "argument_keys": sorted(args) if isinstance(args, dict) else [],
                    "outcome": "exception",
                    "artifact_kind": None,
                })
                raise

        self.record_tool_result(name, args, result, artifact)
        return result, artifact, args, active_weights, avoid_slope

    def append_skipped_tool_results(
        self,
        messages: list[dict],
        tool_calls: list,
        *,
        error_code: str,
        message: str,
        trace_outcome: str,
        serialize_result: Callable[[dict], str],
    ) -> None:
        """Complete tool-call protocol entries for calls deliberately not run."""
        for tool_call in tool_calls:
            tool_name = tool_call.function.name
            messages.append({
                "role": "tool",
                "tool_call_id": tool_call.id,
                "content": serialize_result({"error": error_code, "message": message}),
            })
            self.trace({
                "tool_name": tool_name,
                "argument_keys": [],
                "outcome": trace_outcome,
                "artifact_kind": None,
            })

    def execute(self, name, args, tool_context, *, record_trace=True):
        """Execute one tool while sharing only snapshots owned by this run."""
        tool_context = dict(tool_context)
        if "_route_weather_snapshot" in self.weather_state:
            tool_context.setdefault("_route_weather_snapshot",
                                    self.weather_state["_route_weather_snapshot"])
        if self.scene_collection_attempts:
            tool_context["_route_scene_collection_attempts"] = list(
                self.scene_collection_attempts,
            )
        else:
            tool_context.pop("_route_scene_collection_attempts", None)
        if self.scene_collection_source_attempts:
            tool_context["_route_scene_collection_source_attempts"] = {
                key: list(sources)
                for key, sources in self.scene_collection_source_attempts.items()
            }
        else:
            tool_context.pop("_route_scene_collection_source_attempts", None)
        if isinstance(self.context, dict) and isinstance(self.context.get("task_revision"), int):
            tool_context.setdefault("task_revision", self.context["task_revision"])
        if self.proof_identity is not None:
            tool_context["_route_proof_identity"] = self.proof_identity
        try:
            result, artifact = self.execute_backend(name, args, tool_context)
        except Exception:
            if record_trace:
                self.trace({
                    "tool_name": name,
                    "argument_keys": sorted(args) if isinstance(args, dict) else [],
                    "outcome": "exception",
                    "artifact_kind": None,
                })
            raise
        if "_route_weather_snapshot" in tool_context:
            self.weather_state["_route_weather_snapshot"] = tool_context["_route_weather_snapshot"]
        if name == "collect_road_clues":
            attempts = tool_context.get("_route_scene_collection_attempts")
            if isinstance(attempts, list):
                self.scene_collection_attempts[:] = attempts
            source_attempts = tool_context.get("_route_scene_collection_source_attempts")
            if isinstance(source_attempts, dict):
                self.scene_collection_source_attempts = {
                    key: list(sources)
                    for key, sources in source_attempts.items()
                    if isinstance(key, str) and isinstance(sources, list)
                }
        if record_trace:
            self.record_tool_result(name, args, result, artifact)
        return result, artifact
