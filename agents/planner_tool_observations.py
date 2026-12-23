"""Accumulate tool results that belong to one planner run."""

import json
from dataclasses import dataclass, field
from typing import Any


@dataclass(slots=True)
class PlannerToolObservations:
    artifact_clarify: Any = None
    artifact_route: Any = None
    artifact_route_comparison: Any = None
    artifact_suggestions: Any = None
    artifact_candidates: Any = None
    route_kind: str | None = None
    multiple_route_artifacts: bool = False
    no_path_result: Any = None
    weather_result: Any = None
    weather_tool_failed: bool = False
    road_condition_result: Any = None
    road_condition_failed: bool = False
    place_detail_results: dict = field(default_factory=dict)
    resolved_poi_results: dict = field(default_factory=dict)
    last_tool_results: dict = field(default_factory=dict)
    executed_tool_names: set[str] = field(default_factory=set)

    def record_tool_result(self, name: str, args: dict, result: Any, artifact: Any,
                           *, route_tool: bool = False,
                           sequential_route_request: bool = False) -> None:
        """Store the user-visible artifacts and evidence from one tool call."""
        self.executed_tool_names.add(name)
        tool_identity = json.dumps(args, ensure_ascii=False, sort_keys=True, default=str)
        self.last_tool_results[(name, tool_identity)] = result
        if name == "get_place_details":
            self.place_detail_results[tool_identity] = result
        if name == "resolve_poi":
            self.resolved_poi_results[tool_identity] = result

        if name == "list_road_conditions":
            if (isinstance(result, dict) and not result.get("error")
                    and isinstance(result.get("conditions"), list)):
                self.road_condition_result, self.road_condition_failed = result, False
            else:
                self.road_condition_result, self.road_condition_failed = None, True

        if name == "get_weather" and isinstance(result, dict):
            if result.get("error"):
                self.weather_result, self.weather_tool_failed = None, True
            elif isinstance(result.get("weather"), str) and result["weather"]:
                self.weather_result, self.weather_tool_failed = result, False
            else:
                self.weather_result, self.weather_tool_failed = None, True

        if (route_tool and self.artifact_route is not None
                and isinstance(result, dict) and result.get("error")
                and sequential_route_request):
            self.multiple_route_artifacts = True

        if not artifact:
            return
        if "route" in artifact:
            if self.artifact_route is not None and artifact["route"] is not None:
                self.multiple_route_artifacts = True
            self.artifact_route = artifact["route"]
            self.route_kind = artifact.get("route_kind", "direct")
        if "candidates" in artifact:
            self.artifact_candidates = artifact["candidates"]
        if "clarify" in artifact:
            self.artifact_clarify = artifact["clarify"]
        if "suggestions" in artifact:
            self.artifact_suggestions = artifact["suggestions"]
        if "route_comparison" in artifact:
            self.artifact_route_comparison = artifact["route_comparison"]

    def record_no_path_result(self, name: str, result: Any,
                              verification_failure: Any = None) -> None:
        """Retain the typed direct-route no-path response for final wording."""
        if (name == "plan_route" and verification_failure is None
                and isinstance(result, dict)
                and result.get("error") == "route_not_found"
                and result.get("reason_code") == "graph_no_path"
                and isinstance(result.get("route_request"), dict)):
            self.no_path_result = result

    def discard_unverified_route(self) -> None:
        """Remove only route claims invalidated by an independent check."""
        self.artifact_route = None
        self.route_kind = None
        self.artifact_clarify = None
