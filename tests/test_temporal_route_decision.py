from datetime import datetime, timedelta, timezone

import networkx as nx
import pytest

from agents import tools
from spatial import temporal_routing
from spatial.road_conditions import add_condition, resolve_condition_effects


def _condition(*, start, end, action=None, modes=None, factor=None):
    event = {
        "id": "scheduled-closure",
        "type": "event",
        "name": "scheduled road work",
        "start_time": start,
        "end_time": end,
        "edge": {
            "u": 1, "v": 2, "key": 0, "edges": [[1, 2, 0]],
            "road_name": "East Road",
        },
        "direction": "both",
    }
    if action:
        event.update({"action": action, "affected_modes": modes or ["walk"]})
        if action == "slowdown":
            event["cost_multiplier"] = factor
    else:
        event["blocked_modes"] = ["walk"]
    return event


def _graph():
    graph = nx.MultiDiGraph()
    graph.add_edge(1, 2, key=0, length=500, highway="footway", name="East Road")
    graph.add_edge(1, 3, key=0, length=700, highway="footway", name="West Road")
    graph.add_edge(3, 2, key=0, length=700, highway="footway", name="West Road")
    return graph


def test_departure_time_requires_timezone_and_accepts_rfc3339_offset():
    departure = temporal_routing.parse_departure_time("2026-12-05T08:00:00+08:00")

    assert departure == datetime(2026, 12, 5, 0, tzinfo=timezone.utc).timestamp()
    with pytest.raises(ValueError, match="时区"):
        temporal_routing.parse_departure_time("2026-12-05T08:00:00")


def test_route_edge_eta_uses_applicable_soft_traffic_duration_cost():
    graph = _graph()
    departure = 1_000_000
    base = temporal_routing.route_edge_traversal_windows(
        graph, [[1, 2, 0]], mode="drive", departure_epoch=departure,
    )[0]
    traffic = _condition(
        start=0, end=0, action="slowdown", modes=["drive"], factor=2,
    )
    traffic["source"] = {"kind": "amap_live_traffic"}
    slowed = temporal_routing.route_edge_traversal_windows(
        graph, [[1, 2, 0]], mode="drive", departure_epoch=departure,
        road_conditions=[traffic],
    )[0]

    assert slowed["entry_epoch"] == base["entry_epoch"]
    assert slowed["exit_epoch"] > base["exit_epoch"]
    assert base["distance_m"] == 500
    assert base["distance_from_route_start_m"] == 0


def test_route_edge_eta_reports_cumulative_route_distance_for_live_recheck():
    graph = _graph()
    departure = 1_000_000

    windows = temporal_routing.route_edge_traversal_windows(
        graph, [[1, 3, 0], [3, 2, 0]], mode="walk", departure_epoch=departure,
    )

    assert windows[0]["distance_from_route_start_m"] == 0
    assert windows[0]["distance_m"] == 700
    assert windows[1]["distance_from_route_start_m"] == 700
    assert windows[1]["distance_m"] == 700


def test_future_closure_is_applied_when_edge_arrival_overlaps_its_window():
    graph = _graph()
    graph.add_edge(2, 1, key=0, length=500, highway="footway", name="East Road")
    departure = 1_000_000
    # 500 m takes 6m40s at walking speed; the closure begins before edge exit.
    event = _condition(start=departure + 300, end=departure + 900)

    conditions = temporal_routing.conditions_for_route_paths(
        graph, [event], mode="walk", departure_epoch=departure,
        edge_paths=[[(1, 2, 0)]],
    )

    assert len(conditions) == 1
    assert conditions[0]["direction"] == "route_exact"
    assert conditions[0]["edge"]["exact_edges"] == [[1, 2, 0]]
    assert conditions[0]["id"] == event["id"]
    _, closed, _ = resolve_condition_effects(graph, conditions, "walk", strict=True)
    assert closed == {(1, 2, 0)}


def test_solver_exact_edge_condition_cannot_be_persisted_as_an_admin_event():
    with pytest.raises(ValueError, match="路况影响方向无效"):
        add_condition("event", "temporary route guard", {}, direction="route_exact")


def test_expired_event_is_ignored_when_route_reaches_edge_after_end_time():
    graph = _graph()
    departure = 1_000_000
    # First edge takes about 13m20s; this event is over before the second edge.
    graph[1][3][0]["length"] = 1000
    event = _condition(start=departure + 60, end=departure + 600)
    event["edge"] = {"u": 3, "v": 2, "key": 0, "edges": [[3, 2, 0]],
                     "road_name": "West Road"}

    conditions = temporal_routing.conditions_for_route_paths(
        graph, [event], mode="walk", departure_epoch=departure,
        edge_paths=[[(1, 3, 0), (3, 2, 0)]],
    )

    assert conditions == []


def test_far_future_event_is_not_bound_when_route_arrives_before_it():
    graph = _graph()
    departure = 1_000_000
    event = _condition(start=departure + 24 * 3600, end=departure + 25 * 3600)
    event["edge"] = {"u": 999, "v": 1000, "key": 0,
                     "edges": [[999, 1000, 0]], "road_name": "Future Road"}

    conditions = temporal_routing.conditions_for_route_paths(
        graph, [event], mode="walk", departure_epoch=departure,
        edge_paths=[[(1, 2, 0)]],
    )

    assert conditions == []


def test_invalid_schedule_time_fails_closed():
    graph = _graph()
    event = _condition(start="not-a-time", end=1_000_900)

    with pytest.raises(temporal_routing.TemporalRouteError, match="无效时间"):
        temporal_routing.conditions_for_route_paths(
            graph, [event], mode="walk", departure_epoch=1_000_000,
            edge_paths=[[(1, 2, 0)]],
        )


def test_temporal_planner_replans_after_a_route_edge_conflict():
    graph = _graph()
    departure = 1_000_000
    event = _condition(start=departure + 300, end=departure + 900)
    calls = []

    def plan(*, road_conditions, **_kwargs):
        calls.append(road_conditions)
        closed = any(c.get("direction") == "route_exact" for c in road_conditions)
        if closed:
            edges = [(1, 3, 0), (3, 2, 0)]
        else:
            edges = [(1, 2, 0)]
        return {"recommended_edges": edges, "shortest_edges": edges}

    result, conditions, policy = temporal_routing.compute_route_with_temporal_conditions(
        plan, graph=graph, mode="walk", departure_epoch=departure,
        base_conditions=[], scheduled_conditions=[event], route_kwargs={},
    )

    assert result["recommended_edges"] == [(1, 3, 0), (3, 2, 0)]
    assert len(calls) == 2
    assert conditions[0]["edge"]["exact_edges"] == [[1, 2, 0]]
    assert policy["method"] == "edge_arrival_time_fixed_point"
    assert policy["iterations"] == 2


def test_plan_route_schema_exposes_departure_time_and_scenario_override():
    from agents.dialogue import tool_schemas

    route = next(item["function"] for item in tool_schemas()
                 if item["function"]["name"] == "plan_route")
    properties = route["parameters"]["properties"]

    assert "departure_time" in properties
    assert "scene_query_keyword" in properties
    overrides = properties["decision_scenarios"]["items"]["properties"]["overrides"]["properties"]
    assert "departure_time" in overrides


def test_counterfactual_time_cannot_replace_explicit_departure_time():
    args = {
        "start": {"name": "A"}, "end": {"name": "B"},
        "departure_time": "2026-12-05T08:00:00+08:00",
        "decision_question": "何时出发？",
        "decision_scenarios": [
            {"label": "早些", "overrides": {"departure_time": "2026-12-05T07:30:00+08:00"}},
            {"label": "按原时间", "overrides": {"strategy": "shortest"}},
        ],
    }

    result, artifact = tools._tool_plan_route_scenarios(args, {})

    assert result["error"] == "scenario_changes_explicit_choice"
    assert artifact is None


def test_past_departure_time_is_rejected_without_loading_snapshots(monkeypatch):
    monkeypatch.setattr(
        tools, "_prepare_route_context",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(
            AssertionError("historical route cannot use current snapshots")
        ),
    )
    past = (datetime.now(timezone.utc) - timedelta(hours=1)).isoformat()

    result, artifact = tools._tool_plan_route({
        "start": {"name": "A"}, "end": {"name": "B"},
        "departure_time": past,
    }, {})

    assert result["error"] == "past_departure_not_supported"
    assert artifact is None


def test_past_counterfactual_departure_is_rejected_before_snapshot_load(monkeypatch):
    monkeypatch.setattr(
        tools, "_prepare_route_context",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(
            AssertionError("historical scenario cannot use current snapshots")
        ),
    )
    past = (datetime.now(timezone.utc) - timedelta(hours=1)).isoformat()

    result, artifact = tools._tool_plan_route_scenarios({
        "start": {"name": "A"}, "end": {"name": "B"},
        "decision_question": "采用哪个时刻？",
        "decision_scenarios": [
            {"label": "过去", "overrides": {"departure_time": past}},
            {"label": "现在", "overrides": {"strategy": "shortest"}},
        ],
    }, {})

    assert result["error"] == "past_departure_not_supported"
    assert artifact is None


def test_different_candidate_departure_times_request_clarification(monkeypatch):
    now = datetime.now(timezone.utc)
    early = (now + timedelta(hours=1)).isoformat()
    late = (now + timedelta(hours=2)).isoformat()
    monkeypatch.setattr(tools, "_prepare_route_context", lambda _ctx, **_kwargs: ({
        "_route_conditions_snapshot": [],
        "_route_event_history_snapshot": [],
        "_route_weather_snapshot": {"live": None},
        "_route_condition_version_snapshot": [],
    }, None))

    def plan(args, _context):
        edges = ([(1, 2, 0)] if args["departure_time"] == early
                 else [(1, 3, 0), (3, 2, 0)])
        route = {"mode": "walk", "recommended_edge_ids": edges,
                 "route_state": {"start": {"name": "A"}, "end": {"name": "B"}}}
        return route, {"route": route}

    monkeypatch.setattr(tools, "_tool_plan_route", plan)
    result, artifact = tools._tool_plan_route_scenarios({
        "start": {"name": "A"}, "end": {"name": "B"},
        "decision_question": "何时出发？",
        "decision_scenarios": [
            {"label": "稍早", "overrides": {"departure_time": early}},
            {"label": "稍晚", "overrides": {"departure_time": late}},
        ],
    }, {})

    assert result["decision_status"] == "clarification_needed"
    assert artifact["clarify"]["decision_basis"] == "counterfactual_route_divergence"


def test_unverified_scene_query_schedules_public_source_before_clarifying(monkeypatch):
    monkeypatch.setattr(tools, "_tool_query_road_clues", lambda *_args, **_kwargs: ({
        "clues": [{"clue_id": "clue-1", "status": "pending", "verified": False}],
        "count": 1,
        "message": "found one clue",
    }, None))
    monkeypatch.setattr(
        tools, "_prepare_route_context",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(AssertionError("route must wait")),
    )

    result, artifact = tools._tool_plan_route({
        "start": {"name": "A"}, "end": {"name": "B"},
        "scene_query_keyword": "East Road",
    }, {})

    assert result["decision_status"] == "evidence_query_needed"
    assert result["scene_evidence_query"]["status"] == "unverified_clues_found"
    assert result["next_action"]["arguments"]["source"] == "whu_public_notice"
    assert artifact is None


def test_no_matching_scene_evidence_queries_public_source_before_asking(monkeypatch):
    monkeypatch.setattr(tools, "_tool_query_road_clues", lambda *_args, **_kwargs: ({
        "clues": [], "count": 0, "message": "no matching clues",
    }, None))

    result, artifact = tools._tool_plan_route({
        "start": {"name": "A"}, "end": {"name": "B"},
        "scene_query_keyword": "East Road",
    }, {})

    assert result["decision_status"] == "evidence_query_needed"
    assert result["scene_evidence_query"]["status"] == "no_matching_clues"
    action = result["next_action"]
    assert action["tool"] == "collect_road_clues"
    assert action["arguments"] == {
        "source": "whu_public_notice", "query": "East Road", "place": "East Road",
    }
    assert action["schedule"]["source_id"] == "whu_public_notice_search"
    assert action["schedule"]["covers"] == ["source_material", "validity"]
    assert action["schedule"]["remaining_facts"] == [
        "affected_mode", "direction", "event_state", "road_binding",
    ]
    assert action["schedule"]["probability_model_used"] is False
    assert result["decision_policy"]["method"] == "route_fact_gap_source_scheduling_v1"
    assert result["decision_policy"]["probability_model_used"] is False
    assert artifact is None


def test_route_source_scheduler_uses_observed_fields_to_choose_remaining_source(monkeypatch):
    context = {"_route_scene_collection_source_attempts": {
        "eastroad": ["public_web_search"],
    }}
    monkeypatch.setattr(tools, "_tool_query_road_clues", lambda *_args, **_kwargs: ({
        "clues": [{
            "clue_id": "web-clue", "status": "pending", "verified": False,
            "summary": "网页原文待核", "source_lineage_id": "lineage-web-1",
            "route_fact_presence": ["source_material"],
        }],
        "count": 1, "message": "one pending web clue",
    }, None))

    result, artifact = tools._tool_plan_route({
        "start": {"name": "A"}, "end": {"name": "B"},
        "scene_query_keyword": "East Road",
    }, context)

    evidence = result["scene_evidence_query"]
    schedule = evidence["source_query_schedule"]
    assert result["decision_status"] == "evidence_query_needed"
    assert result["next_action"]["arguments"]["source"] == "whu_public_notice"
    assert evidence["observed_route_facts"] == ["source_material"]
    assert schedule["covers"] == ["additional_source_material", "validity"]
    assert "source_material" not in schedule["remaining_facts"]
    assert evidence["fact_presence_note"].startswith("字段存在只表示")
    assert artifact is None


def test_pending_scene_clue_schedules_first_untried_public_source(monkeypatch):
    monkeypatch.setattr(tools, "_tool_query_road_clues", lambda *_args, **_kwargs: ({
        "clues": [{
            "clue_id": "field-clue", "status": "pending", "verified": False,
            "summary": "现场情况待核", "source_lineage_id": "lineage-field-1",
            "route_fact_presence": ["source_material", "road_binding"],
        }],
        "count": 1, "message": "one pending field clue",
    }, None))

    result, artifact = tools._tool_plan_route({
        "start": {"name": "A"}, "end": {"name": "B"},
        "scene_query_keyword": "East Road",
    }, {})

    assert result["decision_status"] == "evidence_query_needed"
    assert result["next_action"]["arguments"]["source"] == "whu_public_notice"
    assert result["scene_evidence_query"]["attempted_sources"] == []
    assert artifact is None


def test_route_source_scheduler_stops_when_clue_already_has_all_required_fields(monkeypatch):
    context = {"_route_scene_collection_source_attempts": {
        "eastroad": ["public_web_search"],
    }}
    monkeypatch.setattr(tools, "_tool_query_road_clues", lambda *_args, **_kwargs: ({
        "clues": [
            {
                "clue_id": "full-clue-1", "status": "pending", "verified": False,
                "summary": "登记线索待核", "source_lineage_id": "lineage-1",
                "route_fact_presence": [
                    "source_material", "road_binding", "event_state", "validity",
                    "direction", "affected_mode",
                ],
            },
            {
                "clue_id": "full-clue-2", "status": "pending", "verified": False,
                "summary": "另一份材料待核", "source_lineage_id": "lineage-2",
                "route_fact_presence": ["source_material"],
            },
        ],
        "count": 2, "message": "two pending clues",
    }, None))

    result, artifact = tools._tool_plan_route({
        "start": {"name": "A"}, "end": {"name": "B"},
        "scene_query_keyword": "East Road",
    }, context)

    assert result["decision_status"] == "clarification_needed"
    assert result["scene_evidence_query"]["missing_route_facts"] == []
    assert "additional_source_material" in result["scene_evidence_query"]["observed_route_facts"]
    assert result["scene_evidence_query"]["route_fact_sources"][
        "additional_source_material"
    ][0]["independence_verified"] is False
    assert result["scene_evidence_query"]["source_query_schedule"]["status"] == "not_needed"
    assert "next_action" not in result
    assert artifact["clarify"]["decision_basis"] == "unverified_scene_evidence"


def test_route_source_scheduler_does_not_count_reposted_documents_twice(monkeypatch):
    context = {"_route_scene_collection_source_attempts": {
        "eastroad": ["public_web_search", "whu_public_notice_search"],
    }}
    monkeypatch.setattr(tools, "_tool_query_road_clues", lambda *_args, **_kwargs: ({
        "clues": [
            {
                "clue_id": "web-clue", "status": "pending", "verified": False,
                "summary": "原始通知", "source_lineage_id": "same-url-lineage",
                "route_fact_presence": ["source_material", "validity"],
            },
            {
                "clue_id": "notice-clue", "status": "pending", "verified": False,
                "summary": "同一通知转载", "source_lineage_id": "same-url-lineage",
                "route_fact_presence": ["source_material", "validity"],
            },
        ],
        "count": 2, "message": "same notice from two adapters",
    }, None))

    result, artifact = tools._tool_plan_route({
        "start": {"name": "A"}, "end": {"name": "B"},
        "scene_query_keyword": "East Road",
    }, context)

    evidence = result["scene_evidence_query"]
    assert result["decision_status"] == "clarification_needed"
    assert "additional_source_material" in evidence["missing_route_facts"]
    assert "additional_source_material" not in evidence["observed_route_facts"]
    assert evidence["source_query_schedule"]["status"] == "no_eligible_source"
    assert "独立" in evidence["fact_presence_note"]
    assert "next_action" not in result
    assert artifact["clarify"]["decision_basis"] == "unverified_scene_evidence"


def test_route_rechecks_scene_evidence_after_public_collection(monkeypatch):
    context = {"_route_scene_evidence_query": {
        "keyword": "East Road", "status": "no_matching_clues",
        "clues": [], "adopted_clue_count": 0, "unverified_clue_count": 0,
    }}
    monkeypatch.setitem(tools._EXECUTORS, "collect_road_clues", lambda *_args: ({
        "status": "ok", "count": 1,
    }, None))
    collection_result, _ = tools.execute_tool("collect_road_clues", {
        "source": "web", "query": "East Road", "place": "East Road",
    }, context)
    assert collection_result["status"] == "ok"
    assert "_route_scene_evidence_query" not in context

    monkeypatch.setattr(tools, "_tool_query_road_clues", lambda *_args, **_kwargs: ({
        "clues": [{"clue_id": "new-clue", "status": "pending", "verified": False}],
        "count": 1, "message": "new pending clue",
    }, None))
    monkeypatch.setattr(
        tools, "_prepare_route_context",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(AssertionError("route must wait")),
    )

    result, artifact = tools._tool_plan_route({
        "start": {"name": "A"}, "end": {"name": "B"},
        "scene_query_keyword": "East Road",
    }, context)

    assert result["decision_status"] == "evidence_query_needed"
    assert result["scene_evidence_query"]["status"] == "unverified_clues_found"
    assert result["next_action"]["arguments"]["source"] == "whu_public_notice"
    assert result["scene_evidence_query"]["source_query_schedule"]["status"] == "scheduled"
    assert artifact is None


def test_empty_web_collection_schedules_whu_public_notice_before_clarification(monkeypatch):
    context = {}
    monkeypatch.setitem(tools._EXECUTORS, "collect_road_clues", lambda *_args: ({
        "status": "ok", "count": 0,
    }, None))
    tools.execute_tool("collect_road_clues", {
        "source": "web", "query": "East Road", "place": "East Road",
    }, context)
    monkeypatch.setattr(tools, "_tool_query_road_clues", lambda *_args, **_kwargs: ({
        "clues": [], "count": 0, "message": "no matching clues",
    }, None))

    result, artifact = tools._tool_plan_route({
        "start": {"name": "A"}, "end": {"name": "B"},
        "scene_query_keyword": "East Road",
    }, context)

    assert result["decision_status"] == "evidence_query_needed"
    assert result["scene_evidence_query"]["public_collection_attempted"] is True
    assert result["next_action"]["arguments"]["source"] == "whu_public_notice"
    assert result["scene_evidence_query"]["source_query_schedule"]["excluded_candidates"]
    assert artifact is None


def test_pending_web_clue_schedules_public_notice_to_collect_second_source(monkeypatch):
    context = {}
    monkeypatch.setitem(tools._EXECUTORS, "collect_road_clues", lambda *_args: ({
        "status": "ok", "count": 1,
    }, None))
    tools.execute_tool("collect_road_clues", {
        "source": "web", "query": "East Road", "place": "East Road",
    }, context)
    monkeypatch.setattr(tools, "_tool_query_road_clues", lambda *_args, **_kwargs: ({
        "clues": [{"clue_id": "web-clue", "status": "pending", "verified": False}],
        "count": 1, "message": "one pending web clue",
    }, None))

    result, artifact = tools._tool_plan_route({
        "start": {"name": "A"}, "end": {"name": "B"},
        "scene_query_keyword": "East Road",
    }, context)

    assert result["decision_status"] == "evidence_query_needed"
    assert result["next_action"]["arguments"]["source"] == "whu_public_notice"
    assert result["scene_evidence_query"]["attempted_sources"] == ["public_web_search"]
    assert artifact is None


def test_failed_web_source_is_recorded_and_public_notice_can_be_scheduled(monkeypatch):
    context = {}
    monkeypatch.setitem(tools._EXECUTORS, "collect_road_clues", lambda *_args: ({
        "error": "unavailable", "message": "provider timeout",
    }, None))
    failed, _ = tools.execute_tool("collect_road_clues", {
        "source": "web", "query": "East Road", "place": "East Road",
    }, context)
    monkeypatch.setattr(tools, "_tool_query_road_clues", lambda *_args, **_kwargs: ({
        "clues": [], "count": 0, "message": "no matching clues",
    }, None))

    result, artifact = tools._tool_plan_route({
        "start": {"name": "A"}, "end": {"name": "B"},
        "scene_query_keyword": "East Road",
    }, context)

    assert failed["error"] == "unavailable"
    assert result["decision_status"] == "evidence_query_needed"
    assert result["next_action"]["arguments"]["source"] == "whu_public_notice"
    assert artifact is None


def test_route_clarifies_after_both_automatic_sources_are_exhausted(monkeypatch):
    context = {}
    monkeypatch.setitem(tools._EXECUTORS, "collect_road_clues", lambda *_args: ({
        "status": "ok", "count": 0,
    }, None))
    for source in ("web", "whu_public_notice"):
        tools.execute_tool("collect_road_clues", {
            "source": source, "query": "East Road", "place": "East Road",
        }, context)
    monkeypatch.setattr(tools, "_tool_query_road_clues", lambda *_args, **_kwargs: ({
        "clues": [], "count": 0, "message": "no matching clues",
    }, None))

    result, artifact = tools._tool_plan_route({
        "start": {"name": "A"}, "end": {"name": "B"},
        "scene_query_keyword": "East Road",
    }, context)

    assert result["decision_status"] == "clarification_needed"
    assert result["scene_evidence_query"]["attempted_sources"] == [
        "public_web_search", "whu_public_notice_search",
    ]
    manual_request = result["manual_evidence_request"]
    assert manual_request["review_required"] is True
    assert "不会因为提交材料就自动改路线" in manual_request["message"]
    assert {item["tool"] for item in manual_request["options"]} == {
        "collect_road_clues", "report_field_clue",
    }
    assert any("通知原文" in item["prompt"] for item in manual_request["options"])
    assert any("观察时间" in item["prompt"] for item in manual_request["options"])
    assert "next_action" not in result
    assert artifact["clarify"]["decision_basis"] == "public_scene_evidence_unavailable"


def test_route_source_scheduler_respects_remaining_agent_deadline(monkeypatch):
    import time

    from agents.deadline import shared_deadline

    monkeypatch.setattr(tools, "_tool_query_road_clues", lambda *_args, **_kwargs: ({
        "clues": [], "count": 0, "message": "no matching clues",
    }, None))
    with shared_deadline(time.monotonic() + 0.1):
        result, artifact = tools._tool_plan_route({
            "start": {"name": "A"}, "end": {"name": "B"},
            "scene_query_keyword": "East Road",
        }, {})

    assert result["decision_status"] == "clarification_needed"
    assert result["scene_evidence_query"]["source_query_schedule"]["status"] == "no_eligible_source"
    assert result["scene_evidence_query"]["source_query_schedule"]["reason"] == (
        "no_available_source_covers_missing_facts_before_deadline"
    )
    assert "next_action" not in result
    assert artifact["clarify"]["decision_basis"] == "no_eligible_source_for_missing_route_facts"


def test_future_departure_does_not_request_current_traffic_or_weather(monkeypatch):
    import time

    captured = {}
    graph = nx.MultiDiGraph()

    def prepare(_ctx, **kwargs):
        captured.update(kwargs)
        return ({
            "_route_graph_snapshot": graph,
            "_route_conditions_snapshot": [],
            "_route_event_history_snapshot": [],
            "_route_weather_snapshot": {"live": {"weather": "雨"}},
            "_route_plan_now_epoch": time.time(),
        }, None)

    monkeypatch.setattr(tools, "_prepare_route_context", prepare)
    monkeypatch.setattr(tools, "_plan_common", lambda *_args: (graph, graph, "drive", None))
    monkeypatch.setattr(tools, "_resolve_endpoint", lambda *_args: (None, None, {
        "error": "endpoint_unresolved", "message": "missing endpoint",
    }))
    future = datetime.fromtimestamp(time.time() + 3600, tz=timezone.utc).isoformat()

    result, artifact = tools._tool_plan_route({
        "start": {"name": "A"}, "end": {"name": "B"},
        "mode": "drive", "departure_time": future,
    }, {})

    assert captured["route_modes"] is None
    assert captured["load_current_weather"] is False
    assert result["error"] == "endpoint_unresolved"
    assert artifact is None
