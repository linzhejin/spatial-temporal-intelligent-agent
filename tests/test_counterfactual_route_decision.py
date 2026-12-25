from datetime import datetime, timezone

from agents import tools


def _route(edges, *, mode="walk", start="A", end="B"):
    return {
        "mode": mode,
        "recommended_edge_ids": edges,
        "start_name": start,
        "end_name": end,
        "distance_m": 120.0,
        "duration_min": 2.0,
        "route_state": {
            "start": {"name": start, "type": "poi"},
            "end": {"name": end, "type": "poi"},
        },
    }


def _args(**scenario_overrides):
    scenarios = [
        {"label": label, "overrides": override}
        for label, override in scenario_overrides.items()
    ]
    return {
        "start": {"name": "A"},
        "end": {"name": "B"},
        "decision_question": "你更倾向哪种路线？",
        "decision_scenarios": scenarios,
    }


def test_same_verified_route_across_hypotheses_is_committed(monkeypatch):
    snapshot = {"closed": []}
    graph = object()
    monkeypatch.setattr(tools, "_prepare_route_context", lambda _ctx, **_kwargs: ({
        "_route_graph_snapshot": graph,
        "_route_conditions_snapshot": snapshot,
        "_route_weather_snapshot": {"live": None},
    }, None))
    seen_snapshots = []

    def plan(_args, context):
        seen_snapshots.append(context["_route_conditions_snapshot"])
        route = _route([(1, 2, 0)])
        return route, {"route": route}

    monkeypatch.setattr(tools, "_tool_plan_route", plan)
    result, artifact = tools._tool_plan_route_scenarios(
        _args(**{"shorter": {"strategy": "shortest"}, "flatter": {"strategy": "flat"}}),
        {"query": "走方便些"},
    )

    assert result["decision_status"] == "route_invariant"
    assert result["decision_policy"]["scenario_count"] == 2
    assert artifact["route"]["recommended_edge_ids"] == [(1, 2, 0)]
    assert seen_snapshots == [snapshot, snapshot]
    assert seen_snapshots[0] is seen_snapshots[1]


def test_different_routes_request_clarification_without_committing(monkeypatch):
    monkeypatch.setattr(tools, "_prepare_route_context", lambda _ctx, **_kwargs: ({
        "_route_conditions_snapshot": [],
    }, None))

    def plan(args, _context):
        edges = [(1, 2, 0)] if args.get("strategy") == "shortest" else [(1, 3, 0), (3, 2, 0)]
        route = _route(edges)
        return route, {"route": route}

    monkeypatch.setattr(tools, "_tool_plan_route", plan)
    result, artifact = tools._tool_plan_route_scenarios(
        _args(**{"shortest": {"strategy": "shortest"}, "flat": {"strategy": "flat"}}),
        {},
    )

    assert result["decision_status"] == "clarification_needed"
    assert artifact["clarify"]["options"] == ["shortest", "flat"]
    assert artifact["clarify"]["decision_basis"] == "counterfactual_route_divergence"
    assert "route" not in artifact


def test_feasibility_divergence_requests_clarification(monkeypatch):
    monkeypatch.setattr(tools, "_prepare_route_context", lambda _ctx, **_kwargs: ({}, None))

    def plan(args, _context):
        if args.get("strategy") == "flat":
            return {"error": "route_not_found", "reason_code": "graph_no_path"}, None
        route = _route([(1, 2, 0)])
        return route, {"route": route}

    monkeypatch.setattr(tools, "_tool_plan_route", plan)
    result, artifact = tools._tool_plan_route_scenarios(
        _args(**{"shortest": {"strategy": "shortest"}, "flat": {"strategy": "flat"}}),
        {},
    )

    assert result["decision_status"] == "clarification_needed"
    assert result["scenario_results"][1]["feasible"] is False
    assert artifact["clarify"]["options"] == ["shortest", "flat"]


def test_unverified_scenario_fails_closed_instead_of_committing_other_route(monkeypatch):
    monkeypatch.setattr(tools, "_prepare_route_context", lambda _ctx, **_kwargs: ({}, None))

    def plan(args, _context):
        if args.get("strategy") == "flat":
            return {"error": "endpoint_unresolved"}, None
        route = _route([(1, 2, 0)])
        return route, {"route": route}

    monkeypatch.setattr(tools, "_tool_plan_route", plan)
    result, artifact = tools._tool_plan_route_scenarios(
        _args(**{"shortest": {"strategy": "shortest"}, "flat": {"strategy": "flat"}}),
        {},
    )

    assert result["error"] == "decision_scenario_evaluation_failed"
    assert artifact is None


def test_confirmed_hard_constraint_cannot_be_relaxed_by_a_scenario(monkeypatch):
    args = _args(**{"relaxed": {"constraints": {"avoid_steps": False}},
                    "strict": {"constraints": {"avoid_steps": True}}})
    args["constraints"] = {"avoid_steps": True}

    result, artifact = tools._tool_plan_route_scenarios(args, {})

    assert result["error"] == "scenario_relaxes_confirmed_constraint"
    assert artifact is None


def test_mode_scenario_cannot_replace_a_supplied_mode():
    args = _args(**{"walking": {"mode": "walk"}, "cycling": {"mode": "bike"}})
    args["mode"] = "walk"

    result, artifact = tools._tool_plan_route_scenarios(args, {})

    assert result["error"] == "scenario_changes_explicit_choice"
    assert artifact is None


def test_scenario_cannot_replace_a_user_named_endpoint():
    args = _args(**{"north gate": {"end": {"name": "北门"}},
                    "south gate": {"end": {"name": "南门"}}})

    result, artifact = tools._tool_plan_route_scenarios(args, {})

    assert result["error"] == "scenario_changes_explicit_endpoint"
    assert artifact is None


def test_same_name_endpoint_scenarios_can_disambiguate_candidate_ids(monkeypatch):
    monkeypatch.setattr(tools, "_prepare_route_context", lambda _ctx, **_kwargs: ({}, None))
    seen_ids = []

    def plan(args, _context):
        seen_ids.append(args["end"].get("poi_id"))
        route = _route([(1, 2, 0)])
        route["route_state"]["end"] = args["end"]
        return route, {"route": route}

    monkeypatch.setattr(tools, "_tool_plan_route", plan)
    args = _args(**{
        "candidate one": {"end": {"name": "B", "poi_id": "poi_a"}},
        "candidate two": {"end": {"name": "B", "poi_id": "poi_b"}},
    })

    result, artifact = tools._tool_plan_route_scenarios(args, {})

    assert result["decision_status"] == "clarification_needed"
    assert artifact["clarify"]["options"] == ["candidate one", "candidate two"]
    assert seen_ids == ["poi_a", "poi_b"]


def test_plan_route_schema_exposes_counterfactual_scenarios():
    from agents.dialogue import tool_schemas

    route = next(item["function"] for item in tool_schemas()
                 if item["function"]["name"] == "plan_route")
    properties = route["parameters"]["properties"]

    assert properties["decision_scenarios"]["maxItems"] == 4
    assert properties["decision_question"]["maxLength"] == 240
    assert properties["execution_policy"]["required"] == ["arrival_deadline"]
    assert "fallback_label" not in properties["execution_policy"]["required"]
    assert properties["decision_scenarios"]["items"]["properties"]["observation_outcome"]["enum"] == [
        "verified_open", "verified_closed", "unknown",
    ]


def test_public_plan_route_executor_dispatches_counterfactual_requests(monkeypatch):
    expected_result = {"decision_status": "clarification_needed"}
    expected_artifact = {"clarify": {"question": "哪种方式？", "options": ["步行", "骑行"]}}
    monkeypatch.setattr(
        tools, "_tool_plan_route_scenarios",
        lambda _args, _ctx: (expected_result, expected_artifact),
    )

    result, artifact = tools.execute_tool(
        "plan_route",
        {"decision_scenarios": [{}, {}]},
        {},
    )

    assert result == expected_result
    assert artifact == expected_artifact


def test_conditional_route_returns_shared_prefix_policy_and_unknown_fallback(monkeypatch):
    now = datetime.now(timezone.utc).timestamp()
    deadline = datetime.fromtimestamp(now + 10 * 60, timezone.utc).isoformat()
    monkeypatch.setattr(tools, "_query_scene_evidence", lambda *_args, **_kwargs: (None, None))
    monkeypatch.setattr(tools, "_prepare_route_context", lambda *_args, **_kwargs: ({
        "_route_graph_snapshot": object(),
        "_route_conditions_snapshot": [],
        "_route_event_history_snapshot": [],
        "_route_weather_snapshot": {"live": None},
        "_route_condition_version_snapshot": [],
    }, None))
    monkeypatch.setattr(tools, "_conditional_prefix_durations", lambda *_args: {
        "确认开放": 120, "确认封闭": 130, "未知或超时": 125,
    })
    monkeypatch.setattr(tools, "_conditional_prefix_distance_m", lambda *_args: 80)

    def plan(args, _context):
        closed = bool((args.get("constraints") or {}).get("excluded_edge_ids"))
        edges = ([(1, 2, 0), (2, 5, 0), (5, 4, 0)] if closed
                 else [(1, 2, 0), (2, 3, 0), (3, 4, 0)])
        route = _route(edges)
        route["duration_min"] = 5.0 if closed else 3.0
        route["recommended"] = [
            {"lng": 114.0, "lat": 30.0}, {"lng": 114.001, "lat": 30.0},
            {"lng": 114.002, "lat": 30.0},
        ]
        route.update({"start": {"name": "A"}, "end": {"name": "B"},
                      "steps": [], "distance_m": 300, "recommended_length_m": 300})
        route["route_state"].update({
            "hard_constraints": args.get("constraints") or {},
            "travel_mode": "walk",
        })
        route["route_verification"] = {"status": "pass", "field_truth_verified": False}
        return route, {"route": route}

    monkeypatch.setattr(tools, "_tool_plan_route", plan)
    args = {
        "start": {"name": "A"}, "end": {"name": "B"}, "mode": "walk",
        "decision_question": "前方道路是否已核实开放？",
        "execution_policy": {"fallback_label": "未知或超时", "arrival_deadline": deadline},
        "decision_scenarios": [
            {"label": "确认开放", "observation_outcome": "verified_open",
             "overrides": {"constraints": {"excluded_edge_ids": []}}},
            {"label": "确认封闭", "observation_outcome": "verified_closed",
             "overrides": {"constraints": {"excluded_edge_ids": [[2, 3, 0]]}}},
            {"label": "未知或超时", "observation_outcome": "unknown",
             "overrides": {"constraints": {"excluded_edge_ids": [[2, 3, 0]]}}},
        ],
    }

    result, artifact = tools._tool_plan_route_scenarios(
        args, {"query": "走到B", "_route_plan_now_epoch": now},
    )

    assert result.get("decision_status") == "conditional_policy_ready", result
    policy = result["conditional_execution_policy"]
    assert policy["status"] == "ready"
    assert policy["shared_prefix_edge_ids"] == [[1, 2, 0]]
    assert policy["shared_prefix_distance_m"] == 80
    assert policy["observation_cutoff_after_start_s"] == 120
    assert policy["fallback_label"] == "未知或超时"
    assert policy["route_options"]["确认开放"]["recommended"]
    assert policy["route_options"]["确认开放"]["route_state"]["travel_mode"] == "walk"
    assert policy["verification_schedule"]["reason"] == "session_bound_route_token_unavailable"
    assert "branch_tokens" not in policy
    assert artifact["route"]["recommended_edge_ids"] == [(1, 2, 0), (2, 5, 0), (5, 4, 0)]


def test_conditional_route_rejects_fallback_that_cannot_meet_deadline(monkeypatch):
    now = datetime.now(timezone.utc).timestamp()
    deadline = datetime.fromtimestamp(now + 4 * 60, timezone.utc).isoformat()
    monkeypatch.setattr(tools, "_query_scene_evidence", lambda *_args, **_kwargs: (None, None))
    monkeypatch.setattr(tools, "_prepare_route_context", lambda *_args, **_kwargs: ({
        "_route_graph_snapshot": object(), "_route_conditions_snapshot": [],
        "_route_event_history_snapshot": [], "_route_weather_snapshot": {"live": None},
        "_route_condition_version_snapshot": [],
    }, None))
    monkeypatch.setattr(tools, "_conditional_prefix_durations", lambda *_args: {
        "确认开放": 60, "确认封闭": 60, "未知或超时": 60,
    })
    monkeypatch.setattr(tools, "_conditional_prefix_distance_m", lambda *_args: 60)

    def plan(args, _context):
        closed = bool((args.get("constraints") or {}).get("excluded_edge_ids"))
        route = _route([(1, 2, 0), (2, 5, 0)] if closed else [(1, 2, 0), (2, 3, 0)])
        route["duration_min"] = 6.0 if closed else 2.0
        route["route_state"].update({"hard_constraints": args.get("constraints") or {}})
        route["route_verification"] = {"status": "pass"}
        return route, {"route": route}

    monkeypatch.setattr(tools, "_tool_plan_route", plan)
    args = {
        "start": {"name": "A"}, "end": {"name": "B"},
        "decision_question": "道路是否开放？",
        "execution_policy": {"fallback_label": "未知或超时", "arrival_deadline": deadline},
        "decision_scenarios": [
            {"label": "确认开放", "observation_outcome": "verified_open",
             "overrides": {"constraints": {"excluded_edge_ids": []}}},
            {"label": "确认封闭", "observation_outcome": "verified_closed",
             "overrides": {"constraints": {"excluded_edge_ids": [[2, 3, 0]]}}},
            {"label": "未知或超时", "observation_outcome": "unknown",
             "overrides": {"constraints": {"excluded_edge_ids": [[2, 3, 0]]}}},
        ],
    }

    result, artifact = tools._tool_plan_route_scenarios(
        args, {"query": "走到B", "_route_plan_now_epoch": now},
    )

    assert result.get("decision_status") == "conditional_policy_not_certified", result
    assert result["conditional_execution_policy"]["reason"] == "fallback_misses_deadline"
    assert artifact is None
