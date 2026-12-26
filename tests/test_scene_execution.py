import networkx as nx
import pytest

from agents import tools
from agents.scene_execution import (
    assess_pending_clue_route_window,
    build_pending_clue_scenarios,
)
from spatial import temporal_routing


def _graph():
    graph = nx.MultiDiGraph()
    graph.add_edge(0, 1, key=0, length=10)
    graph.add_edge(1, 2, key=0, length=10)
    graph.add_edge(2, 1, key=0, length=10)
    graph.add_edge(1, 3, key=0, length=20)
    graph.add_edge(3, 2, key=0, length=20)
    return graph


def _clue(clue_id, *, kind="official_notice", action="closure",
          affected_modes=None, edges=None, candidate_edges=None, direction="both",
          source_lineage_id=None, valid_from=None, valid_to=None):
    edge = {
        "u": 1, "v": 2, "key": 0, "road_name": "East Road",
        "distance_m": 0.0, "edges": edges or [[1, 2, 0]],
    }
    return {
        "clue_id": clue_id,
        "kind": kind,
        "source_label": kind,
        "source_lineage_id": source_lineage_id or f"lineage:{clue_id}",
        "status": "reviewing",
        "summary": "East Road may be blocked",
        "draft": {
            "event_type": "construction",
            "action": action,
            "affected_modes": affected_modes or ["walk"],
            "direction": direction,
        },
        "edge_candidates": candidate_edges if candidate_edges is not None else [edge],
        "valid_from": valid_from,
        "valid_to": valid_to,
    }


def test_pending_clue_compiles_open_closed_and_unknown_route_branches():
    compiled = build_pending_clue_scenarios(
        {"start": {"name": "A"}, "end": {"name": "B"}, "mode": "walk",
         "constraints": {"avoid_steps": True}},
        [_clue("clue-a")],
        route_graph=_graph(),
        mode="walk",
    )

    branches = {item["observation_outcome"]: item for item in compiled["decision_scenarios"]}
    assert set(branches) == {"verified_open", "verified_closed", "unknown"}
    assert branches["verified_open"]["overrides"]["constraints"] == {
        "excluded_edge_ids": [],
    }
    expected = [[1, 2, 0], [2, 1, 0]]
    assert branches["verified_closed"]["overrides"]["constraints"]["excluded_edge_ids"] == expected
    assert branches["unknown"]["overrides"]["constraints"]["excluded_edge_ids"] == expected
    assert compiled["source_clue_ids"] == ["clue-a"]
    assert compiled["source_clue_bindings"][0]["clue_id"] == "clue-a"
    assert len(compiled["source_clue_bindings"][0]["fingerprint"]) == 64
    assert "summary" not in compiled["source_clue_bindings"][0]
    assert compiled["source_lineage_ids"] == ["lineage:clue-a"]
    assert compiled["independence_verified_count"] == 0
    assert compiled["evidence_status"] == "unverified_hypothesis"
    assert compiled["evidence_scope"] == {
        "directed_edge_ids": [[1, 2, 0], [2, 1, 0]],
        "travel_mode": "walk",
        "direction": "both",
        "valid_from": None,
        "valid_to": None,
    }


def test_same_road_cross_source_clues_compile_as_one_evidence_bundle():
    first = _clue("notice-1", kind="official_notice")
    second = _clue("image-1", kind="vision")

    compiled = build_pending_clue_scenarios(
        {"start": {"name": "A"}, "end": {"name": "B"}, "mode": "walk"},
        [first, second], route_graph=_graph(), mode="walk",
    )

    assert compiled["source_clue_ids"] == ["notice-1", "image-1"]
    assert compiled["source_labels"] == ["official_notice", "vision"]
    assert compiled["source_lineage_ids"] == ["lineage:image-1", "lineage:notice-1"]


def test_same_lineage_reposts_do_not_count_as_independent_sources():
    first = _clue("notice-copy-1", kind="official_notice", source_lineage_id="same-page")
    second = _clue("notice-copy-2", kind="web", source_lineage_id="same-page")

    compiled = build_pending_clue_scenarios(
        {"start": {"name": "A"}, "end": {"name": "B"}, "mode": "walk"},
        [first, second], route_graph=_graph(), mode="walk",
    )

    assert compiled["source_clue_ids"] == ["notice-copy-1", "notice-copy-2"]
    assert compiled["source_lineage_ids"] == ["same-page"]
    assert compiled["source_relationships"] == [{
        "clue_ids": ["notice-copy-1", "notice-copy-2"],
        "status": "known_same_source", "basis": None,
    }]
    assert compiled["independence_verified_count"] == 0


def test_distinct_source_ids_are_unknown_not_proven_independent():
    first = _clue("notice-1", kind="official_notice", source_lineage_id="page-1")
    second = _clue("notice-2", kind="web", source_lineage_id="page-2")

    compiled = build_pending_clue_scenarios(
        {"start": {"name": "A"}, "end": {"name": "B"}, "mode": "walk"},
        [first, second], route_graph=_graph(), mode="walk",
    )

    assert compiled["source_relationships"][0]["status"] == "unknown"
    assert compiled["independence_verified_count"] == 0


def test_independent_source_count_comes_from_audited_pair_relationship(monkeypatch):
    from spatial import road_clues

    monkeypatch.setattr(road_clues, "source_relationships", lambda clues: [{
        "clue_ids": [clues[0]["clue_id"], clues[1]["clue_id"]],
        "status": "independent_verified", "basis": "human_review",
        "review": {"note": "两条来源的原始发布单位经人工核对后确认独立。"},
    }])
    compiled = build_pending_clue_scenarios(
        {"start": {"name": "A"}, "end": {"name": "B"}, "mode": "walk"},
        [_clue("notice-1"), _clue("notice-2", kind="web")],
        route_graph=_graph(), mode="walk",
    )

    assert compiled["independence_verified_count"] == 2
    assert compiled["source_relationships"][0]["basis"] == "human_review"


def test_audited_independent_sources_with_matching_space_and_time_reach_scene_branches(
        tmp_path, monkeypatch):
    from spatial import road_clues

    monkeypatch.setattr(road_clues, "_CLUES_FILE", str(tmp_path / "clues.json"))
    candidate_edge = {
        "u": 1, "v": 2, "key": 0, "road_name": "East Road",
        "distance_m": 0.0, "edges": [[1, 2, 0]],
    }

    def create_source(kind, source_url, valid_from, valid_to):
        return road_clues.create_clue({
            "kind": kind,
            "summary": "East Road closure report",
            "raw_text": "Test fixture only: pending road closure clue.",
            "source_url": source_url,
            "source_label": kind,
            "draft": {
                "event_type": "construction", "action": "closure",
                "affected_modes": ["walk"], "blocked_modes": ["walk"],
                "direction": "both",
            },
            "valid_from": valid_from,
            "valid_to": valid_to,
            "edge_candidates": [candidate_edge],
            "confidence": 0.0,
            "need_human": True,
            "status": "reviewing",
        })

    first = create_source(
        "official_notice", "https://www.whu.edu.cn/info/fixture/notice-a.htm",
        4102444800, 4102448400,
    )
    second = create_source(
        "web", "https://example.org/fixture/road-a",
        4102446600, 4102450200,
    )
    road_clues.review_source_relationship(
        first["clue_id"], second["clue_id"], status="independent_verified",
        note="测试夹具：假定两条记录来自独立发布链路。", actor="fixture-admin",
    )

    compiled = build_pending_clue_scenarios(
        {"start": {"name": "A"}, "end": {"name": "B"}, "mode": "walk"},
        [first, second], route_graph=_graph(), mode="walk", now_epoch=4102447000,
    )

    assert compiled["independence_verified_count"] == 2
    assert compiled["source_relationships"][0]["status"] == "independent_verified"
    assert compiled["evidence_scope"]["valid_from"] == "2100-01-01T00:30:00Z"
    assert compiled["evidence_scope"]["valid_to"] == "2100-01-01T01:00:00Z"
    assert compiled["evidence_status"] == "unverified_hypothesis"
    assert len(compiled["decision_scenarios"]) == 3


@pytest.mark.parametrize("status", ["expired", "rejected", "adopted"])
def test_closed_or_adopted_clues_cannot_be_used_as_pending_hypotheses(status):
    clue = _clue("closed-clue")
    clue["status"] = status
    with pytest.raises(ValueError, match="仍待核实"):
        build_pending_clue_scenarios(
            {"start": {"name": "A"}, "end": {"name": "B"}, "mode": "walk"},
            [clue], route_graph=_graph(), mode="walk",
        )


@pytest.mark.parametrize("second_changes", [
    {"action": "slowdown"},
    {"direction": "forward"},
    {"affected_modes": ["drive"]},
])
def test_conflicting_cross_source_clues_refuse_conditional_fusion(second_changes):
    first = _clue("notice-1")
    draft = dict(first["draft"])
    draft.update(second_changes)
    second = {**_clue("image-1", kind="vision"), "draft": draft}

    with pytest.raises(ValueError, match="冲突"):
        build_pending_clue_scenarios(
            {"start": {"name": "A"}, "end": {"name": "B"}, "mode": "walk"},
            [first, second], route_graph=_graph(), mode="walk",
        )


def test_cross_source_clues_without_overlapping_validity_windows_are_rejected():
    first = _clue(
        "notice-1", valid_from="2026-12-20T08:00:00Z",
        valid_to="2026-12-20T10:00:00Z",
    )
    second = _clue(
        "image-1", kind="vision", valid_from="2026-12-20T10:00:00Z",
        valid_to="2026-12-20T12:00:00Z",
    )

    with pytest.raises(ValueError, match="时间窗没有重叠"):
        build_pending_clue_scenarios(
            {"start": {"name": "A"}, "end": {"name": "B"}, "mode": "walk"},
            [first, second], route_graph=_graph(), mode="walk",
        )


def test_multiple_candidate_roads_do_not_get_guessed_for_route_execution():
    clue = _clue("ambiguous")
    clue["edge_candidates"].append({
        "u": 1, "v": 3, "key": 0, "road_name": "East Road",
        "distance_m": 2.0, "edges": [[1, 3, 0]],
    })

    with pytest.raises(ValueError, match="唯一候选道路"):
        build_pending_clue_scenarios(
            {"start": {"name": "A"}, "end": {"name": "B"}, "mode": "walk"},
            [clue], route_graph=_graph(), mode="walk",
        )


def test_pending_clue_that_does_not_affect_route_mode_is_rejected():
    with pytest.raises(ValueError, match="不包含当前出行方式"):
        build_pending_clue_scenarios(
            {"start": {"name": "A"}, "end": {"name": "B"}, "mode": "walk"},
            [_clue("drive-only", affected_modes=["drive"])],
            route_graph=_graph(), mode="walk",
        )


def test_pending_clue_without_explicit_direction_is_not_assumed_bidirectional():
    clue = _clue("direction-unknown")
    clue["draft"]["direction"] = ""

    with pytest.raises(ValueError, match="未明确道路方向"):
        build_pending_clue_scenarios(
            {"start": {"name": "A"}, "end": {"name": "B"}, "mode": "walk"},
            [clue], route_graph=_graph(), mode="walk",
        )


@pytest.mark.parametrize("valid_from, valid_to, now, expired", [
    (None, 999, 1000, True),
    (1001, None, 1000, False),
    (None, 1060, 1000, False),
    (None, 1100, 1000, False),
])
def test_pending_clue_time_window_is_checked_against_current_time_not_trip_deadline(
        valid_from, valid_to, now, expired):
    clue = _clue("time-bound")
    clue["valid_from"] = valid_from
    clue["valid_to"] = valid_to

    if expired:
        with pytest.raises(ValueError, match="已结束"):
            build_pending_clue_scenarios(
                {"start": {"name": "A"}, "end": {"name": "B"}, "mode": "walk"},
                [clue], route_graph=_graph(), mode="walk", now_epoch=now,
            )
    else:
        build_pending_clue_scenarios(
            {"start": {"name": "A"}, "end": {"name": "B"}, "mode": "walk"},
            [clue], route_graph=_graph(), mode="walk", now_epoch=now,
        )


@pytest.mark.parametrize("relation, expected_overlap", [
    ("ends_at_entry", False),
    ("starts_at_exit", False),
    ("inside_traversal", True),
    ("straddles_traversal", True),
])
def test_pending_clue_window_assessment_uses_production_edge_eta(
        relation, expected_overlap):
    graph = _graph()
    departure = 1000.0
    route = {"recommended_edge_ids": [[1, 2, 0]]}
    edge_windows = temporal_routing.route_edge_traversal_windows(
        graph, route["recommended_edge_ids"], mode="walk", departure_epoch=departure,
    )
    crossing = edge_windows[0]
    entry = crossing["entry_epoch"]
    exit_ = crossing["exit_epoch"]
    if relation == "ends_at_entry":
        valid_from, valid_to = entry - 10, entry
    elif relation == "starts_at_exit":
        valid_from, valid_to = exit_, exit_ + 10
    elif relation == "inside_traversal":
        valid_from, valid_to = entry + 0.5, exit_ - 0.5
    else:
        valid_from, valid_to = entry - 10, exit_ + 10

    compiled = build_pending_clue_scenarios(
        {"start": {"name": "A"}, "end": {"name": "B"}, "mode": "walk"},
        [_clue("time-bound", valid_from=valid_from, valid_to=valid_to)],
        route_graph=graph,
        mode="walk",
        now_epoch=departure - 100,
    )
    assessment = assess_pending_clue_route_window(
        compiled,
        route,
        route_graph=graph,
        mode="walk",
        departure_epoch=departure,
    )

    assert assessment["status"] == (
        "estimated_overlap" if expected_overlap else "estimated_no_overlap"
    )
    assert assessment["candidate_edge_windows"][0]["edge"] == [1, 2, 0]
    assert assessment["eta_is_estimate"] is True
    assert assessment["field_truth_verified"] is False


@pytest.mark.parametrize(
    "window_offset, expected_assessment",
    [(1, "estimated_overlap"), (120, "estimated_no_overlap")],
)
def test_plan_route_uses_pending_clue_only_for_conditional_route_branches(
        monkeypatch, window_offset, expected_assessment):
    from datetime import datetime, timezone
    from types import SimpleNamespace
    from agents import conditional_tokens

    now = datetime.now(timezone.utc).timestamp()
    deadline = datetime.fromtimestamp(now + 30 * 60, timezone.utc).isoformat()
    graph = _graph()
    evidence = {
        "keyword": "East Road",
        "status": "unverified_clues_found",
        "clues": [{"clue_id": "clue-a", "status": "reviewing"}],
        "adopted_clue_count": 0,
        "unverified_clue_count": 1,
        "route_effect": "待核实线索不直接改路",
    }
    monkeypatch.setattr(tools, "_query_scene_evidence", lambda *_args, **_kwargs: (None, evidence))
    monkeypatch.setattr(tools, "_ensure_graph", lambda: graph)
    monkeypatch.setattr(
        tools, "get_routing_index",
        lambda _graph: SimpleNamespace(for_mode=lambda _mode: SimpleNamespace(graph=graph)),
    )
    from spatial import road_clues
    issued_bindings = {}
    def fake_issue(_route_state, outcome, _base_route_id, **kwargs):
        issued_bindings[outcome] = kwargs.get("evidence_bindings")
        return f"signed-{outcome}"
    monkeypatch.setattr(conditional_tokens, "issue_branch_token", fake_issue)
    monkeypatch.setattr(
        road_clues, "get_clue",
        lambda clue_id: _clue(
            clue_id, valid_from=now + window_offset,
            valid_to=now + window_offset + 60,
        ),
    )
    monkeypatch.setattr(tools, "_prepare_route_context", lambda _ctx, **_kwargs: ({
        "_route_graph_snapshot": graph,
        "_route_conditions_snapshot": [],
        "_route_event_history_snapshot": [],
        "_route_weather_snapshot": {"live": None},
        "_route_condition_version_snapshot": [],
    }, None))
    monkeypatch.setattr(
        tools, "_conditional_prefix_durations",
        lambda routes, _contexts: {item["label"]: 10 for item in routes},
    )
    monkeypatch.setattr(tools, "_conditional_prefix_distance_m", lambda *_args: 10)

    def plan(args, _context):
        excluded = (args.get("constraints") or {}).get("excluded_edge_ids") or []
        edges = ([(0, 1, 0), (1, 3, 0), (3, 2, 0)] if excluded
                 else [(0, 1, 0), (1, 2, 0)])
        route = {
            "mode": "walk",
            "recommended_edge_ids": edges,
            "recommended": [[114.0, 30.0], [114.001, 30.0]],
            "steps": [],
            "duration_min": 5.0 if excluded else 2.0,
            "distance_m": 40.0,
            "recommended_length_m": 40.0,
            "route_state": {
                "route_id": "test-route",
                "start": {"name": "A", "type": "poi"},
                "end": {"name": "B", "type": "poi"},
                "travel_mode": "walk",
                "hard_constraints": args.get("constraints") or {},
            },
            "route_verification": {"status": "pass", "field_truth_verified": False},
        }
        return route, {"route": route}

    monkeypatch.setattr(tools, "_tool_plan_route", plan)
    result, artifact = tools.execute_tool("plan_route", {
        "start": {"name": "A"},
        "end": {"name": "B"},
        "mode": "walk",
        "scene_query_keyword": "East Road",
        "execution_policy": {
            "arrival_deadline": deadline,
        },
    }, {"query": "去B", "_route_plan_now_epoch": now,
        "_route_proof_identity": {
            "database_url": "postgresql://isolated-test", "owner_id": "scene-owner",
        }})

    assert result.get("decision_status") == "conditional_policy_ready", result
    policy = result["conditional_execution_policy"]
    assert policy["fallback_label"] == "仍未确认（保底路线）"
    assert policy["evidence_basis"]["status"] == "unverified_hypothesis"
    assert policy["evidence_basis"]["clue_ids"] == ["clue-a"]
    assert policy["evidence_basis"]["time_window_assessment"]["status"] == expected_assessment
    assert policy["evidence_basis"]["time_window_assessment"]["field_truth_verified"] is False
    assert policy["evidence_basis"]["time_window_assessment"][
        "decision_effect"
    ] == "assessment_only_preserve_all_branches_and_fallback"
    assert policy["verification_schedule"]["query_kind"] == "manual_user_observation"
    assert issued_bindings, policy["verification_schedule"]
    assert set(policy["branch_tokens"]) == {"verified_open", "verified_closed"}
    assert issued_bindings["verified_open"] == issued_bindings["verified_closed"]
    assert issued_bindings["verified_open"][0]["clue_id"] == "clue-a"
    assert policy["evidence_basis"]["automatic_route_effect"] is False
    route_options = policy["route_options"]
    assert route_options["现场确认可以通行"]["route_state"]["hard_constraints"][
        "excluded_edge_ids"
    ] == []
    excluded = [[1, 2, 0], [2, 1, 0]]
    assert route_options["现场确认需要绕行"]["route_state"]["hard_constraints"][
        "excluded_edge_ids"
    ] == excluded
    assert route_options["仍未确认（保底路线）"]["route_state"]["hard_constraints"][
        "excluded_edge_ids"
    ] == excluded
    assert artifact["route"]["route_state"]["hard_constraints"]["excluded_edge_ids"] == [
        [1, 2, 0], [2, 1, 0],
    ]


def test_plan_route_dispatches_selected_scene_clues_to_conditional_planner(monkeypatch):
    observed = {}

    def handle(args, ctx):
        observed.update(args)
        return {"decision_status": "conditional_policy_ready"}, {"route": {}}

    monkeypatch.setattr(tools, "_tool_plan_route_scenarios", handle)
    args = {"execution_policy": {"scene_clue_ids": ["clue-a"]}}

    result, artifact = tools._tool_plan_route(args, {"request_id": "r1"})

    assert result["decision_status"] == "conditional_policy_ready"
    assert artifact == {"route": {}}
    assert observed["execution_policy"]["scene_clue_ids"] == ["clue-a"]


def test_incomplete_execution_policy_cannot_fall_through_to_ordinary_route(monkeypatch):
    monkeypatch.setattr(tools, "_query_scene_evidence", lambda *_args, **_kwargs: (None, None))

    result, artifact = tools._tool_plan_route({
        "execution_policy": {"scene_clue_ids": []},
    }, {})

    assert result["error"] == "invalid_execution_policy"
    assert artifact is None


def test_pending_scene_clue_schedules_public_source_before_user_question(monkeypatch):
    evidence = {
        "keyword": "East Road",
        "status": "unverified_clues_found",
        "clues": [{"clue_id": "clue-a", "status": "reviewing"}],
        "adopted_clue_count": 0,
        "unverified_clue_count": 1,
        "route_effect": "待核实线索不直接改路",
    }
    monkeypatch.setattr(tools, "_query_scene_evidence", lambda *_args, **_kwargs: (None, evidence))

    result, artifact = tools._tool_plan_route({
        "start": {"name": "A"}, "end": {"name": "B"}, "mode": "walk",
        "scene_query_keyword": "East Road",
    }, {})

    assert result["decision_status"] == "evidence_query_needed"
    assert result["next_action"]["tool"] == "collect_road_clues"
    assert result["next_action"]["arguments"]["query"] == "East Road"
    assert result["next_action"]["schedule"]["status"] == "scheduled"
    assert result["decision_policy"]["decision_basis"] == "route_scene_evidence_gap"
    assert artifact is None
