import networkx as nx
import pytest

from agents import tools
from agents.scene_execution import build_pending_clue_scenarios


def _graph():
    graph = nx.MultiDiGraph()
    graph.add_edge(1, 2, key=0, length=10)
    graph.add_edge(2, 1, key=0, length=10)
    graph.add_edge(1, 3, key=0, length=20)
    graph.add_edge(3, 2, key=0, length=20)
    return graph


def _clue(clue_id, *, kind="official_notice", action="closure",
          affected_modes=None, edges=None, candidate_edges=None, direction="both"):
    edge = {
        "u": 1, "v": 2, "key": 0, "road_name": "East Road",
        "distance_m": 0.0, "edges": edges or [[1, 2, 0]],
    }
    return {
        "clue_id": clue_id,
        "kind": kind,
        "source_label": kind,
        "status": "reviewing",
        "summary": "East Road may be blocked",
        "draft": {
            "event_type": "construction",
            "action": action,
            "affected_modes": affected_modes or ["walk"],
            "direction": direction,
        },
        "edge_candidates": candidate_edges if candidate_edges is not None else [edge],
        "valid_from": None,
        "valid_to": None,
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
    assert compiled["evidence_status"] == "unverified_hypothesis"


def test_same_road_cross_source_clues_compile_as_one_evidence_bundle():
    first = _clue("notice-1", kind="official_notice")
    second = _clue("image-1", kind="vision")

    compiled = build_pending_clue_scenarios(
        {"start": {"name": "A"}, "end": {"name": "B"}, "mode": "walk"},
        [first, second], route_graph=_graph(), mode="walk",
    )

    assert compiled["source_clue_ids"] == ["notice-1", "image-1"]
    assert compiled["source_labels"] == ["official_notice", "vision"]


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


@pytest.mark.parametrize("valid_from, valid_to, deadline, message", [
    (None, 999, None, "已结束"),
    (1001, None, None, "尚未开始"),
    (None, 1060, 1100, "有效期未覆盖到达截止时间"),
    (None, 1100, 1100, "有效期未覆盖到达截止时间"),
])
def test_pending_clue_with_incompatible_time_window_is_rejected(
        valid_from, valid_to, deadline, message):
    clue = _clue("time-bound")
    clue["valid_from"] = valid_from
    clue["valid_to"] = valid_to

    with pytest.raises(ValueError, match=message):
        build_pending_clue_scenarios(
            {"start": {"name": "A"}, "end": {"name": "B"}, "mode": "walk"},
            [clue], route_graph=_graph(), mode="walk", now_epoch=1000,
            deadline_epoch=deadline,
        )


def test_plan_route_uses_pending_clue_only_for_conditional_route_branches(monkeypatch):
    from datetime import datetime, timezone
    from types import SimpleNamespace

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
    monkeypatch.setattr(road_clues, "get_clue", lambda clue_id: _clue(clue_id))
    monkeypatch.setattr(tools, "_prepare_route_context", lambda _ctx, **_kwargs: ({
        "_route_graph_snapshot": graph,
        "_route_conditions_snapshot": [],
        "_route_event_history_snapshot": [],
        "_route_weather_snapshot": {"live": None},
        "_route_condition_version_snapshot": [],
    }, None))
    monkeypatch.setattr(
        tools, "_conditional_prefix_durations",
        lambda routes, _contexts: {item["label"]: 0 for item in routes},
    )
    monkeypatch.setattr(tools, "_conditional_prefix_distance_m", lambda *_args: 0)

    def plan(args, _context):
        excluded = (args.get("constraints") or {}).get("excluded_edge_ids") or []
        edges = [(1, 3, 0), (3, 2, 0)] if excluded else [(1, 2, 0)]
        route = {
            "mode": "walk",
            "recommended_edge_ids": edges,
            "recommended": [[114.0, 30.0], [114.001, 30.0]],
            "steps": [],
            "duration_min": 5.0 if excluded else 2.0,
            "distance_m": 40.0,
            "recommended_length_m": 40.0,
            "route_state": {
                "start": {"name": "A", "type": "poi"},
                "end": {"name": "B", "type": "poi"},
                "travel_mode": "walk",
                "hard_constraints": args.get("constraints") or {},
            },
            "route_verification": {"status": "pass", "field_truth_verified": False},
        }
        return route, {"route": route}

    monkeypatch.setattr(tools, "_tool_plan_route", plan)
    result, artifact = tools._tool_plan_route_scenarios({
        "start": {"name": "A"},
        "end": {"name": "B"},
        "mode": "walk",
        "scene_query_keyword": "East Road",
        "execution_policy": {
            "fallback_label": "仍未确认（保底路线）",
            "arrival_deadline": deadline,
            "scene_clue_ids": ["clue-a"],
        },
    }, {"query": "去B", "_route_plan_now_epoch": now})

    assert result.get("decision_status") == "conditional_policy_ready", result
    policy = result["conditional_execution_policy"]
    assert policy["fallback_label"] == "仍未确认（保底路线）"
    assert policy["evidence_basis"]["status"] == "unverified_hypothesis"
    assert policy["evidence_basis"]["clue_ids"] == ["clue-a"]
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


def test_pending_scene_clue_still_requires_explicit_conditional_route_policy(monkeypatch):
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

    assert result["decision_status"] == "clarification_needed"
    assert artifact["clarify"]["decision_basis"] == "unverified_scene_evidence"
    assert result["decision_policy"]["decision_basis"] == "unverified_scene_evidence"
