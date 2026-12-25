from copy import deepcopy
from contextlib import contextmanager
from tests.test_route_reuse import mock_proof_identity  # noqa: F401 - register shared pytest fixture
import threading
from unittest.mock import patch
import time

import pytest
import networkx as nx
import psycopg

import api.routes as routes
import agents.tools as tools
from agents import conditional_tokens
from agents.route_state import apply_change, current_data_version, current_road_condition_version
from agents.routing_policy import select_route_strategy
from spatial import road_clues, road_conditions


def _state_for(route_kind):
    state = {
        "schema_version": 1,
        "route_id": "route-test",
        "route_kind": route_kind,
        "original_query": "测试路线",
        "start": {"name": "珞珈门", "type": "poi"},
        "end": {"name": "樱顶", "type": "poi"},
        "via": None,
        "tour": None,
        "legs": [],
        "travel_mode": "walk",
        "hard_constraints": {"slope": "normal"},
        "strategy": {
            "name": "shortest",
            "source": "commute_default",
            "task_class": "commute",
            "weights": {"distance": 1.0, "slope": 0.0, "scenery": 0.0},
            "detour_cap": 1.0,
        },
        "data_version": routes._current_data_version(),
        "road_condition_version": "old-road-version",
    }
    if route_kind == "via":
        state["via"] = {"name": "老图书馆", "type": "poi"}
    elif route_kind == "tour":
        state["tour"] = {
            "theme": "scenery",
            "pois": [{"name": "老图书馆", "type": "poi"}],
            "loop": False,
        }
    elif route_kind == "itinerary":
        state["via"] = {"type": "multi", "points": [
            {"name": "星湖园食堂", "type": "poi"},
            {"name": "图书馆", "type": "poi"},
        ]}
        state["itinerary"] = {
            "time_budget_min": 45,
            "stop_duration_min": 8,
            "deadline_epoch": time.time() + 45 * 60,
        }
    elif route_kind == "multimodal":
        state["legs"] = [
            {"end": state["end"], "travel_mode": "walk"},
            {"end": {"name": "教五", "type": "poi"}, "travel_mode": "bike"},
        ]
        state["end"] = state["legs"][-1]["end"]
    return state


def _verified_replan_state(state, change, conditions=None):
    updated = apply_change(state, change)
    current = updated["strategy"]
    updated["strategy"] = select_route_strategy(
        query=updated["original_query"], explicit_strategy=current["name"],
        strategy_source=current.get("source", "button"),
        custom_weights=current.get("weights"),
    ).as_dict()
    updated["road_condition_version"] = current_road_condition_version(conditions or [])
    return updated


@pytest.fixture
def client():
    import app as app_module

    app_module.app.config["TESTING"] = True
    app_module.app.config["SECRET_KEY"] = "replan-api-test-secret-with-enough-entropy"
    return app_module.app.test_client()


@pytest.mark.parametrize(
    "route_kind,tool_name",
    [
        ("direct", "plan_route"),
        ("via", "plan_via_route"),
        ("itinerary", "plan_itinerary"),
        ("tour", "plan_tour"),
        ("multimodal", "plan_multimodal_route"),
    ],
)
def test_replan_preserves_route_kind_and_skips_llm(client, route_kind, tool_name):
    state = _state_for(route_kind)
    change = {"travel_mode": "bike"}
    route_payload = {
        "recommended": [], "distance_m": 0, "mode": "bike",
        "route_state": _verified_replan_state(state, change),
        "route_verification": {"status": "pass"},
        "timings_ms": {
            "agent": 91.0,
            "poi_resolution": 1.0,
            "graph_prepare": 2.0,
            "path_search": 3.0,
            "response_build": 4.0,
        },
    }
    if route_kind == "itinerary":
        route_payload["status"] = "feasible"
        route_payload["itinerary"] = {"status": "feasible", "stop_count": 2}
        route_payload["route_verification"]["itinerary_budget"] = {"status": "pass"}
    if route_kind == "tour":
        route_payload["tour"] = {"mode": "bike"}

    tool_result = ({"status": "feasible"} if route_kind == "itinerary" else route_payload)

    with patch("agents.planner.run_agent", side_effect=AssertionError("LLM called")), \
         patch("api.routes.list_conditions", return_value=[]), \
         patch("agents.tools.execute_tool", return_value=(tool_result, {"route": route_payload})) as execute:
        response = client.post(
            "/api/route/replan",
            json={"route_state": state, "change": change},
        )

    assert response.status_code == 200
    data = response.get_json()["data"]
    assert data["route_state"]["route_kind"] == route_kind
    assert data["route_state"]["travel_mode"] == "bike"
    assert data["route_state"]["start"] == state["start"]
    assert data["route_state"]["end"] == state["end"]
    assert data["route_state"]["hard_constraints"] == state["hard_constraints"]
    assert data["route_state"]["road_condition_version"] == routes._current_road_condition_version()
    assert set(data["timings_ms"]) == {
        "agent", "poi_resolution", "graph_prepare", "path_search", "response_build"
    }
    assert data["timings_ms"]["agent"] == 0.0
    assert execute.call_args.args[0] == tool_name
    if route_kind == "itinerary":
        assert execute.call_args.args[1]["time_budget_min"] == 45
        assert execute.call_args.args[1]["stop_duration_min"] == 8
        assert execute.call_args.args[1]["stops"] == state["via"]["points"]
        assert execute.call_args.args[1]["_execution_deadline_epoch"] == state["itinerary"]["deadline_epoch"]
        assert execute.call_args.args[2]["_route_plan_now_epoch"] <= state["itinerary"]["deadline_epoch"]


def test_replan_after_road_condition_update_preserves_route_and_uses_latest_snapshot(client):
    state = _state_for("via")
    state["road_condition_version"] = "old-road-version"
    road_conditions = [{"condition_id": "event-new", "action": "slowdown"}]
    produced_state = _verified_replan_state(
        state, {"refresh_road_conditions": True}, road_conditions,
    )
    payload = {"recommended": [], "distance_m": 600, "mode": "walk",
               "route_state": produced_state,
               "route_verification": {"status": "pass"}}

    with patch("api.routes.list_conditions", return_value=road_conditions), \
         patch("agents.tools.execute_tool", return_value=(payload, {"route": payload})) as execute:
        response = client.post(
            "/api/route/replan",
            json={"route_state": state, "change": {"refresh_road_conditions": True}},
        )

    assert response.status_code == 200
    updated = response.get_json()["data"]["route_state"]
    assert updated["road_condition_version"] == current_road_condition_version(road_conditions)
    assert updated["start"] == state["start"]
    assert updated["end"] == state["end"]
    assert updated["via"] == state["via"]
    assert updated["hard_constraints"] == state["hard_constraints"]
    assert execute.call_args.args[2]["_route_conditions_snapshot"] == road_conditions


def test_replan_forwards_prior_state_only_for_road_refresh_reuse_check(client, monkeypatch, mock_proof_identity):  # noqa: F811
    monkeypatch.setattr(routes.route_reuse_module, "authenticated_proof_identity", lambda: mock_proof_identity)
    state = _state_for("direct")
    certificate = {"proof_id": "fd099645-66eb-4e3a-bb6f-d8504da4b1fb"}
    state["reuse_certificate"] = certificate
    produced = _verified_replan_state(state, {"refresh_road_conditions": True}, [])
    payload = {
        "recommended": [], "distance_m": 10, "mode": "walk",
        "route_state": produced,
        "route_verification": {"status": "pass"},
    }

    with patch("api.routes.has_valid_reuse_certificate", return_value=True), \
         patch("api.routes.list_conditions", return_value=[]), \
         patch("agents.tools.execute_tool", return_value=(payload, {"route": payload})) as execute:
        response = client.post(
            "/api/route/replan",
            json={"route_state": state, "change": {"refresh_road_conditions": True}},
        )

    assert response.status_code == 200
    context = execute.call_args.args[2]
    assert context["_reuse_route_state"] == state


def test_replan_does_not_forward_invalid_reuse_certificate(client):
    state = _state_for("direct")
    state["reuse_certificate"] = {"signature": "invalid"}
    produced = _verified_replan_state(state, {"refresh_road_conditions": True}, [])
    payload = {
        "recommended": [], "distance_m": 10, "mode": "walk",
        "route_state": produced,
        "route_verification": {"status": "pass"},
    }

    with patch("api.routes.has_valid_reuse_certificate", return_value=False), \
         patch("api.routes.list_conditions", return_value=[]), \
         patch("agents.tools.execute_tool", return_value=(payload, {"route": payload})) as execute:
        response = client.post(
            "/api/route/replan",
            json={"route_state": state, "change": {"refresh_road_conditions": True}},
        )

    assert response.status_code == 200
    assert "_reuse_route_state" not in execute.call_args.args[2]


def test_api_refresh_reuses_persistent_exact_shortest_path_with_mock_repository(client, monkeypatch, mock_proof_identity):  # noqa: F811
    monkeypatch.setattr(routes.route_reuse_module, "authenticated_proof_identity", lambda: mock_proof_identity)
    graph = nx.MultiDiGraph()
    for node, x, y in (
        (1, 114.3600, 30.5350), (2, 114.3605, 30.5350),
        (3, 114.3610, 30.5350), (4, 114.3603, 30.5355),
    ):
        graph.add_node(node, x=x, y=y)
    graph.add_edge(1, 2, key=0, length=60.0, highway="footway", slope_level=2)
    graph.add_edge(2, 3, key=0, length=40.0, highway="footway", slope_level=2)
    graph.add_edge(1, 4, key=0, length=80.0, highway="footway", slope_level=2)
    graph.add_edge(4, 3, key=0, length=80.0, highway="footway", slope_level=2)
    start = {"type": "coord", "coordinates": {"lng": 114.3600, "lat": 30.5350}}
    end = {"type": "coord", "coordinates": {"lng": 114.3610, "lat": 30.5350}}
    request_body = {"start": start, "end": end, "strategy": "shortest", "travel_mode": "walk"}
    condition = {
        "id": "off-shortest-route", "type": "event", "action": "closure",
        "affected_modes": ["walk"], "start_time": 0, "end_time": 0,
        "edge": {"u": 1, "v": 4, "key": 0, "edges": [[1, 4, 0]]},
    }

    monkeypatch.setattr(routes, "_ensure_network", lambda: (graph, None))
    monkeypatch.setattr(routes, "get_nearest_node", lambda _graph, lng, _lat: 1 if lng < 114.3605 else 3)
    monkeypatch.setattr(routes, "_current_data_version", lambda _graph=None: current_data_version(graph))
    monkeypatch.setattr(routes, "_weather_snapshot", lambda: None)
    monkeypatch.setattr(routes, "list_conditions", lambda **_kwargs: [])
    monkeypatch.setattr(tools, "_ensure_graph", lambda: graph)
    monkeypatch.setattr(tools, "_weather_snapshot", lambda: None)
    monkeypatch.setattr(tools, "_resolve_endpoint", lambda ref, _graph: (
        1 if ref["coordinates"]["lng"] < 114.3605 else 3,
        "起点" if ref["coordinates"]["lng"] < 114.3605 else "终点", None,
    ))
    monkeypatch.setattr(tools, "_endpoint_access_evidence", lambda *_args: {
        "status": "unverified_nearby_network_node", "snap_distance_m": 0,
    })
    monkeypatch.setattr(tools, "find_poi_ambiguous", lambda _name: (None, []))
    monkeypatch.setattr("spatial.road_conditions._resolve_edge_keys",
                        lambda _graph, _condition, strict=False: {(1, 4, 0)})
    monkeypatch.setattr("spatial.road_conditions._expand_coincident_corridor_edges",
                        lambda _graph, keys, _edge: keys)

    initial = client.post("/api/route", json=request_body)
    assert initial.status_code == 200, initial.get_json()
    state = initial.get_json()["data"]["route_state"]
    assert set(state["reuse_certificate"]) == {"proof_id"}
    monkeypatch.setattr(routes, "list_conditions", lambda **_kwargs: [condition])

    refreshed = client.post(
        "/api/route/replan",
        json={"route_state": state, "change": {"refresh_road_conditions": True}},
    )

    assert refreshed.status_code == 200, refreshed.get_json()
    payload = refreshed.get_json()["data"]
    assert payload["route_verification"]["status"] == "pass"
    assert payload["execution_optimization"]["path_reused"] is True
    assert payload["execution_optimization"]["dijkstra_runs"] == 0
    assert payload["recommended_edge_ids"] == [[1, 2, 0], [2, 3, 0]]

    dijkstra_calls = []
    import spatial.routing as routing_module

    original_run_path = routing_module._run_path

    def count_full_search(*args, **kwargs):
        dijkstra_calls.append(1)
        return original_run_path(*args, **kwargs)

    monkeypatch.setattr(routing_module, "_run_path", count_full_search)
    tampered = deepcopy(state)
    tampered["reuse_certificate"]["proof_id"] = "tampered"
    fallback = client.post(
        "/api/route/replan",
        json={"route_state": tampered, "change": {"refresh_road_conditions": True}},
    )

    assert fallback.status_code == 200, fallback.get_json()
    assert len(dijkstra_calls) == 1
    assert "execution_optimization" not in fallback.get_json()["data"]


def test_itinerary_replan_refuses_a_route_that_exceeds_budget(client):
    state = _state_for("itinerary")
    with patch("agents.tools.execute_tool", return_value=(
        {"status": "over_budget", "over_by_min": 4}, None
    )):
        response = client.post(
            "/api/route/replan",
            json={"route_state": state, "change": {"travel_mode": "bike"}},
        )

    assert response.status_code == 422
    assert response.get_json()["error"] == "itinerary_over_budget"


def test_replan_rejects_stale_data_version_before_running_tool(client):
    state = _state_for("direct")
    state["data_version"] = "stale"

    with patch("agents.tools.execute_tool") as execute:
        response = client.post(
            "/api/route/replan",
            json={"route_state": state, "change": {"strategy": "flat"}},
        )

    assert response.status_code == 409
    assert response.get_json()["error"] == "route_state_version_conflict"
    execute.assert_not_called()


def test_replan_rejects_client_computed_fields_and_multiple_change(client):
    state = deepcopy(_state_for("direct"))
    state["recommended_edge_ids"] = [[1, 2, 0]]
    state["distance_m"] = 1

    response = client.post(
        "/api/route/replan",
        json={
            "route_state": state,
            "change": {"travel_mode": "bike", "strategy": "flat"},
        },
    )

    assert response.status_code == 400
    assert response.get_json()["error"] == "invalid_route_state"


def test_replan_rejects_tool_route_without_verification(client):
    state = _state_for("direct")
    payload = {"recommended": [], "distance_m": 0, "mode": "walk"}
    with patch("agents.tools.execute_tool", return_value=(payload, {"route": payload})):
        response = client.post(
            "/api/route/replan",
            json={"route_state": state, "change": {"strategy": "flat"}},
        )
    assert response.status_code == 503
    assert response.get_json()["error"] == "route_verification_failed"


def test_replan_rejects_tool_state_for_different_travel_mode(client):
    state = _state_for("direct")
    produced_state = deepcopy(state)
    produced_state["travel_mode"] = "walk"
    payload = {
        "recommended": [], "distance_m": 0, "mode": "walk",
        "route_state": produced_state,
        "route_verification": {"status": "pass"},
    }
    with patch("agents.tools.execute_tool", return_value=(payload, {"route": payload})):
        response = client.post(
            "/api/route/replan",
            json={"route_state": state, "change": {"travel_mode": "bike"}},
        )
    assert response.status_code == 503
    assert response.get_json()["error"] == "route_verification_failed"


def test_multimodal_change_applies_mode_to_every_leg():
    from agents.route_state import apply_change

    state = _state_for("multimodal")
    changed = apply_change(state, {"travel_mode": "drive"})
    tool_name, arguments = routes._replan_tool_request(changed)
    assert tool_name == "plan_multimodal_route"
    assert [leg["mode"] for leg in arguments["legs"]] == ["drive", "drive"]


def test_navigation_progress_replan_targets_only_unvisited_via_stops(client):
    state = _state_for("via")
    state["via"] = {"type": "multi", "points": [
        {"name": "樱顶", "type": "poi"},
        {"name": "老图书馆", "type": "poi"},
    ]}
    change = {"navigation_progress": {
        "start": {
            "type": "coord",
            "coordinates": {"lng": 114.36, "lat": 30.53},
            "name": "我的位置",
        },
        "completed_via_count": 1,
        "current_leg_index": 0,
    }}
    expected = _verified_replan_state(state, change, conditions=[])
    payload = {
        "recommended": [{"lng": 114.36, "lat": 30.53}, {"lng": 114.37, "lat": 30.54}],
        "distance_m": 1000,
        "mode": "walk",
        "route_state": expected,
        "route_verification": {"status": "pass"},
    }

    def execute(name, arguments, _context):
        assert name == "plan_via_route"
        assert arguments["start"] == change["navigation_progress"]["start"]
        assert arguments["end"] == state["end"]
        assert arguments["via_name"] == "老图书馆"
        return payload, {"route": payload}

    with patch("api.routes.list_conditions", return_value=[]), \
         patch("agents.tools.execute_tool", side_effect=execute):
        response = client.post(
            "/api/route/replan",
            json={"route_state": state, "change": change},
        )

    assert response.status_code == 200
    assert response.get_json()["data"]["route_state"]["via"] == expected["via"]


def test_replan_keeps_verified_tour_order_from_tool(client):
    state = _state_for("tour")
    state["tour"]["pois"] = [
        {"name": "老图书馆", "type": "poi"},
        {"name": "樱顶", "type": "poi"},
    ]
    changed = _verified_replan_state(state, {"strategy": "flat"})
    changed["route_id"] = "verified-tool-route"
    changed["tour"]["pois"].reverse()
    changed["end"] = changed["tour"]["pois"][-1]
    payload = {
        "recommended": [], "distance_m": 0,
        "tour": {"mode": "walk"},
        "route_state": changed,
        "route_verification": {"status": "pass"},
    }
    with patch("api.routes.list_conditions", return_value=[]), \
         patch("agents.tools.execute_tool", return_value=(payload, {"route": payload})):
        response = client.post(
            "/api/route/replan",
            json={"route_state": state, "change": {"strategy": "flat"}},
        )
    assert response.status_code == 200
    returned = response.get_json()["data"]["route_state"]
    assert returned["route_id"] == "verified-tool-route"
    assert returned["tour"]["pois"] == changed["tour"]["pois"]
    assert returned["end"] == changed["end"]


def test_replan_direct_uses_real_verified_tool_result(client, monkeypatch):
    graph = nx.MultiDiGraph()
    graph.add_node(1, x=114.3600, y=30.5300)
    graph.add_node(2, x=114.3610, y=30.5300)
    graph.add_edge(1, 2, key=0, length=100.0, highway="footway",
                   slope_level=2, scenery_level=3)
    monkeypatch.setattr(tools, "_ensure_graph", lambda: graph)
    monkeypatch.setattr(tools, "_plan_common", lambda _args, _context: (
        graph, graph, "walk", None,
    ))
    monkeypatch.setattr(tools, "_resolve_endpoint", lambda ref, _graph: (
        1 if ref["name"] == "珞珈门" else 2, ref["name"], None,
    ))
    monkeypatch.setattr(tools, "_endpoint_access_evidence", lambda *_args: {
        "status": "unverified_nearby_network_node", "snap_distance_m": 0,
    })
    monkeypatch.setattr(tools, "find_poi_ambiguous", lambda _name: (None, []))
    monkeypatch.setattr(routes, "_current_data_version", lambda: current_data_version(graph))
    monkeypatch.setattr(routes, "list_conditions", lambda **_kwargs: [])

    state = _state_for("direct")
    state["data_version"] = current_data_version(graph)
    response = client.post(
        "/api/route/replan",
        json={"route_state": state, "change": {"strategy": "flat"}},
    )
    assert response.status_code == 200, response.get_json()
    payload = response.get_json()["data"]
    assert payload["route_verification"]["status"] == "pass"
    assert payload["recommended_edge_ids"] == [[1, 2, 0]]
    assert payload["route_state"]["strategy"]["name"] == "flat"


def _signed_conditional_replan(client, monkeypatch, *, state=None, change=None,
                               outcome="verified_open", base_route_id="fallback-route",
                               policy_id="policy-route-one-use", evidence_bindings=None):
    state = deepcopy(state or _state_for("direct"))
    state["data_version"] = "conditional-data-v1"
    state["road_condition_version"] = "conditional-roads-v1"
    change = change or {"navigation_progress": {
        "start": {
            "type": "coord", "coordinates": {"lng": 114.36, "lat": 30.53},
            "name": "我的位置",
        },
        "completed_via_count": 0,
        "current_leg_index": 0,
    }}
    owner = {"database_url": "postgresql://isolated-conditional-test", "owner_id": "owner-a"}
    with client.application.app_context():
        token = conditional_tokens.issue_branch_token(
            state, outcome, base_route_id, proof_identity=owner,
            policy_id=policy_id, expires_at_epoch=time.time() + 300,
            evidence_bindings=evidence_bindings,
        )
    assert token
    monkeypatch.setattr(routes, "_current_data_version", lambda: "conditional-data-v1")
    monkeypatch.setattr(routes, "_current_road_condition_version",
                        lambda _conditions=None: "conditional-roads-v1")
    monkeypatch.setattr(routes.route_reuse_module, "authenticated_proof_identity",
                        lambda: owner)
    monkeypatch.setattr(routes, "list_conditions", lambda **_kwargs: [])
    return state, change, owner, {
        "outcome": outcome, "base_route_id": base_route_id, "token": token,
    }


def _make_pending_execution_clue(tmp_path, monkeypatch, *, valid_from=None, valid_to=None):
    monkeypatch.setattr(road_clues, "_CLUES_FILE", str(tmp_path / "conditional-clues.json"))
    now = time.time()
    row = road_clues.create_clue({
        "kind": "ugc_report", "summary": "施工线索", "raw_text": "仅本地测试材料",
        "valid_from": now - 60 if valid_from is None else valid_from,
        "valid_to": now + 600 if valid_to is None else valid_to,
        "draft": {"event_type": "construction", "action": "closure",
                   "affected_modes": ["walk"], "direction": "forward"},
        "edge_candidates": [{"u": 1, "v": 2, "key": 0, "road_name": "测试路",
                             "distance_m": 5}],
    })
    return row


def _stub_conditional_replan_execution(monkeypatch, state, change, *, consumed=None,
                                       execute_calls=None):
    consumed = consumed if consumed is not None else []
    execute_calls = execute_calls if execute_calls is not None else []
    monkeypatch.setattr(
        "storage.conditional_branch_repository.consume_policy_once",
        lambda *_args, **_kwargs: consumed.append(True) or True,
    )

    def execute(_name, _arguments, _context):
        execute_calls.append(True)
        requested = apply_change(state, change)
        current = requested["strategy"]
        requested["strategy"] = select_route_strategy(
            query=requested["original_query"], explicit_strategy=current["name"],
            strategy_source=current.get("source", "button"),
            custom_weights=current.get("weights"),
        ).as_dict()
        requested["road_condition_version"] = "conditional-roads-v1"
        payload = {
            "recommended": [{"lng": 114.36, "lat": 30.53},
                            {"lng": 114.37, "lat": 30.54}],
            "distance_m": 1000, "mode": "walk", "route_state": requested,
            "route_verification": {"status": "pass"},
        }
        return payload, {"route": payload}

    monkeypatch.setattr("agents.tools.execute_tool", execute)
    return consumed, execute_calls


def test_signed_conditional_replan_is_owner_bound_and_consumed_once(client, monkeypatch):
    state, change, _owner, branch = _signed_conditional_replan(client, monkeypatch)
    consumed = set()
    calls = []

    def consume(_url, *, policy_id, owner_id, expires_at_epoch):
        assert owner_id == "owner-a"
        assert expires_at_epoch > time.time()
        if policy_id in consumed:
            return False
        consumed.add(policy_id)
        return True

    def execute(_name, _arguments, _context):
        calls.append(True)
        requested = apply_change(state, change)
        prior_strategy = requested["strategy"]
        requested["strategy"] = select_route_strategy(
            query=requested["original_query"],
            explicit_strategy=prior_strategy["name"],
            strategy_source=prior_strategy.get("source", "button"),
            custom_weights=prior_strategy.get("weights"),
        ).as_dict()
        requested["road_condition_version"] = "conditional-roads-v1"
        payload = {
            "recommended": [{"lng": 114.36, "lat": 30.53}, {"lng": 114.37, "lat": 30.54}],
            "distance_m": 1000, "mode": "walk", "route_state": requested,
            "route_verification": {"status": "pass"},
        }
        return payload, {"route": payload}

    monkeypatch.setattr(
        "storage.conditional_branch_repository.consume_policy_once", consume,
    )
    monkeypatch.setattr("agents.tools.execute_tool", execute)
    body = {"route_state": state, "change": change, "conditional_branch": branch}

    response = client.post("/api/route/replan", json=body)
    assert response.status_code == 200, response.get_json()
    assert response.get_json()["data"]["route_state"]["start"]["name"] == "我的位置"

    replay = client.post("/api/route/replan", json=body)
    assert replay.status_code == 409
    assert replay.get_json()["error"] == "conditional_branch_replayed"
    assert len(calls) == 2


def test_conditional_replan_accepts_unchanged_active_clue_snapshot(client, monkeypatch, tmp_path):
    clue = _make_pending_execution_clue(tmp_path, monkeypatch)
    binding = road_clues.execution_binding(clue)
    state, change, _owner, branch = _signed_conditional_replan(
        client, monkeypatch, evidence_bindings=[binding],
    )
    consumed, calls = _stub_conditional_replan_execution(monkeypatch, state, change)

    response = client.post("/api/route/replan", json={
        "route_state": state, "change": change, "conditional_branch": branch,
    })

    assert response.status_code == 200, response.get_json()
    assert consumed == [True]
    assert calls == [True]


def test_failed_conditional_route_does_not_consume_token_and_can_retry(
        client, monkeypatch, tmp_path):
    clue = _make_pending_execution_clue(tmp_path, monkeypatch)
    state, change, _owner, branch = _signed_conditional_replan(
        client, monkeypatch, evidence_bindings=[road_clues.execution_binding(clue)],
    )
    consumed = []
    monkeypatch.setattr(
        "storage.conditional_branch_repository.consume_policy_once",
        lambda *_args, **_kwargs: consumed.append(True) or True,
    )
    monkeypatch.setattr(
        "agents.tools.execute_tool",
        lambda *_args: ({"error": "road_conditions_unavailable",
                         "message": "test failure"}, None),
    )
    body = {"route_state": state, "change": change, "conditional_branch": branch}

    failed = client.post("/api/route/replan", json=body)
    assert failed.status_code == 503
    assert consumed == []

    _stub_conditional_replan_execution(monkeypatch, state, change, consumed=consumed)
    succeeded = client.post("/api/route/replan", json=body)
    assert succeeded.status_code == 200, succeeded.get_json()
    assert consumed == [True]


def test_unavailable_clue_store_fails_closed_and_releases_lock(client, monkeypatch, tmp_path):
    clue = _make_pending_execution_clue(tmp_path, monkeypatch)
    state, change, _owner, branch = _signed_conditional_replan(
        client, monkeypatch, evidence_bindings=[road_clues.execution_binding(clue)],
    )
    with open(road_clues._CLUES_FILE, "w", encoding="utf-8") as stream:
        stream.write("{")
    consumed, _calls = _stub_conditional_replan_execution(monkeypatch, state, change)

    response = client.post("/api/route/replan", json={
        "route_state": state, "change": change, "conditional_branch": branch,
    })

    assert response.status_code == 503
    assert response.get_json()["error"] == "conditional_branch_evidence_unavailable"
    assert consumed == []
    with road_clues.clue_store_lock():
        assert True


def test_token_that_expires_during_route_calculation_does_not_consume_or_switch(
        client, monkeypatch):
    state, change, _owner, branch = _signed_conditional_replan(client, monkeypatch)
    consumed = []
    _stub_conditional_replan_execution(monkeypatch, state, change, consumed=consumed)
    expired_now = time.time() + 301
    monkeypatch.setattr(routes, "time", type("FixedClock", (), {
        "time": staticmethod(lambda: expired_now),
    })())

    response = client.post("/api/route/replan", json={
        "route_state": state, "change": change, "conditional_branch": branch,
    })

    assert response.status_code == 409
    assert response.get_json()["error"] == "conditional_branch_expired"
    assert consumed == []


@pytest.mark.parametrize("version_kind", ["network", "road_event"])
def test_conditional_replan_rejects_version_race_at_final_acceptance(
        client, monkeypatch, version_kind):
    state, change, _owner, branch = _signed_conditional_replan(client, monkeypatch)
    consumed = []
    _stub_conditional_replan_execution(monkeypatch, state, change)
    if version_kind == "network":
        versions = iter([
            "conditional-data-v1", "conditional-data-v1", "conditional-data-v2",
        ])
        monkeypatch.setattr(routes, "_current_data_version", lambda: next(versions))
    else:
        versions = iter([
            "conditional-roads-v1", "conditional-roads-v1", "conditional-roads-v2",
        ])
        monkeypatch.setattr(
            routes, "_current_road_condition_version", lambda _conditions=None: next(versions),
        )
    monkeypatch.setattr(
        "storage.conditional_branch_repository.consume_policy_once",
        lambda *_args, **_kwargs: consumed.append(True) or True,
    )

    response = client.post("/api/route/replan", json={
        "route_state": state, "change": change, "conditional_branch": branch,
    })

    assert response.status_code == 409
    assert response.get_json()["error"] == "route_state_version_conflict"
    assert consumed == []


@pytest.mark.parametrize("mutation", ["update", "delete"])
def test_conditional_replan_rejects_changed_or_deleted_clue_before_consumption(
        client, monkeypatch, tmp_path, mutation):
    clue = _make_pending_execution_clue(tmp_path, monkeypatch)
    state, change, _owner, branch = _signed_conditional_replan(
        client, monkeypatch, evidence_bindings=[road_clues.execution_binding(clue)],
    )
    if mutation == "update":
        road_clues.update_clue(clue["clue_id"], {"summary": "更新后的道路线索"})
    else:
        with road_clues.clue_store_lock():
            rows, _changed = road_clues._load_current()
            road_clues._save(
                [row for row in rows if row["clue_id"] != clue["clue_id"]],
            )
    consumed, calls = [], []
    _stub_conditional_replan_execution(
        monkeypatch, state, change, consumed=consumed, execute_calls=calls,
    )
    monkeypatch.setattr(
        "storage.conditional_branch_repository.consume_policy_once",
        lambda *_args, **_kwargs: consumed.append(True) or True,
    )

    response = client.post("/api/route/replan", json={
        "route_state": state, "change": change, "conditional_branch": branch,
    })

    assert response.status_code == 409
    assert response.get_json()["error"] == "conditional_branch_evidence_stale"
    assert consumed == []
    assert calls == [True]


def test_conditional_replan_rechecks_every_clue_in_a_batch(client, monkeypatch, tmp_path):
    first = _make_pending_execution_clue(tmp_path, monkeypatch)
    second = road_clues.create_clue({
        "kind": "ugc_report", "summary": "第二条线索",
        "valid_from": time.time() - 60, "valid_to": time.time() + 600,
        "draft": {"event_type": "construction", "action": "closure",
                   "affected_modes": ["walk"], "direction": "forward"},
        "edge_candidates": [{"u": 1, "v": 2, "key": 0, "road_name": "测试路",
                             "distance_m": 5}],
    })
    bindings = [road_clues.execution_binding(first), road_clues.execution_binding(second)]
    state, change, _owner, branch = _signed_conditional_replan(
        client, monkeypatch, evidence_bindings=bindings,
    )
    road_clues.update_clue(second["clue_id"], {"review_note": "复核信息已改变"})
    consumed, calls = [], []
    _stub_conditional_replan_execution(
        monkeypatch, state, change, consumed=consumed, execute_calls=calls,
    )
    monkeypatch.setattr(
        "storage.conditional_branch_repository.consume_policy_once",
        lambda *_args, **_kwargs: consumed.append(True) or True,
    )

    response = client.post("/api/route/replan", json={
        "route_state": state, "change": change, "conditional_branch": branch,
    })

    assert response.status_code == 409
    assert response.get_json()["error"] == "conditional_branch_evidence_stale"
    assert consumed == []
    assert calls == [True]


@pytest.mark.parametrize("window_case", [
    "expired", "not_yet_active", "start_boundary", "end_boundary",
])
def test_conditional_replan_enforces_half_open_clue_validity_window(
        client, monkeypatch, tmp_path, window_case):
    now = time.time()
    if window_case == "expired":
        clue = _make_pending_execution_clue(
            tmp_path, monkeypatch, valid_from=now - 120, valid_to=now + 1,
        )
        execution_now = now + 2
    elif window_case == "not_yet_active":
        clue = _make_pending_execution_clue(
            tmp_path, monkeypatch, valid_from=now + 30, valid_to=now + 300,
        )
        execution_now = now
    elif window_case == "start_boundary":
        clue = _make_pending_execution_clue(
            tmp_path, monkeypatch, valid_from=now + 30, valid_to=now + 300,
        )
        execution_now = now + 30
    else:
        clue = _make_pending_execution_clue(
            tmp_path, monkeypatch, valid_from=now - 30, valid_to=now + 60,
        )
        execution_now = now + 60
    state, change, _owner, branch = _signed_conditional_replan(
        client, monkeypatch, evidence_bindings=[road_clues.execution_binding(clue)],
    )
    # Keep the route request clock deterministic without changing the clue
    # store clock used by its lazy expiry maintenance.
    monkeypatch.setattr(routes, "time", type("FixedClock", (), {
        "time": staticmethod(lambda: execution_now),
    })())
    consumed = []
    _stub_conditional_replan_execution(monkeypatch, state, change, consumed=consumed)
    response = client.post("/api/route/replan", json={
        "route_state": state, "change": change, "conditional_branch": branch,
    })

    if window_case == "start_boundary":
        assert response.status_code == 200, response.get_json()
        assert consumed == [True]
    else:
        assert response.status_code == 409
        assert response.get_json()["error"] == "conditional_branch_evidence_stale"
        assert consumed == []


def test_clue_update_waits_until_signed_branch_is_consumed(client, monkeypatch, tmp_path):
    clue = _make_pending_execution_clue(tmp_path, monkeypatch)
    state, change, _owner, branch = _signed_conditional_replan(
        client, monkeypatch,
        evidence_bindings=[road_clues.execution_binding(clue)],
    )
    original_file_lock = road_clues._file_lock
    writer_attempting = threading.Event()
    writer_finished = threading.Event()
    worker_box = {}

    @contextmanager
    def observed_file_lock(path):
        if threading.current_thread().name == "conditional-clue-writer":
            writer_attempting.set()
        with original_file_lock(path):
            yield

    monkeypatch.setattr(road_clues, "_file_lock", observed_file_lock)

    def consume(*_args, **_kwargs):
        def update():
            try:
                road_clues.update_clue(clue["clue_id"], {"summary": "并发更新"})
            finally:
                writer_finished.set()

        worker = threading.Thread(target=update, name="conditional-clue-writer")
        worker_box["thread"] = worker
        worker.start()
        assert writer_attempting.wait(2)
        assert not writer_finished.wait(0.05)
        return True

    _stub_conditional_replan_execution(monkeypatch, state, change)
    monkeypatch.setattr("storage.conditional_branch_repository.consume_policy_once", consume)
    response = client.post("/api/route/replan", json={
        "route_state": state, "change": change, "conditional_branch": branch,
    })
    assert response.status_code == 200, response.get_json()
    worker_box["thread"].join(timeout=2)

    assert writer_finished.is_set()
    assert road_clues.get_clue(clue["clue_id"])["summary"] == "并发更新"


@pytest.mark.parametrize("storage_error", [None, "runtime", "postgres"])
def test_road_event_update_waits_for_conditional_branch_acceptance(
        client, monkeypatch, tmp_path, storage_error):
    event_file = tmp_path / "conditional-road-events.json"
    event_file.write_text("[]", encoding="utf-8")
    monkeypatch.setattr(road_conditions, "_CONDITIONS_FILE", str(event_file))
    monkeypatch.setattr(road_conditions, "_cache", None)
    monkeypatch.setattr(road_conditions, "_cache_mtime", 0)
    monkeypatch.setattr(road_conditions, "_cache_error", None)
    state, change, _owner, branch = _signed_conditional_replan(client, monkeypatch)
    writer_started = threading.Event()
    writer_finished = threading.Event()
    writer_box = {}

    def consume(*_args, **_kwargs):
        def update_event():
            writer_started.set()
            road_conditions.add_condition("closure", "在途更新", {
                "u": 1, "v": 2, "key": 0,
                "snap_lng_gcj": 114.35, "snap_lat_gcj": 30.54,
            })
            writer_finished.set()

        writer = threading.Thread(target=update_event, name="conditional-event-writer")
        writer_box["thread"] = writer
        writer.start()
        assert writer_started.wait(2)
        assert not writer_finished.wait(0.05)
        if storage_error == "runtime":
            raise RuntimeError("test storage outage")
        if storage_error == "postgres":
            raise psycopg.OperationalError("test database outage")
        return True

    _stub_conditional_replan_execution(monkeypatch, state, change)
    monkeypatch.setattr(
        "storage.conditional_branch_repository.consume_policy_once", consume,
    )
    response = client.post("/api/route/replan", json={
        "route_state": state, "change": change, "conditional_branch": branch,
    })
    writer_box["thread"].join(timeout=2)

    assert not writer_box["thread"].is_alive()
    assert writer_finished.is_set()
    if storage_error is not None:
        assert response.status_code == 503
        assert response.get_json()["error"] == "conditional_branch_storage_unavailable"
    else:
        assert response.status_code == 200, response.get_json()
    assert len(road_conditions.list_conditions(include_inactive=True, strict=True)) == 1


@pytest.mark.parametrize("change", [
    {"strategy": "flat"},
    {"travel_mode": "bike"},
])
def test_signed_conditional_replan_rejects_changes_outside_navigation_progress(
        client, monkeypatch, change):
    state, _default_change, _owner, branch = _signed_conditional_replan(
        client, monkeypatch, change={"navigation_progress": {
            "start": {"type": "coord", "coordinates": {"lng": 114.36, "lat": 30.53},
                      "name": "我的位置"},
            "completed_via_count": 0, "current_leg_index": 0,
        }},
    )
    response = client.post("/api/route/replan", json={
        "route_state": state, "change": change, "conditional_branch": branch,
    })
    assert response.status_code == 400
    assert response.get_json()["error"] == "invalid_conditional_branch_change"


def test_signed_conditional_replan_rejects_client_edited_branch_constraints(client, monkeypatch):
    state, change, _owner, branch = _signed_conditional_replan(client, monkeypatch)
    tampered = deepcopy(state)
    tampered["hard_constraints"]["excluded_edge_ids"] = [[2, 3, 0]]

    response = client.post("/api/route/replan", json={
        "route_state": tampered, "change": change, "conditional_branch": branch,
    })

    assert response.status_code == 409
    assert response.get_json()["error"] == "conditional_branch_invalid"


def test_signed_conditional_replan_rejects_changed_road_event_version_before_consuming(
        client, monkeypatch):
    state = _state_for("direct")
    state["data_version"] = "conditional-data-v1"
    state["road_condition_version"] = "old-roads-v1"
    owner = {"database_url": "postgresql://isolated-conditional-test", "owner_id": "owner-a"}
    with client.application.app_context():
        token = conditional_tokens.issue_branch_token(
            state, "verified_open", "fallback-route", proof_identity=owner,
            policy_id="policy-road-race", expires_at_epoch=time.time() + 300,
        )
    monkeypatch.setattr(routes, "_current_data_version", lambda: "conditional-data-v1")
    monkeypatch.setattr(routes, "_current_road_condition_version",
                        lambda _conditions=None: "new-roads-v2")
    monkeypatch.setattr(routes.route_reuse_module, "authenticated_proof_identity", lambda: owner)
    monkeypatch.setattr(routes, "list_conditions", lambda **_kwargs: [])
    consumed = []
    monkeypatch.setattr(
        "storage.conditional_branch_repository.consume_policy_once",
        lambda *_args, **_kwargs: consumed.append(True) or True,
    )
    change = {"navigation_progress": {
        "start": {"type": "coord", "coordinates": {"lng": 114.36, "lat": 30.53},
                  "name": "我的位置"},
        "completed_via_count": 0, "current_leg_index": 0,
    }}

    response = client.post("/api/route/replan", json={
        "route_state": state, "change": change,
        "conditional_branch": {"outcome": "verified_open", "base_route_id": "fallback-route",
                                "token": token},
    })

    assert response.status_code == 409
    assert response.get_json()["error"] == "route_state_version_conflict"
    assert consumed == []


def test_chat_context_uses_canonical_route_state_when_no_pending_intent():
    state = _state_for("via")

    context = routes._normalize_chat_context({
        "history": [{"role": "user", "content": "上一轮"}],
        "previous_route_state": state,
    })

    assert context["previous_intent"]["start"] == state["start"]
    assert context["previous_intent"]["end"] == state["end"]
    assert context["previous_intent"]["mode"] == "walk"
    assert context["previous_intent"]["strategy_hint"] == "shortest"
    assert context["constraints"] == state["hard_constraints"]
