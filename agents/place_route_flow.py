"""多段路线重算、合并与后续地点选择流程。"""

import re
from collections.abc import Callable
from copy import deepcopy
from functools import partial

import config
from agents import place_route_validation
from agents import tools as agent_tools
from agents.place_request import (
    _candidate_snapshot_rows,
    _place_candidate_limit,
    _place_candidate_radius_m,
    _place_request_state,
)
from agents.place_route_validation import _place_tool_constraints
from agents.preferences import detect_strategy_hint
from agents.route_messages import _road_condition_feedback


from agents.place_route_results import (
    PlaceFlowHooks,
    _add_combined_direct_reference,
    _combined_place_route,
    _join_leg_paths,  # noqa: F401 - retained as a planner compatibility helper.
    _place_replan_notice,
    _replan_changed_place_route,  # noqa: F401 - retained as a planner compatibility helper.
    _route_message_with_detour,
)


def _prepare_next_place_stage(
    route_response: dict,
    destination: dict,
    saved_request: dict | None,
    next_request: dict,
    remaining_followups: list[dict],
    completed_legs: list[dict],
    *,
    query: str,
    uid: str | None,
    execute_tool: Callable,
    context: dict | None,
    hooks: PlaceFlowHooks,
) -> dict:
    """Build the next-stage request and ask for a confirmed destination."""
    next_query = str(next_request.get("query") or "").strip()
    next_activities = list(next_request.get("activities") or [])
    next_categories = list(next_request.get("subcategories") or [])
    destination_name = str(destination.get("name") or "").strip()
    next_start = {
        "type": "poi",
        "name": destination_name,
        "poi_id": destination.get("id") or destination.get("poi_id"),
    }
    previous = {
        **(saved_request or {}),
        "root_query": (
            (saved_request or {}).get("root_query") or (saved_request or {}).get("original_query")
        ),
        "original_query": next_query or "下一站",
        "selected_poi_id": None,
        "candidate_poi_ids": [],
        "candidate_places": [],
        "candidate_pool": [],
        "search_anchor": None,
    }
    pending = _place_request_state(
        next_query or "下一站",
        activities=next_activities,
        subcategories=next_categories,
        pending_slot="follow_up",
        start=next_start,
        follow_up_requests=remaining_followups,
        previous=previous,
        mode=(saved_request or {}).get("mode") or route_response["route"].get("mode") or "walk",
        constraints=(saved_request or {}).get("constraints") or {},
        candidate_poi_ids=[],
    )
    if pending.get("strategy") is None:
        route_strategy = (
            (route_response["route"].get("route_state") or {}).get("strategy") or {}
        ).get("name")
        if route_strategy in {"shortest", "recommended", "scenery", "flat", "greenery"}:
            pending["strategy"] = route_strategy
    pending["completed_legs"] = completed_legs
    from agents.result_maintenance import capture_dependencies

    pending["result_dependencies"] = capture_dependencies(
        completed_legs,
        task_revision=(context or {}).get("task_revision") if isinstance(context, dict) else None,
    )
    route_response["needs_input"] = True
    route_response["place_request"] = pending
    if not next_query or not (next_activities or next_categories):
        pending["pending_slot"] = "destination"
        question = (
            "已规划到当前地点。你要回哪栋宿舍？请说具体楼栋名称。"
            if re.search(r"宿舍|寝室", next_query)
            else "已规划到当前地点。下一站要去哪里？请说具体地点名称。"
        )
        route_response["clarify"] = {"question": question, "options": []}
        return route_response
    lookup_args = {
        "subcategories": next_categories,
        "activities": next_activities,
        "mode": pending["mode"],
        "limit": _place_candidate_limit(next_query, next_activities, catalog=False),
        "start": next_start,
        "max_distance_m": _place_candidate_radius_m(next_query, next_categories),
    }
    try:
        lookup_constraints = place_route_validation._place_candidate_constraints(
            pending["constraints"],
            pending["completed_legs"],
            dependencies=pending["result_dependencies"],
            tool_constraints=_place_tool_constraints,
            snapshot_issue=hooks.route_snapshot_issue,
            route_constraint_issue=hooks.route_constraint_issue,
        )
    except (TypeError, ValueError) as exc:
        question = str(exc) or "前序行程的剩余约束暂时无法核验。"
        route_response["clarify"] = {"question": question, "options": []}
        return route_response
    if lookup_constraints:
        lookup_args["constraints"] = lookup_constraints
    lookup, artifact = execute_tool(
        "search_poi_candidates",
        lookup_args,
        {"query": next_query, "uid": uid},
    )
    if isinstance(lookup, dict):
        from agents.result_maintenance import record_candidate_snapshot

        record_candidate_snapshot(pending, lookup)
    candidates = ((artifact or {}).get("candidates") if isinstance(artifact, dict) else None) or []
    if isinstance(lookup, dict) and lookup.get("error"):
        question = "第一段路线已生成。下一站的地点暂时查不到，请稍后重试或说明另一个地点。"
    elif not candidates:
        question = "第一段路线已生成。校园地点库暂未找到下一站的合适地点，请换个地点需求。"
    else:
        for candidate in candidates:
            candidate["place_id"] = candidate.get("poi_id")
            candidate["recommendation_start_name"] = destination_name
        pending["pending_slot"] = "selection"
        pending["candidate_poi_ids"] = [item["poi_id"] for item in candidates if item.get("poi_id")]
        pending["candidate_places"] = _candidate_snapshot_rows(candidates)
        route_response["candidates"] = candidates
        question = f"下一步从{destination_name}出发找{next_query}，请选择地点。"
        if lookup_constraints.get("max_duration_s"):
            question += "候选估时未计入天气，选择后仍需核验整程时间。"
    route_response["clarify"] = {
        "question": question,
        "options": [] if candidates else ["重试查找"],
    }
    return route_response


def _finalize_completed_prefix(
    route_response: dict,
    completed_legs: list[dict],
    saved_request: dict | None,
    current_leg: dict,
    *,
    proof_identity: dict | None,
    query: str,
    uid: str | None,
    hooks: PlaceFlowHooks,
) -> tuple[dict, bool]:
    """Return the refreshed response and whether stage processing may continue."""
    if len(completed_legs) > 1:
        root_query = str(
            (saved_request or {}).get("root_query")
            or (saved_request or {}).get("original_query")
            or ""
        )
        join_issue = hooks.route_join_issue(completed_legs)
        if not join_issue:
            join_issue = hooks.route_constraint_issue(
                completed_legs, (saved_request or {}).get("constraints") or {}
            )
        if not join_issue:
            join_issue = hooks.route_snapshot_issue(completed_legs)
        replan_reason = join_issue
        refreshed_route = None
        refresh_error = None
        from agents.result_maintenance import may_keep_prefix

        identity_is_trusted = (
            isinstance(proof_identity, dict)
            and bool(proof_identity.get("owner_id"))
            and bool(proof_identity.get("task_id"))
            and type(proof_identity.get("task_revision")) is int
        )
        policy = getattr(config, "RESULT_MAINTENANCE_POLICY", "full_recompute")
        keep_prefix = (
            not join_issue
            and policy == "conservative"
            and identity_is_trusted
            and may_keep_prefix(
                (saved_request or {}).get("result_dependencies"),
                completed_legs[:-1],
                mode=(saved_request or {}).get("mode"),
                next_leg=current_leg,
            )
            and all(
                (leg.get("route_state") or {}).get("travel_mode")
                == (saved_request or {}).get("mode")
                for leg in completed_legs
            )
        )
        if not keep_prefix:
            refreshed_route, refresh_error = hooks.replan_changed(
                completed_legs,
                {
                    "query": root_query + " " + query,
                    "uid": uid,
                    "task_constraints": (saved_request or {}).get("constraints") or {},
                    "confirmed_strategy_override": (saved_request or {}).get(
                        "confirmed_strategy_override"
                    ),
                    "task_root_query": root_query,
                    "follow_up_requests": (saved_request or {}).get("follow_up_requests") or [],
                },
            )
            if refreshed_route is not None:
                join_issue = None
            elif not join_issue:
                join_issue = "先前结果缺少可复用证据或要求完整重算"
        if join_issue:
            pending = _place_request_state(
                "重新规划全程",
                pending_slot="route_retry",
                previous=saved_request,
            )
            pending["completed_legs"] = completed_legs
            route_response["response_kind"] = "clarify"
            route_response["route"] = None
            route_response["route_kind"] = None
            route_response["candidates"] = None
            route_response["needs_input"] = True
            route_response["place_request"] = pending
            question = (
                f"各段已单独规划，但{join_issue}。{refresh_error or ''}无法确认完整路线。"
                "已保留你的行程，可以点击“重试”。"
            )
            route_response["message"] = question
            route_response["clarify"] = {"question": question, "options": ["重试"]}
            return route_response, False
        route_response["route"] = refreshed_route or _combined_place_route(completed_legs)
        if refreshed_route is None:
            _add_combined_direct_reference(
                route_response["route"], completed_legs, root_query, uid, hooks=hooks
            )
        route_response["result_maintenance"] = {
            "policy": policy if policy in {"conservative", "full_recompute"} else "full_recompute",
            "prefix_action": "retained" if keep_prefix else "recomputed",
            "candidate_action": "selected_from_current_list",
            "itinerary_action": "recomputed" if refreshed_route else "reassembled",
            "time_action": "updated",
            "explanation_action": "regenerated",
            "dependencies": deepcopy((saved_request or {}).get("result_dependencies")),
        }
        route_response["route_kind"] = (
            "multimodal" if len({leg.get("mode") for leg in completed_legs}) > 1 else "via"
        )
        route_response["message"] = _route_message_with_detour(
            route_response["route"], root_query
        ) + _road_condition_feedback(
            route_response["route"],
            str((saved_request or {}).get("original_query") or "") + " " + query,
        )
        if refreshed_route is not None:
            route_response["message"] += _place_replan_notice(replan_reason)
        if route_response["route"].get("route_state_unavailable"):
            route_response["message"] += (
                "各段方式或约束不同，请在分段路线查看详情；全程暂不支持一键切换策略。"
            )
    return route_response, True


def _plan_named_final_stage(
    route_response: dict,
    destination: dict,
    saved_request: dict | None,
    followups: list[dict],
    completed_legs: list[dict],
    current_leg: dict,
    next_query: str,
    named_final_id: str,
    *,
    continue_stage: Callable,
    query: str,
    uid: str | None,
    execute_tool: Callable,
    hooks: PlaceFlowHooks,
) -> dict:
    """Plan an explicitly named final campus destination and verify the full trip."""
    if named_final_id == (destination.get("id") or destination.get("poi_id")):
        if len(followups) > 1:
            return continue_stage(
                {**route_response, "route": current_leg},
                destination,
                saved_request,
                followups[1:],
            )
        route_response["message"] += "你选的前一地点就是指定终点，无须再走第二段。"
        route_response["needs_input"] = False
        route_response["place_request"] = None
        route_response["suggestions"] = None
        return route_response
    final_poi = next(
        (poi for poi in agent_tools.load_pois() if poi.get("id") == named_final_id), None
    )
    if not final_poi:
        return {
            **route_response,
            "response_kind": "chat",
            "route": None,
            "route_kind": None,
            "message": "指定的终点已不在校园地点库中，无法显示全程路线。",
            "needs_input": False,
            "place_request": None,
        }
    final_args = {
        "start": {
            "type": "poi",
            "poi_id": destination.get("id") or destination.get("poi_id"),
            "name": destination.get("name", ""),
        },
        "end": {"type": "poi", "poi_id": named_final_id, "name": final_poi.get("name", "")},
        "mode": (saved_request or {}).get("mode")
        or route_response["route"].get("mode")
        or "walk",
    }
    saved_constraints = (saved_request or {}).get("constraints") or {}
    try:
        final_constraints = _place_tool_constraints(saved_constraints)
    except ValueError:
        message = "任务约束无法确认，请保留需求后重试。"
        return {
            **route_response,
            "response_kind": "clarify",
            "route": None,
            "route_kind": None,
            "message": message,
            "clarify": {"question": message, "options": ["重试"]},
            "needs_input": True,
            "place_request": saved_request,
            "candidates": None,
        }
    if final_constraints:
        final_args["constraints"] = final_constraints
    first_strategy = (
        (route_response["route"].get("route_state") or {}).get("strategy") or {}
    ).get("name")
    final_strategy = (
        first_strategy
        or (saved_request or {}).get("strategy")
        or detect_strategy_hint(
            str((saved_request or {}).get("original_query") or ""),
        )
    )
    if final_strategy in {"shortest", "recommended", "scenery", "flat", "greenery"}:
        final_args["strategy"] = final_strategy
    final_result, final_artifact = execute_tool(
        "plan_route",
        final_args,
        {"query": next_query, "uid": uid},
    )
    final_route = (
        (final_artifact or {}).get("route") if isinstance(final_artifact, dict) else None
    )
    if not final_route:
        pending = _place_request_state(
            "重试行程", pending_slot="selection", previous=saved_request
        )
        pending["selected_poi_id"] = destination.get("id") or destination.get("poi_id")
        if (
            pending["selected_poi_id"]
            and pending["selected_poi_id"] not in pending["candidate_poi_ids"]
        ):
            pending["candidate_poi_ids"].append(pending["selected_poi_id"])
        message = (final_result or {}).get(
            "message"
        ) or "终点路段暂时无法规划，未显示不完整的全程路线。"
        return {
            **route_response,
            "response_kind": "clarify",
            "route": None,
            "route_kind": None,
            "message": message,
            "clarify": {"question": message, "options": ["重试"]},
            "needs_input": True,
            "place_request": pending,
            "candidates": None,
        }
    if len(followups) > 1:
        previous = {**(saved_request or {}), "completed_legs": completed_legs}
        return continue_stage(
            {**route_response, "route": final_route}, final_poi, previous, followups[1:]
        )
    full_legs = completed_legs + [final_route]
    root_query = str(
        (saved_request or {}).get("root_query")
        or (saved_request or {}).get("original_query")
        or ""
    )
    join_issue = hooks.route_join_issue(full_legs)
    if not join_issue:
        join_issue = hooks.route_constraint_issue(
            full_legs, (saved_request or {}).get("constraints") or {}
        )
    if not join_issue:
        join_issue = hooks.route_snapshot_issue(full_legs)
    replan_reason = join_issue
    refreshed_route = None
    refresh_error = None
    prior_maintenance = route_response.get("result_maintenance") or {}
    policy = getattr(config, "RESULT_MAINTENANCE_POLICY", "full_recompute")
    weather_inputs = [leg.get("weather_input_sha256") for leg in full_legs]
    weather_consistent = bool(weather_inputs) and all(
        isinstance(value, str)
        and re.fullmatch(r"[0-9a-f]{64}", value)
        and value == weather_inputs[0]
        for value in weather_inputs
    )
    # If an earlier prefix was recomputed, completed_legs still holds
    # its old constituent segments. Recompute the complete sequence
    # rather than assembling those stale segments with the final leg.
    needs_replan = (
        bool(join_issue)
        or policy != "conservative"
        or prior_maintenance.get("prefix_action") == "recomputed"
        or not weather_consistent
    )
    if needs_replan:
        refreshed_route, refresh_error = hooks.replan_changed(
            full_legs,
            {
                "query": root_query + " " + query,
                "uid": uid,
                "task_constraints": (saved_request or {}).get("constraints") or {},
                "confirmed_strategy_override": (saved_request or {}).get(
                    "confirmed_strategy_override"
                ),
                "task_root_query": root_query,
                "follow_up_requests": (saved_request or {}).get("follow_up_requests") or [],
            },
        )
        if refreshed_route is not None:
            join_issue = None
        elif not join_issue:
            join_issue = "需要按当前数据重新计算完整行程"
    if join_issue:
        pending = _place_request_state(
            "重新规划全程", pending_slot="route_retry", previous=saved_request
        )
        pending["completed_legs"] = full_legs
        message = f"各段路线已算出，但{join_issue}。{refresh_error or ''}无法确认完整路线。已保留你的行程，可以点击“重试”。"
        return {
            **route_response,
            "response_kind": "clarify",
            "route": None,
            "route_kind": None,
            "message": message,
            "clarify": {"question": message, "options": ["重试"]},
            "needs_input": True,
            "place_request": pending,
            "candidates": None,
        }
    full_route = refreshed_route or _combined_place_route(full_legs)
    if refreshed_route is None:
        _add_combined_direct_reference(full_route, full_legs, root_query, uid, hooks=hooks)
    return {
        **route_response,
        "response_kind": "route",
        "route": full_route,
        "result_maintenance": {
            "policy": policy
            if policy in {"conservative", "full_recompute"}
            else "full_recompute",
            "prefix_action": "recomputed"
            if refreshed_route
            else (prior_maintenance.get("prefix_action") or "fresh"),
            "candidate_action": "selected_from_current_list",
            "itinerary_action": "recomputed" if refreshed_route else "reassembled",
            "time_action": "updated",
            "explanation_action": "regenerated",
            "dependencies": deepcopy((saved_request or {}).get("result_dependencies")),
        },
        "route_kind": "via",
        "message": _route_message_with_detour(full_route, root_query)
        + _road_condition_feedback(
            full_route, str((saved_request or {}).get("original_query") or "") + " " + query
        )
        + (_place_replan_notice(replan_reason) if refreshed_route is not None else ""),
        "needs_input": False,
        "place_request": None,
        "clarify": None,
        "suggestions": None,
    }


def _with_next_place_stage(
    route_response: dict,
    destination: dict,
    saved_request: dict | None,
    followups: list[dict],
    *,
    proof_identity: dict | None,
    query: str,
    uid: str | None,
    execute_tool: Callable,
    context: dict | None,
    hooks: PlaceFlowHooks,
) -> dict:
    continue_stage = partial(
        _with_next_place_stage,
        proof_identity=proof_identity,
        query=query,
        uid=uid,
        execute_tool=execute_tool,
        context=context,
        hooks=hooks,
    )

    current_leg = deepcopy(route_response["route"])
    completed_legs = list((saved_request or {}).get("completed_legs") or [])
    completed_legs.append(current_leg)
    route_response, may_continue = _finalize_completed_prefix(
        route_response,
        completed_legs,
        saved_request,
        current_leg,
        proof_identity=proof_identity,
        query=query,
        uid=uid,
        hooks=hooks,
    )
    if not may_continue:
        return route_response
    if not followups:
        if (
            isinstance(saved_request, dict)
            and saved_request.get("completed_legs")
            and isinstance(route_response.get("route"), dict)
        ):
            # This server-generated snapshot is retained with the completed
            # run. A later explicit activity edit can rebuild the last stage
            # without guessing the earlier goal from conversation prose.
            completed = deepcopy(saved_request)
            completed.update(
                {
                    "pending_slot": "selection",
                    "candidate_poi_ids": [],
                    "candidate_places": [],
                    "candidate_pool": [],
                    "selected_poi_id": None,
                }
            )
            route_response["completed_place_request"] = completed
        return route_response
    next_request = followups[0]
    next_query = str(next_request.get("query") or "").strip()
    named_final_id = next_request.get("destination_poi_id")
    if named_final_id:
        return _plan_named_final_stage(
            route_response,
            destination,
            saved_request,
            followups,
            completed_legs,
            current_leg,
            next_query,
            named_final_id,
            continue_stage=continue_stage,
            query=query,
            uid=uid,
            execute_tool=execute_tool,
            hooks=hooks,
        )
    return _prepare_next_place_stage(
        route_response,
        destination,
        saved_request,
        next_request,
        followups[1:],
        completed_legs,
        query=query,
        uid=uid,
        execute_tool=execute_tool,
        context=context,
        hooks=hooks,
    )
