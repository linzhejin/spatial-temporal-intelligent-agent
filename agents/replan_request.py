"""Build deterministic tool requests from validated route state."""

from __future__ import annotations


def build_replan_tool_request(state: dict) -> tuple[str, dict]:
    """Convert validated route semantics into the matching route tool call."""
    common = {
        "start": state["start"],
        "constraints": state["hard_constraints"],
        "strategy": state["strategy"]["name"],
        "strategy_source": state["strategy"].get("source", "button"),
    }
    if state["strategy"]["name"] == "custom":
        common["weights"] = state["strategy"].get("weights")

    kind = state["route_kind"]
    if kind == "direct":
        return "plan_route", {
            **common,
            "end": state["end"],
            "mode": state["travel_mode"],
        }
    if kind == "via":
        via = state["via"]
        args = {
            **common,
            "end": state["end"],
            "mode": state["travel_mode"],
        }
        if via.get("type") == "multi":
            args["via_points"] = via.get("points", [])
            return "plan_via_route", args
        if via.get("poi_id"):
            # Keep the stable POI identity so route-state verification remains exact.
            args["via_points"] = [via]
            return "plan_via_route", args
        coordinates = via.get("coordinates") if isinstance(via, dict) else None
        if coordinates:
            args["via_coord"] = coordinates
        else:
            args["via_name"] = via.get("name", "")
        return "plan_via_route", args
    if kind == "itinerary":
        via = state["via"]
        stops = via.get("points", []) if via.get("type") == "multi" else [via]
        itinerary = state["itinerary"]
        return "plan_itinerary", {
            **common,
            "end": state["end"],
            "mode": state["travel_mode"],
            "stops": stops,
            "time_budget_min": itinerary["time_budget_min"],
            "stop_duration_min": itinerary["stop_duration_min"],
            "_execution_deadline_epoch": itinerary.get("deadline_epoch"),
        }
    if kind == "tour":
        tour = state["tour"]
        return "plan_tour", {
            **common,
            "mode": state["travel_mode"],
            "theme": tour.get("theme", "scenery"),
            "loop": bool(tour.get("loop", True)),
            "poi_names": [poi.get("name") for poi in tour.get("pois", []) if poi.get("name")],
            "max_pois": max(2, len(tour.get("pois", []))),
        }

    legs = []
    for leg in state["legs"]:
        via = leg.get("via")
        legs.append({
            "end": leg.get("end"),
            "mode": leg.get("travel_mode") or leg.get("mode") or state["travel_mode"],
            **({"via_name": via["name"]} if isinstance(via, dict) and via.get("name") else {}),
        })
    return "plan_multimodal_route", {**common, "legs": legs}
