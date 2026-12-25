"""Explicitly opt-in, sanitized Amap weather/traffic route probe.

No provider request is made unless --execute-live is supplied. The script
temporarily toggles the existing traffic setting in memory and uses a fresh
temporary cache path. It never prints credentials, provider URLs, raw provider
responses, or route geometry.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import logging
import tempfile
import time
from pathlib import Path


def _edge_digest(value):
    if not isinstance(value, list):
        return None
    encoded = json.dumps(value, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _route_summary(result):
    if not isinstance(result, dict):
        return {"status": "invalid_result"}
    if result.get("error"):
        return {"status": "error", "error_code": str(result.get("error"))[:80]}
    return {
        "status": "ok",
        "recommended_edges_sha256": _edge_digest(result.get("recommended_edge_ids")),
        "live_traffic_segments_on_route": (
            (result.get("live_traffic") or {}).get("matched_segments_on_recommended_route")
            if isinstance(result.get("live_traffic"), dict) else None
        ),
        "weather_input_present": bool(result.get("weather_input_sha256")),
    }


def run_probe():
    import config
    from agents import tools
    from spatial import live_traffic, weather

    if not str(config.AMAP_WEB_KEY or "").strip():
        raise RuntimeError("Amap Web credential is not configured; no request was made.")

    original_enabled = config.AMAP_TRAFFIC_ENABLED
    original_cache_path = config.AMAP_TRAFFIC_CACHE_PATH
    previous_logging_disable = logging.root.manager.disable
    result = {"schema_version": 1, "provider_calls": {"weather": 0, "traffic": 0}}

    with tempfile.TemporaryDirectory(prefix="campus-live-probe-") as temporary:
        try:
            config.AMAP_TRAFFIC_ENABLED = True
            config.AMAP_TRAFFIC_CACHE_PATH = str(Path(temporary) / "traffic-cache.json")
            logging.disable(logging.CRITICAL)

            weather_snapshot = weather.fetch_weather_live(force=True)
            result["provider_calls"]["weather"] = 1
            traffic_snapshot = live_traffic.fetch_live_traffic(force=True)
            result["provider_calls"]["traffic"] = 1

            context, error = tools._prepare_route_context(
                {}, route_modes="drive", include_event_history=True,
                load_current_weather=True,
            )
            if error:
                raise RuntimeError("Production route snapshot could not be prepared.")

            route_args = {
                "start": {"name": "桂园食堂"},
                "end": {"name": "樱顶"},
                "mode": "drive",
                "strategy": "shortest",
            }
            with_route, _ = tools._tool_plan_route(route_args, copy.deepcopy(context))

            without_context = copy.deepcopy(context)
            without_context["_route_conditions_snapshot"] = [
                item for item in without_context.get("_route_conditions_snapshot", [])
                if not (
                    isinstance(item, dict)
                    and isinstance(item.get("source"), dict)
                    and item["source"].get("kind") == "amap_live_traffic"
                )
            ]
            without_context["_route_condition_version_snapshot"] = [
                item for item in (without_context.get("_route_condition_version_snapshot") or [])
                if not (
                    isinstance(item, dict)
                    and isinstance(item.get("source"), dict)
                    and item["source"].get("kind") == "amap_live_traffic"
                )
            ]
            without_context.pop("_route_live_traffic_summary", None)
            without_context["_route_live_traffic_loaded"] = True
            without_context["_route_live_traffic_checked_at"] = time.time()
            without_route, _ = tools._tool_plan_route(route_args, without_context)

            summary = context.get("_route_live_traffic_summary") or {}
            traffic_conditions = [
                item for item in context.get("_route_conditions_snapshot", [])
                if (
                    isinstance(item, dict)
                    and isinstance(item.get("source"), dict)
                    and item["source"].get("kind") == "amap_live_traffic"
                )
            ]
            weather_public = weather_snapshot if isinstance(weather_snapshot, dict) else {}
            with_summary = _route_summary(with_route)
            without_summary = _route_summary(without_route)
            result.update({
                "weather": {
                    "response_present": bool(weather_public),
                    "temperature_c": weather_public.get("temperature"),
                    "provider_report_time_local": weather_public.get("reporttime"),
                    "loaded_by_route_snapshot": bool(context.get("_route_weather_snapshot")),
                    "weather_only_route_effect_isolated": False,
                },
                "traffic": {
                    "status": traffic_snapshot.get("status"),
                    "freshness": traffic_snapshot.get("freshness"),
                    "fetched_at": traffic_snapshot.get("fetched_at"),
                    "age_seconds": traffic_snapshot.get("age_seconds"),
                    "roads_count": traffic_snapshot.get("roads_count"),
                    "status_counts": traffic_snapshot.get("status_counts"),
                    "matched_road_count": summary.get("matched_road_count"),
                    "matched_directed_edge_count": summary.get("matched_edge_count"),
                    "soft_slowdown_conditions_in_route_snapshot": len(traffic_conditions),
                    "coverage_note": "Drive-mode soft traffic only; missing roads are unknown, not clear, and traffic is not closure truth.",
                },
                "route_comparison": {
                    "start": route_args["start"]["name"],
                    "end": route_args["end"]["name"],
                    "mode": route_args["mode"],
                    "strategy": route_args["strategy"],
                    "with_traffic": with_summary,
                    "without_traffic_soft_costs": without_summary,
                    "same_recommended_edge_sequence": (
                        with_summary.get("status") == "ok"
                        and without_summary.get("status") == "ok"
                        and with_summary.get("recommended_edges_sha256")
                        == without_summary.get("recommended_edges_sha256")
                    ),
                },
                "safety": {
                    "persistent_config_written": False,
                    "business_database_called": False,
                    "provider_url_or_credential_emitted": False,
                    "raw_provider_response_or_route_geometry_emitted": False,
                },
            })
            return result
        finally:
            config.AMAP_TRAFFIC_ENABLED = original_enabled
            config.AMAP_TRAFFIC_CACHE_PATH = original_cache_path
            logging.disable(previous_logging_disable)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--execute-live", action="store_true",
        help="Make one weather and one traffic provider request using current local credentials.",
    )
    parser.add_argument("--output", type=Path, help="Create a new sanitized JSON file; existing files are not overwritten.")
    args = parser.parse_args()
    if not args.execute_live:
        parser.error("No request was made. Supply --execute-live only when a new live probe is authorized.")

    result = run_probe()
    encoded = json.dumps(result, ensure_ascii=False, indent=2) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("x", encoding="utf-8", newline="\n") as stream:
            stream.write(encoded)
    print(encoded, end="")


if __name__ == "__main__":
    main()
