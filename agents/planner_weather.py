"""Weather lookup and response enrichment for planner request branches."""
from __future__ import annotations

import re
from collections.abc import Callable


def fetch_requested_weather(
    text: str,
    *,
    uid: str | None,
    execute_tool: Callable,
) -> dict | None:
    """Fetch weather only when the user asks for it and has not declined it."""
    if not re.search(r"天气|气温|现在.*(?:下雨|下雪)", text or ""):
        return None
    if re.search(r"(?:不用|无需|不要|不必)(?:再)?(?:查|看|问)?(?:天气|气温)", text or ""):
        return None
    result, _ = execute_tool("get_weather", {}, {"query": text, "uid": uid})
    return result if isinstance(result, dict) else {"error": "weather_unavailable"}


def add_route_weather(response: dict, weather: dict | None) -> dict:
    """Append a concise weather result and keep clarification text in sync."""
    if weather is None:
        return response
    if not weather.get("error") and isinstance(weather.get("weather"), str) and weather["weather"]:
        description = weather["weather"]
        temperature = weather.get("temperature")
        if isinstance(temperature, (int, float)) and not isinstance(temperature, bool):
            description += f"、{temperature:g}°C"
        response["message"] += f" 天气参考：{description}。"
        response["weather"] = weather
    else:
        response["message"] += " 天气暂时获取不到。"
    if response.get("response_kind") == "clarify" and isinstance(response.get("clarify"), dict):
        response["clarify"]["question"] = response["message"]
    return response
