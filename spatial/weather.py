"""
天气感知模块

拉取高德实时天气（武汉），带内存缓存（TTL 30 分钟），
并将天气映射为对步行/骑行路线的动态影响：

  - 雨/雪/冻雨/冰雹：路面湿滑 → 陡坡、台阶边额外惩罚（智能避坡）
  - 高温（≥35°C）：倾向树荫/景观路（scenery 权重上调）
  - 大风：提示（对步行影响小）
  - 雾/霾：能见度低提示

天气是校园步行场景下唯一可自动获取、每天真实变化的动态环境因素
（高德不采集校内步道施工/拥堵，校内事件需走 road_conditions 上报渠道）。
"""

import json
import logging
import math
import os
import threading
import time
import urllib.parse
import urllib.request
from datetime import datetime, timedelta, timezone
from typing import Optional

logger = logging.getLogger(__name__)

# 武汉市 adcode
WUHAN_ADCODE = "420100"
WEATHER_API = "https://restapi.amap.com/v3/weather/weatherInfo"
OPEN_METEO_API = "https://api.open-meteo.com/v1/forecast"
OPEN_METEO_SOURCE = "Open-Meteo Weather Forecast API"
OPEN_METEO_ATTRIBUTION_URL = "https://open-meteo.com/en/docs"

# 缓存 TTL：30 分钟（天气变化慢，避免每次请求都调 API）
_CACHE_TTL = 30 * 60
_cache_lock = threading.Lock()
_cache = {"data": None, "ts": 0.0}
_OPEN_METEO_CACHE_TTL = 15 * 60
_OPEN_METEO_TIMEOUT_S = 3
_OPEN_METEO_MAX_BYTES = 16 * 1024
_open_meteo_cache_lock = threading.Lock()
_open_meteo_cache: dict[tuple[float, float], dict] = {}


def open_meteo_enabled() -> bool:
    """Free Open-Meteo use is opt-in pending deployment licence review."""
    return os.getenv("OPEN_METEO_WEATHER_ENABLED", "").strip().lower() in {
        "1", "true", "yes", "on",
    }


def _finite_float(value, *, minimum=None, maximum=None):
    if isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(number):
        return None
    if minimum is not None and number < minimum:
        return None
    if maximum is not None and number > maximum:
        return None
    return number


def _open_meteo_record(payload: dict, *, fetched_at: str) -> dict | None:
    """Normalize the model estimate without replacing its grid or valid time."""
    current = payload.get("current")
    units = payload.get("current_units")
    latitude = _finite_float(payload.get("latitude"), minimum=-90, maximum=90)
    longitude = _finite_float(payload.get("longitude"), minimum=-180, maximum=180)
    if not isinstance(current, dict) or not isinstance(units, dict):
        return None
    weather_code = current.get("weather_code")
    if isinstance(weather_code, bool) or not isinstance(weather_code, int) or not 0 <= weather_code <= 99:
        return None
    temperature = _finite_float(current.get("temperature_2m"), minimum=-100, maximum=70)
    precipitation = _finite_float(current.get("precipitation"), minimum=0, maximum=1000)
    rain = _finite_float(current.get("rain"), minimum=0, maximum=1000)
    snowfall = _finite_float(current.get("snowfall"), minimum=0, maximum=1000)
    interval = current.get("interval")
    if (latitude is None or longitude is None or temperature is None
            or precipitation is None or rain is None or snowfall is None
            or isinstance(interval, bool) or not isinstance(interval, int) or interval <= 0
            or not isinstance(current.get("time"), str)):
        return None
    fields = ("temperature_2m", "precipitation", "rain", "snowfall", "weather_code")
    return {
        "provider": OPEN_METEO_SOURCE,
        "status": "ok",
        "data_type": "current_weather_model_estimate",
        "model_valid_time": current["time"],
        "fetched_at": fetched_at,
        "grid_center_wgs84": {"latitude": latitude, "longitude": longitude},
        "interval_seconds": interval,
        "values": {key: current.get(key) for key in fields},
        "units": {key: units.get(key) for key in fields},
        "source_independence_status": "unknown",
    }


def fetch_open_meteo_current(latitude: float, longitude: float, *, force: bool = False) -> dict:
    """Fetch an optional, bounded Open-Meteo current-model estimate.

    The fixed HTTPS endpoint prevents configuration from redirecting requests.
    Coordinates are rounded to 0.01 degrees for cache identity and privacy.
    """
    if not open_meteo_enabled():
        return {"status": "disabled", "provider": OPEN_METEO_SOURCE}
    lat = _finite_float(latitude, minimum=-90, maximum=90)
    lon = _finite_float(longitude, minimum=-180, maximum=180)
    if lat is None or lon is None:
        return {"status": "invalid_coordinates", "provider": OPEN_METEO_SOURCE}
    key = (round(lat, 2), round(lon, 2))
    now = time.monotonic()
    with _open_meteo_cache_lock:
        cached = _open_meteo_cache.get(key)
        if cached and not force and now - cached["cached_monotonic"] < _OPEN_METEO_CACHE_TTL:
            return {"status": "ok", "provider": OPEN_METEO_SOURCE,
                    "data": dict(cached["data"]), "cache": "hit",
                    "age_seconds": max(0, int(now - cached["cached_monotonic"]))}
    params = urllib.parse.urlencode({
        "latitude": f"{key[0]:.2f}", "longitude": f"{key[1]:.2f}",
        "current": "temperature_2m,precipitation,rain,snowfall,weather_code",
        "timezone": "UTC",
    })
    request = urllib.request.Request(
        f"{OPEN_METEO_API}?{params}",
        headers={"Accept": "application/json", "User-Agent": "LuojiaZhiXing/optional-weather"},
    )
    try:
        with urllib.request.urlopen(request, timeout=_OPEN_METEO_TIMEOUT_S) as response:
            if response.status != 200:
                raise ValueError("unexpected_http_status")
            raw = response.read(_OPEN_METEO_MAX_BYTES + 1)
        if len(raw) > _OPEN_METEO_MAX_BYTES:
            raise ValueError("response_too_large")
        payload = json.loads(raw)
        if not isinstance(payload, dict):
            raise ValueError("invalid_json_shape")
        fetched_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
        record = _open_meteo_record(payload, fetched_at=fetched_at)
        if record is None:
            raise ValueError("invalid_weather_payload")
        with _open_meteo_cache_lock:
            _open_meteo_cache[key] = {"data": record, "cached_monotonic": time.monotonic()}
        return {"status": "ok", "provider": OPEN_METEO_SOURCE,
                "data": record, "cache": "miss", "age_seconds": 0}
    except Exception as error:
        logger.info("Open-Meteo supplemental request unavailable (%s)", type(error).__name__)
        with _open_meteo_cache_lock:
            cached = _open_meteo_cache.get(key)
        if cached:
            age = max(0, int(time.monotonic() - cached["cached_monotonic"]))
            return {"status": "stale", "provider": OPEN_METEO_SOURCE,
                    "data": dict(cached["data"]), "cache": "stale", "age_seconds": age}
        return {"status": "unavailable", "provider": OPEN_METEO_SOURCE,
                "error_code": type(error).__name__}


def _get_web_key() -> str:
    """读取高德 Web 服务 key（优先 AMAP_WEB_KEY，回退 AMAP_KEY）。"""
    key = os.getenv("AMAP_WEB_KEY") or os.getenv("AMAP_KEY", "")
    if key:
        return key.strip()
    # 兜底：从 .env 读取（config 未显式加载 AMAP_WEB_KEY 时）
    try:
        from pathlib import Path
        env_path = Path(__file__).resolve().parent.parent / ".env"
        if env_path.exists():
            for line in env_path.read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if line.startswith("AMAP_WEB_KEY") or line.startswith("AMAP_KEY"):
                    return line.split("=", 1)[1].strip().strip('"').strip("'")
    except Exception:
        pass
    return ""


def fetch_weather_live(force: bool = False) -> Optional[dict]:
    """
    获取武汉实时天气（带缓存）。

    Returns:
        {
            "weather": "晴",
            "temperature": 25.0,
            "humidity": "60",
            "winddirection": "北",
            "windpower": "≤3",
            "reporttime": "2026-09-08 08:00:00",
        }
        失败返回 None。
    """
    with _cache_lock:
        if not force and _cache["data"] is not None:
            if time.time() - _cache["ts"] < _CACHE_TTL:
                return dict(_cache["data"])

    key = _get_web_key()
    if not key:
        logger.warning("未配置高德 Web key，跳过天气获取")
        return None

    params = urllib.parse.urlencode({
        "city": WUHAN_ADCODE,
        "key": key,
        "extensions": "base",  # base=实时天气
    })
    url = f"{WEATHER_API}?{params}"
    try:
        from agents.deadline import limited_timeout
        with urllib.request.urlopen(url, timeout=limited_timeout(8)) as resp:
            data = json.loads(resp.read())
        if data.get("status") != "1":
            logger.warning("天气 API 返回异常: %s", data.get("info"))
            return _cache["data"]
        lives = data.get("lives") or []
        if not lives:
            return _cache["data"]
        live = lives[0]
        result = {
            "weather": live.get("weather", "未知"),
            "temperature": float(live.get("temperature", 0) or 0),
            "humidity": live.get("humidity", ""),
            "winddirection": live.get("winddirection", ""),
            "windpower": live.get("windpower", ""),
            "reporttime": live.get("reporttime", ""),
        }
        with _cache_lock:
            _cache["data"] = result
            _cache["ts"] = time.time()
        return dict(result)
    except Exception as e:
        logger.warning("天气获取失败: %s", e)
        return _cache["data"]


# ====== 天气 → 路况/权重影响 ======

# 湿滑天气关键词（路面湿滑，陡坡台阶危险）
_SLIPPERY_KEYWORDS = ("雨", "雪", "冻", "冰雹", "霰")
# 低能见度关键词
_LOW_VISIBILITY_KEYWORDS = ("雾", "霾")


def classify_weather(weather: Optional[dict]) -> dict:
    """
    将原始天气归类为对路线的影响标志。

    Returns:
        {
            "slippery": bool,      # 路面湿滑（雨雪）→ 陡坡台阶加惩罚
            "low_visibility": bool,# 低能见度（雾霾）
            "hot": bool,           # 高温 → 倾向树荫景观
            "cold": bool,          # 严寒
            "label": str,          # 人类可读影响标签
            "advice": str,         # 给用户的提示语
        }
    """
    if not weather:
        return {"slippery": False, "low_visibility": False, "hot": False,
                "cold": False, "label": "", "advice": ""}

    desc = weather.get("weather", "")
    temp = weather.get("temperature", 0)

    slippery = (any(k in desc for k in _SLIPPERY_KEYWORDS)
                or weather.get("_route_slippery_override") is True)
    low_vis = any(k in desc for k in _LOW_VISIBILITY_KEYWORDS)
    hot = temp >= 35
    cold = temp <= 0

    labels = []
    advice_parts = []
    if slippery:
        labels.append("路面湿滑")
        advice_parts.append(weather.get("_route_weather_advice") or
                            ("天气来源提示有降水风险，已为你尽量避开陡坡和台阶"
                             if weather.get("_route_slippery_override")
                             else "今天有" + desc + "，路面湿滑，已为你尽量避开陡坡和台阶"))
    if hot:
        labels.append("高温")
        advice_parts.append("今天高温 " + str(int(temp)) + "°C，已优先安排树荫较多的景观路，注意防暑")
    if low_vis:
        labels.append("能见度低")
        advice_parts.append("今天有" + desc + "，能见度较低，请注意安全")
    if cold:
        advice_parts.append("今天气温较低，注意保暖")

    return {
        "slippery": slippery,
        "low_visibility": low_vis,
        "hot": hot,
        "cold": cold,
        "label": "、".join(labels),
        "advice": "。".join(advice_parts) + ("。" if advice_parts else ""),
    }


def weather_slope_penalty(weather_info: Optional[dict]) -> dict:
    """
    湿滑天气下，对陡坡/台阶边的额外惩罚 {(slope_level): multiplier}。
    返回按 slope_level 的惩罚系数，由 routing 层应用到对应边。
    """
    if not weather_info:
        return {}
    impact = classify_weather(weather_info)
    if impact["slippery"]:
        # 湿滑：level5（陡坡/台阶）×2.5，level4 ×1.5
        return {5: 2.5, 4: 1.5}
    return {}


def adjust_weights_for_weather(base_weights: dict, weather_info: Optional[dict]) -> dict:
    """
    高温天气提升 scenery 权重（倾向树荫景观路），其余按比例缩放归一化。
    """
    if not weather_info:
        return dict(base_weights)
    impact = classify_weather(weather_info)
    w = dict(base_weights)
    if impact["hot"]:
        # scenery 权重 +0.15，distance -0.1，slope -0.05
        w["scenery"] = w.get("scenery", 0.3) + 0.15
        w["distance"] = max(0.05, w.get("distance", 0.5) - 0.10)
        w["slope"] = max(0.05, w.get("slope", 0.2) - 0.05)
    # 归一化
    total = sum(w.values())
    if total > 0:
        w = {k: v / total for k, v in w.items()}
    return w


def _amap_provider_record(live: dict | None) -> dict:
    if not isinstance(live, dict):
        return {"provider": "高德天气", "status": "unavailable"}
    return {
        "provider": "高德天气",
        "status": "available",
        "data_type": "provider_current_report",
        "observation_time": live.get("reporttime") or None,
        "location_scope": "武汉市级天气服务返回区域",
        "values": {key: live.get(key) for key in (
            "weather", "temperature", "humidity", "winddirection", "windpower",
        )},
        "units": {"temperature": "°C", "humidity": "%"},
        "source_independence_status": "unknown",
    }


def _open_meteo_wet_risk(record: dict | None) -> bool:
    if not isinstance(record, dict) or record.get("status") != "ok":
        return False
    values = record.get("values") or {}
    code = values.get("weather_code")
    hazardous_codes = {
        51, 53, 55, 56, 57, 61, 63, 65, 66, 67,
        71, 73, 75, 77, 80, 81, 82, 85, 86, 95, 96, 99,
    }
    return (code in hazardous_codes
            or any((_finite_float(values.get(key), minimum=0) or 0) > 0
                   for key in ("precipitation", "rain", "snowfall")))


def _open_meteo_model_fresh(record: dict | None, *, now: datetime | None = None) -> bool:
    if not isinstance(record, dict) or not isinstance(record.get("model_valid_time"), str):
        return False
    try:
        valid = datetime.fromisoformat(record["model_valid_time"].replace("Z", "+00:00"))
        if valid.tzinfo is None:
            valid = valid.replace(tzinfo=timezone.utc)
        current = now or datetime.now(timezone.utc)
        age = (current - valid.astimezone(timezone.utc)).total_seconds()
        return -15 * 60 <= age <= 45 * 60
    except ValueError:
        return False


def _open_meteo_description(record: dict) -> str:
    code = (record.get("values") or {}).get("weather_code")
    if code == 0:
        return "晴"
    if code in {1, 2}:
        return "多云"
    if code == 3:
        return "阴"
    if code in {45, 48}:
        return "雾"
    if code in {51, 53, 55, 56, 57, 61, 63, 65, 66, 67, 80, 81, 82}:
        return "雨雪天气"
    if code in {71, 73, 75, 77, 85, 86}:
        return "降雪"
    if code in {95, 96, 99}:
        return "雷暴"
    return "天气模型"


def fetch_weather_snapshot(
    latitude: float = 30.5365,
    longitude: float = 114.3630,
) -> dict | None:
    """Combine provider snapshots without averaging or claiming independence."""
    amap_live = fetch_weather_live()
    open_result = fetch_open_meteo_current(latitude, longitude)
    open_record = open_result.get("data")
    open_usable = (open_result.get("status") == "ok"
                   and _open_meteo_model_fresh(open_record))
    if open_result.get("status") == "ok" and not open_usable:
        open_result = {**open_result, "status": "stale"}
    amap_record = _amap_provider_record(amap_live)
    amap_risk = bool(amap_live and classify_weather(amap_live)["slippery"])
    open_risk = _open_meteo_wet_risk(open_record) if open_usable else False
    amap_freshness = "unknown"
    reporttime = (amap_live or {}).get("reporttime")
    if isinstance(reporttime, str):
        try:
            report = datetime.strptime(reporttime, "%Y-%m-%d %H:%M:%S").replace(
                tzinfo=timezone(timedelta(hours=8)),
            )
            age = (datetime.now(timezone.utc) - report).total_seconds()
            amap_freshness = "fresh" if 0 <= age <= 45 * 60 else "stale"
        except ValueError:
            pass
    if amap_live is None:
        amap_freshness = "unavailable"
    amap_record["freshness"] = amap_freshness
    use_amap = amap_live is not None and amap_freshness != "stale"
    use_open = open_usable
    if not use_amap and not use_open:
        return None
    if use_amap:
        live = dict(amap_live)
    else:
        values = open_record["values"]
        live = {
            "weather": _open_meteo_description(open_record),
            "temperature": values["temperature_2m"],
            "humidity": "", "winddirection": "", "windpower": "",
            "reporttime": open_record["model_valid_time"],
        }
    source_disagreement = bool(use_amap and use_open and amap_risk != open_risk)
    slippery = (amap_risk if use_amap else False) or open_risk
    if slippery:
        live["_route_slippery_override"] = True
        if source_disagreement:
            live["_route_weather_advice"] = (
                "天气来源对降水风险判断不一致；按保守湿滑风险避开陡坡和台阶。"
                "天气模型不代表现场路面观测。"
            )
        elif not amap_risk and open_risk:
            live["_route_weather_advice"] = (
                "Open-Meteo 天气模型提示降水风险，路线已对陡坡和台阶增加代价；"
                "天气模型不代表现场路面观测。"
            )
    impact = classify_weather(live)
    return {
        "live": live,
        "impact": impact,
        "providers": {
            "amap": amap_record,
            "open_meteo": {
                **open_result,
                "data": open_record,
                "source_independence_status": "unknown",
            },
        },
        "route_impact": {
            "slippery_slope_cost_applied": slippery,
            "source_disagreement": source_disagreement,
            "amap_wet_risk": amap_risk if use_amap else None,
            "open_meteo_wet_risk": open_risk if use_open else None,
            "source_independence_status": "unknown",
            "field_truth_verified": False,
            "road_closure_inferred": False,
        },
        "attribution": ([{
            "name": "Open-Meteo",
            "license": "CC BY 4.0",
            "url": OPEN_METEO_ATTRIBUTION_URL,
            "model_valid_time": open_record["model_valid_time"],
        }] if use_open else []),
    }
