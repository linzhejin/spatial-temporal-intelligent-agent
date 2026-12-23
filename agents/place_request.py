"""地点请求状态、出行偏好和候选范围辅助逻辑。"""

import re
from copy import deepcopy
from uuid import uuid4

from agents import tools as agent_tools
from agents.preferences import detect_strategy_hint

def _explicit_place_strategy(query: str) -> str | None:
    """Keep only a supported, explicitly requested strategy in task memory."""
    if not re.search(
        r"最短|赶时间|赶课|不绕路|平坦|平路|少爬坡|少走坡|省力|"
        r"绿意优先|绿量|绿化|植被|绿荫|风景优先|景观优先|看风景|风景好|游览|旅游|散步|赏樱|赏花|逛",
        query or "",
    ):
        return None
    strategy = detect_strategy_hint(query)
    return strategy if strategy in {"shortest", "recommended", "scenery", "flat", "greenery"} else None


_PLACE_GOAL_TERMS = re.compile(r"风景优先|景观优先|绿意优先|平坦优先|最短(?:路线|路径|路程)?")
_PLACE_STRATEGY_MENTION = re.compile(
    r"风景优先|景观优先|绿意优先|绿量|绿化|植被|绿荫|平坦优先|最短|看风景|风景好|平坦|平路|少爬坡|少走坡|"
    r"不想爬坡|避坡|省力|赶时间|赶课|不绕路"
)
_PLACE_UNSCOPED_SLOPE = re.compile(r"少爬坡|少走坡|不想爬坡|避坡|避开陡坡")
_PLACE_STEP_CONSTRAINT = re.compile(
    r"(?:不走|避开|不要走|绕开)(?:楼梯|台阶)|(?:可以|允许)(?:走|经过)?(?:楼梯|台阶)|不(?:用|需要)避开(?:楼梯|台阶)"
)
_PLACE_STAGE_SCOPE = re.compile(
    r"第[一二三四五六七八九十\d]+(?:段|程|站)|(?:前|后|上|下|这|该|当)(?:一)?(?:段|程)|(?:前|后)半(?:段|程)"
)


def _place_goal_clauses(query: str, saved: dict | None) -> list[str]:
    """Separate a known candidate choice from additional request clauses."""
    clauses = [re.sub(r"\s+", "", part) for part in re.split(r"[，,。；;！!？?]", str(query or ""))]
    names = []
    if isinstance(saved, dict) and saved.get("candidate_poi_ids"):
        names.extend(
            value for candidate in saved.get("candidate_places") or []
            if isinstance(candidate, dict) and candidate.get("poi_id") in saved["candidate_poi_ids"]
            for value in [candidate.get("name"), *(candidate.get("aliases") or [])]
            if isinstance(value, str) and value
        )
        try:
            for poi in agent_tools.load_pois():
                if poi.get("id") in saved["candidate_poi_ids"]:
                    names.extend(value for value in [poi.get("name"), *(poi.get("aliases") or [])]
                                 if isinstance(value, str) and value)
        except Exception:
            names = []

    def is_selection(clause):
        if re.fullmatch(r"(?:就去|去|就选|选择|选|到)(?:这里|这个|那个|这个地点|那个地点|这家|那家)(?:吧|就好|就行)?", clause):
            return True
        return any(re.fullmatch(r"(?:就去|去|就选|选择|选|到)" + re.escape(re.sub(r"\s+", "", name))
                                + r"(?:吧|就好|就行)?", clause) for name in names)

    return [clause for clause in clauses if clause and not is_selection(clause)]


def _has_unhandled_place_goal_clause(clauses: list[str]) -> bool:
    unscoped = re.compile(
        r"风景优先|景观优先|绿意优先|绿量|绿化|植被|绿荫|平坦优先|最短(?:路线|路径|路程)?|看风景|风景好|平坦|平路|"
        r"少爬坡|少走坡|不想爬坡|避坡|省力|赶时间|赶课|不绕路"
    )
    constraint = re.compile(
        r"(?:不走|避开|不要走|绕开)(?:楼梯|台阶)|(?:可以|允许)(?:走|经过)?(?:楼梯|台阶)"
    )
    return any(not (_explicit_global_place_strategy(clause) or unscoped.fullmatch(clause)
                    or constraint.fullmatch(clause)) for clause in clauses)


def _explicit_global_place_strategy(query: str) -> str | None:
    """Accept an unambiguous standalone goal clause for the whole trip."""
    text = str(query or "")
    if _PLACE_STAGE_SCOPE.search(text):
        return None
    goals = []
    for clause in re.split(r"[，,。；;！!？?]", text):
        compact = re.sub(r"\s+", "", clause)
        if not _PLACE_GOAL_TERMS.search(compact):
            if _PLACE_STRATEGY_MENTION.search(compact):
                return None
            continue
        match = re.fullmatch(
            r"(?:全程|整程|整个行程)(?:的)?(?:路线|路径|策略)?(?:改成|改为|换成|换为|"
            r"采用|使用|选择|按|走)?(风景优先|景观优先|绿意优先|平坦优先|最短(?:路线|路径|路程)?)"
            r"(?:路线|路径|策略)?(?:吧|就好|就行|即可)?", compact,
        )
        if not match:
            return None
        goal = match.group(1)
        goals.append("scenery" if goal in {"风景优先", "景观优先"}
                     else "greenery" if goal == "绿意优先"
                     else "flat" if goal == "平坦优先" else "shortest")
    return goals[0] if len(goals) == 1 else None


def _has_stage_scoped_place_goal(text: str) -> bool:
    text = str(text or "")
    if not _PLACE_STRATEGY_MENTION.search(text):
        return False
    return bool(_PLACE_STAGE_SCOPE.search(text) or re.search(
        r"(?:先|然后|接着|随后|再|最后)[^，,。；;]{0,40}"
        r"(?:风景优先|景观优先|绿意优先|绿量|绿化|植被|绿荫|平坦优先|最短|看风景|风景好|平坦|平路|少爬坡|少走坡|"
        r"不想爬坡|避坡|省力|赶时间|赶课|不绕路)", text,
    ) or re.search(
        r"(?:风景优先|景观优先|绿意优先|绿量|绿化|植被|绿荫|平坦优先|最短|看风景|风景好|平坦|平路|少爬坡|少走坡|"
        r"不想爬坡|避坡|省力|赶时间|赶课|不绕路)[^，,。；;]{0,40}(?:然后|接着|随后|再|最后)", text,
    ))


def _place_has_scoped_goal(saved: dict) -> bool:
    if _has_stage_scoped_place_goal(saved.get("root_query") or ""):
        return True
    return any(isinstance(item, dict) and _PLACE_STRATEGY_MENTION.search(str(item.get("query") or ""))
               for item in saved.get("follow_up_requests") or [])


def _requested_recommendation_limit(query: str, *, catalog: bool, default: int = 4) -> int:
    """Honor a small explicit shortlist size without truncating the search pool."""
    match = re.search(
        r"(?:推荐|介绍|列出|给我|找|选)[^，,。；;！？?!]{0,12}?"
        r"([1-5一二三四五两])\s*(?:个|家|处|座)",
        query or "",
    )
    if match:
        return {"一": 1, "二": 2, "两": 2, "三": 3, "四": 4, "五": 5}.get(
            match.group(1), int(match.group(1)) if match.group(1).isdigit() else 4,
        )
    return 20 if catalog else default


def _place_candidate_limit(query: str, activities: list[str], *, catalog: bool) -> int:
    """Make a broader food shortlist available while honoring explicit counts."""
    food = {"meal", "canteen_meal", "restaurant_meal", "fast_food"}
    default = 20 if food.intersection(activities or []) else 4
    return _requested_recommendation_limit(query, catalog=catalog, default=default)


def _place_candidate_radius_m(query: str, subcategories: list[str] | None) -> int:
    """Use a 1 km nearby default and honor an explicit nearby radius."""
    food = {"canteen", "restaurant", "fastfood", "coffee", "tea_drink"}
    if not food.intersection(subcategories or []):
        return 10000
    match = re.search(r"(?<!\d)(\d+(?:\.\d+)?)\s*(公里|千米|km|米|m)(?![a-z])", str(query or ""), re.I)
    if match:
        amount = float(match.group(1))
        radius = amount * (1000 if match.group(2).lower() in {"公里", "千米", "km"} else 1)
        return max(100, min(round(radius), 10000))
    return 1000


def _candidate_snapshot_rows(candidates: list[dict] | None) -> list[dict]:
    """Persist only the current selectable snapshot needed for text choice and refresh checks."""
    rows = []
    for candidate in (candidates or [])[:20]:
        if not isinstance(candidate, dict) or not candidate.get("poi_id"):
            continue
        aliases = candidate.get("aliases") if isinstance(candidate.get("aliases"), list) else []
        row = {
            "poi_id": str(candidate["poi_id"]),
            "name": str(candidate.get("name") or "")[:200],
            "aliases": [str(value)[:200] for value in aliases[:8] if isinstance(value, str)],
            "subcategory": str(candidate.get("subcategory") or "")[:50],
            "source": str(candidate.get("source") or "campus_catalog")[:40],
            "observed_at": candidate.get("observed_at"),
        }
        if candidate.get("lat") is not None and candidate.get("lng") is not None:
            row["coordinates"] = {"lng": candidate.get("lng"), "lat": candidate.get("lat")}
            row["coordinate_system"] = candidate.get("coordinate_system") or "GCJ-02"
        rows.append(row)
    return rows


def _place_request_state(query: str, *, activities=None, subcategories=None,
                         pending_slot=None, start=None, constraints=None,
                         previous=None, candidate_poi_ids=None, selected_poi_id=None,
                         candidate_places=None, candidate_pool=None,
                         follow_up_requests=None, search_anchor=None,
                         mode="walk") -> dict:
    previous = previous if isinstance(previous, dict) else {}
    strategy = previous.get("strategy") or _explicit_place_strategy(query)
    completed_legs = previous.get("completed_legs") or []
    first_leg = completed_legs[0] if completed_legs and isinstance(completed_legs[0], dict) else {}
    first_state = first_leg.get("route_state") if isinstance(first_leg.get("route_state"), dict) else {}
    return {
        "request_id": previous.get("request_id") or uuid4().hex,
        "original_query": previous.get("original_query") or query,
        "root_query": (previous.get("root_query") or first_state.get("original_query")
                       or previous.get("original_query") or query),
        "activities": list(activities if activities is not None else previous.get("activities") or []),
        "subcategories": list(subcategories if subcategories is not None else previous.get("subcategories") or []),
        "follow_up_requests": list(follow_up_requests if follow_up_requests is not None
                                   else previous.get("follow_up_requests") or []),
        "completed_legs": list(previous.get("completed_legs") or []),
        "pending_slot": pending_slot,
        "start": start if start is not None else previous.get("start"),
        "search_anchor": search_anchor if search_anchor is not None else previous.get("search_anchor"),
        "selected_poi_id": (selected_poi_id if selected_poi_id is not None
                             else previous.get("selected_poi_id")),
        "candidate_poi_ids": list(candidate_poi_ids if candidate_poi_ids is not None
                                   else previous.get("candidate_poi_ids") or []),
        "candidate_places": deepcopy(candidate_places if candidate_places is not None
                                      else previous.get("candidate_places") or []),
        "candidate_pool": deepcopy(candidate_pool if candidate_pool is not None
                                    else previous.get("candidate_pool") or []),
        "unresolved_revision": previous.get("unresolved_revision"),
        "unresolved_route_requirements": previous.get("unresolved_route_requirements"),
        "result_dependencies": deepcopy(previous.get("result_dependencies")),
        "mode": previous.get("mode") or mode,
        "strategy": strategy,
        "confirmed_strategy_override": previous.get("confirmed_strategy_override"),
        "constraints": constraints if constraints is not None else previous.get("constraints") or {},
    }


def _ordered_candidate_tail(query: str) -> tuple[str, str] | None:
    """Only explicit subsequent travel is a new route; a catalog query is not."""
    match = re.search(r"(?:然后|接着|随后|之后|最后|再)\s*(?:(?:请|帮我|带我|我)\s*)?"
                      r"(?P<mode>步行|走路|骑行|骑车|驾车|开车)?\s*"
                      r"(?:去|前往|到|导航到)(?P<tail>[^。！？!?]+)", str(query or ""))
    if not match:
        return None
    return str(query)[:match.start()].strip(" ，,；;"), match.group("tail").strip(" ，,；;")


def _ordered_spatial_reference_unverified(query: str) -> bool:
    """A later place relative to another POI needs evidence we do not yet have."""
    stages = re.split(r"(?:然后|接着|随后|之后|最后|再去|再)", str(query or ""))
    for stage in stages[1:]:
        text = re.sub(r"^(?:步行|走路|骑行|骑车|驾车|开车)?\s*"
                      r"(?:去|到|前往|导航到)\s*", "", stage.strip(" ，,；;"))
        if re.match(r"^.{2,30}?(?:旁边|附近|周边|边上|旁)(?:的)?[^，,。；;]+", text):
            return True
    return False
