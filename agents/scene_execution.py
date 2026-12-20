"""Compile reviewed scene clues into explicitly hypothetical route branches.

Pending evidence never becomes a road event. This module can only turn a
carefully selected clue bundle into open/closed/unknown route alternatives for
the existing human-observation policy.
"""
from __future__ import annotations

from copy import deepcopy


class SceneExecutionInputError(ValueError):
    """A pending evidence bundle is too ambiguous for conditional routing."""


def _corridor_signature(candidate: dict) -> frozenset[tuple[int, int, int]]:
    raw = candidate.get("edges")
    if not isinstance(raw, list) or not raw:
        raw = [[candidate.get("u"), candidate.get("v"), candidate.get("key", 0)]]
    signature = set()
    try:
        for item in raw:
            if not isinstance(item, (list, tuple)) or len(item) != 3:
                raise ValueError
            u, v, key = map(int, item)
            signature.add((min(u, v), max(u, v), key))
    except (TypeError, ValueError):
        raise SceneExecutionInputError("待核实线索的道路边链无效，无法安全生成备选路线。") from None
    if not signature:
        raise SceneExecutionInputError("待核实线索没有可用于路线计算的道路边。")
    return frozenset(signature)


def build_pending_clue_scenarios(
    base_args: dict,
    clues: list[dict],
    *,
    route_graph,
    mode: str,
    now_epoch: float | None = None,
    deadline_epoch: float | None = None,
) -> dict:
    """Build three route branches from a non-conflicting, uniquely bound clue set.

    The open branch leaves the clue's candidate road available. The closed and
    unknown branches exclude its full directed road corridor. The unknown
    branch is the mandatory fallback. No branch is treated as observed fact.
    """
    from spatial import road_clues
    from spatial.road_conditions import resolve_condition_effects

    if not isinstance(base_args, dict):
        raise SceneExecutionInputError("缺少本次路线参数，无法生成条件路线。")
    if mode not in road_clues.TRAVEL_MODES:
        raise SceneExecutionInputError("出行方式无效，无法生成条件路线。")
    if not isinstance(clues, list) or not clues or len(clues) > 5:
        raise SceneExecutionInputError("请选择一至五条待核实线索生成条件路线。")
    if any(not isinstance(clue, dict) for clue in clues):
        raise SceneExecutionInputError("线索记录无效，无法生成条件路线。")
    if any(clue.get("status") not in {"pending", "reviewing"} for clue in clues):
        raise SceneExecutionInputError("条件路线只能引用仍待核实的线索。")

    conflicts = road_clues._merge_conflicting_fields(clues)
    if conflicts:
        raise SceneExecutionInputError(
            "多来源线索存在冲突或范围差异（" + "、".join(conflicts) + "），请先复核。"
        )
    event_types = {
        (clue.get("draft") or {}).get("event_type")
        for clue in clues if (clue.get("draft") or {}).get("event_type")
    }
    if len(event_types) != 1:
        raise SceneExecutionInputError("线索中的事件类型不一致或缺失，无法自动生成条件路线。")

    actions = {
        (clue.get("draft") or {}).get("action")
        for clue in clues if (clue.get("draft") or {}).get("action")
    }
    if actions != {"closure"}:
        raise SceneExecutionInputError("只有明确指向道路封闭的线索可以生成开放/封闭备选。")

    mode_values = [
        tuple(sorted((clue.get("draft") or {}).get("affected_modes") or []))
        for clue in clues
        if (clue.get("draft") or {}).get("affected_modes")
    ]
    if not mode_values:
        raise SceneExecutionInputError("线索未明确受影响的出行方式，请先复核。")
    affected_modes = list(mode_values[0])
    if mode not in affected_modes:
        raise SceneExecutionInputError("线索所列受影响方式不包含当前出行方式。")

    directions = [
        (clue.get("draft") or {}).get("direction")
        for clue in clues if (clue.get("draft") or {}).get("direction")
    ]
    if not directions:
        raise SceneExecutionInputError("线索未明确道路方向，不能假设双向封闭，请先复核。")
    direction = directions[0]
    if direction not in road_clues.DIRECTIONS:
        raise SceneExecutionInputError("线索道路方向无效，请先复核。")

    if now_epoch is not None:
        try:
            window_start, window_end = road_clues._merge_window(clues)
        except ValueError as error:
            raise SceneExecutionInputError(str(error)) from None
        if window_start is not None and window_start > now_epoch:
            raise SceneExecutionInputError("线索有效时间尚未开始，不能作为当前行程的待查道路。")
        if window_end is not None and window_end <= now_epoch:
            raise SceneExecutionInputError("线索有效时间已结束，不能作为当前行程的待查道路。")
        if (window_end is not None and deadline_epoch is not None
                and window_end <= deadline_epoch):
            raise SceneExecutionInputError(
                "线索有效期未覆盖到达截止时间，当前条件路线无法保证时间范围一致。"
            )

    candidate_maps = []
    for clue in clues:
        candidates = clue.get("edge_candidates")
        if not isinstance(candidates, list) or not candidates:
            raise SceneExecutionInputError("至少一条线索没有绑定候选道路，请先确认道路。")
        by_identity = {}
        for candidate in candidates:
            if not isinstance(candidate, dict):
                continue
            try:
                identity = road_clues._edge_identity(candidate)
                signature = _corridor_signature(candidate)
            except (KeyError, TypeError, ValueError):
                continue
            by_identity[identity] = (candidate, signature)
        candidate_maps.append(by_identity)

    common_identities = set(candidate_maps[0])
    for candidate_map in candidate_maps[1:]:
        common_identities.intersection_update(candidate_map)
    if len(common_identities) != 1:
        raise SceneExecutionInputError(
            "多来源线索必须共同指向唯一候选道路；当前道路匹配不唯一，请先人工确认。"
        )
    identity = next(iter(common_identities))
    candidate, corridor_signature = candidate_maps[0][identity]
    if any(candidate_map[identity][1] != corridor_signature for candidate_map in candidate_maps[1:]):
        raise SceneExecutionInputError("多来源线索的道路范围不一致，请先复核道路边界。")

    edge = deepcopy(candidate)
    edge["snap"] = {
        "lng": edge.get("snap_lng_gcj"),
        "lat": edge.get("snap_lat_gcj"),
    }
    condition = {
        "type": next(iter(event_types)),
        "action": "closure",
        "affected_modes": affected_modes,
        "direction": direction,
        "start_time": 0,
        "end_time": 0,
        "edge": edge,
    }
    try:
        _penalties, closed_edges, _count = resolve_condition_effects(
            route_graph, [condition], mode, strict=True,
        )
    except Exception as error:
        raise SceneExecutionInputError(
            "候选道路无法在当前路网中可靠定位，请先复核道路绑定。"
        ) from error
    if not closed_edges:
        raise SceneExecutionInputError("当前路网中没有可排除的候选道路边。")
    excluded = [list(edge_id) for edge_id in sorted(closed_edges)]

    source_ids = [str(clue.get("clue_id")) for clue in clues]
    source_labels = sorted({
        str(clue.get("source_label") or clue.get("kind") or "未知来源")
        for clue in clues
    })
    road_name = str(candidate.get("road_name") or "该候选道路").strip()
    return {
        "decision_question": f"到达{road_name}前，现场是否已确认可以通行？",
        "decision_scenarios": [
            {
                "label": "现场确认可以通行",
                "observation_outcome": "verified_open",
                "overrides": {"constraints": {"excluded_edge_ids": []}},
            },
            {
                "label": "现场确认需要绕行",
                "observation_outcome": "verified_closed",
                "overrides": {"constraints": {"excluded_edge_ids": excluded}},
            },
            {
                "label": "仍未确认（保底路线）",
                "observation_outcome": "unknown",
                "overrides": {"constraints": {"excluded_edge_ids": excluded}},
            },
        ],
        "source_clue_ids": source_ids,
        "source_labels": source_labels,
        "road_name": road_name,
        "candidate_edge_ids": excluded,
        "evidence_status": "unverified_hypothesis",
        "route_effect": "这些线索仅用于生成条件备选，不作为已核实路况；未确认时使用保底路线。",
    }
