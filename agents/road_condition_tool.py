"""Build the agent-facing view of currently effective road conditions."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable


@dataclass(frozen=True)
class RoadConditionToolDependencies:
    list_conditions: Callable[..., list[dict[str, Any]]]
    unavailable_error: type[Exception]
    condition_labels: dict[str, str]


def list_road_conditions(*, dependencies: RoadConditionToolDependencies):
    """Return effective road events with source, direction and review evidence."""
    try:
        conditions = dependencies.list_conditions(strict=True)
    except dependencies.unavailable_error:
        return {
            "error": "road_conditions_unavailable",
            "message": "当前路况数据暂不可用，不能确认是否存在管制信息；请稍后再试。",
        }, None

    public_conditions = []
    for condition in conditions:
        road = (condition.get("edge") or {}).get("road_name", "")
        action = condition.get("action")
        source = condition.get("source") or {}
        source_kind = source.get("kind", "manager_record")
        source_labels = [
            str(label).strip()
            for label in (source.get("source_labels") or [])
            if str(label).strip()
        ]
        if source_labels:
            source_label = "、".join(source_labels)
        elif source_kind == "vision_job":
            source_label = "无人机影像"
        elif source_kind == "manager_photo":
            source_label = "管理人员现场确认"
        elif source_kind == "campus_notice_board":
            source_label = "校内公告栏"
        elif source_kind == "shuttle_notice":
            source_label = "校车运行公告"
        elif source_kind == "clue":
            source_label = "路况线索"
        else:
            source_label = str(source.get("source_label") or "管理台事件记录")
        audit = condition.get("audit") or []
        observation_time = source.get("captured_at") or condition.get("created_at")
        item = {
            "id": condition.get("id"),
            "name": condition.get("name", ""),
            "type_label": dependencies.condition_labels.get(
                condition.get("type"), condition.get("type", ""),
            ),
            "action": action or "legacy_rule",
            "action_label": {
                "notice": "提示", "slowdown": "缓行", "closure": "禁止通行",
            }.get(action, "按原有事件规则"),
            "affected_modes": condition.get("affected_modes") or [],
            "cost_multiplier": condition.get("cost_multiplier"),
            "road_name": road,
            "location": (road + "路段") if road else "",
            "description": (condition.get("description") or "")[:100],
            "observation_time": observation_time,
            "confirmed_time": condition.get("created_at") or next((
                entry.get("at") for entry in reversed(audit)
                if entry.get("action") in {"created", "confirmed"}
            ), None),
            "start_time": condition.get("start_time"),
            "end_time": condition.get("end_time") or None,
            "status": "confirmed_active",
            "source_kind": source_kind,
            "source_label": source_label,
            "confirmation_note": source.get("field_confirmation") or "",
            "route_effect": {
                "action": action or "legacy_rule",
                "affected_modes": condition.get("affected_modes") or [],
                "cost_multiplier": condition.get("cost_multiplier"),
            },
        }
        direction = condition.get("direction", "both")
        item["direction"] = direction
        item["direction_label"] = {
            "both": "双向", "forward": "地图 A → B", "reverse": "地图 B → A",
        }.get(direction, "方向待核实")
        if direction != "both":
            item["route_effect"]["direction"] = direction
        if source_kind == "vision_job":
            item["vision_evidence"] = {
                "job_id": source.get("job_id"),
                "candidate_index": source.get("candidate_index"),
                "candidate_kind": source.get("candidate_kind"),
                "region_id": source.get("region_id"),
                "observation_time": source.get("captured_at"),
                "reviewed_at": source.get("reviewed_at"),
                "reviewed_by": source.get("reviewed_by"),
                "review_note": (source.get("review_note") or "")[:500],
                "evidence_reference": source.get("evidence_reference") or {},
                "road_association": source.get("road_association"),
                "associated_edge": source.get("associated_edge") or {},
                "association_history": (source.get("association_history") or [])[-3:],
                "field_confirmation": (source.get("field_confirmation") or "")[:300],
            }
        if source_kind == "clue":
            item["clue_evidence"] = {
                "clue_ids": list(source.get("clue_ids") or []),
                "primary_clue_id": source.get("primary_clue_id"),
                "source_labels": list(source.get("source_labels") or []),
            }
        public_conditions.append(item)
    return {
        "conditions": public_conditions,
        "count": len(public_conditions),
        "message": "当前没有生效的路况信息" if not public_conditions else "",
    }, None
