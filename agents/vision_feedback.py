"""基于已记录证据生成道路与影像路况反馈。"""

import re
from datetime import datetime, timedelta, timezone

def _vision_condition_summary(result: dict, query: str = "") -> str | None:
    """Describe requested road records from evidence, never model inference."""
    conditions = result.get("conditions") if isinstance(result, dict) else None
    road_query = bool(re.search(
        r"路况|管制|封路|封闭|拥堵|积水|事故|施工|通行|能走|可以走|能不能走|"
        r"能步行|能骑行|能驾车|可以步行|可以骑行|可以驾车|能通过|可以通过|解封|解除管制", query))
    if not road_query:
        # A road may have no matching event at all; do not rely on a recorded
        # road name to recognize a question about its current condition.
        road_query = bool(re.search(
            r"(?:路|街|道|巷|桥|隧道).{0,12}(?:怎么样|如何|情况|能否|可否|能不能|可不可以)",
            query,
        ))
    if not road_query and isinstance(conditions, list):
        road_query = bool(re.search(r"怎么样|如何|情况|能否|可否|能不能|可不可以", query)) and any(
            isinstance(event, dict) and isinstance(event.get("road_name"), str)
            and len(event["road_name"].strip()) >= 2 and event["road_name"].strip() in query
            for event in conditions
        )
    if (conditions == [] and type(result.get("count")) is int and result["count"] == 0
            and road_query):
        return "当前系统没有已生效的路况记录；未覆盖路段的现场通行情况仍需确认。"
    if not isinstance(conditions, list) or not conditions:
        return None
    if not road_query:
        return None
    def requested_event(event):
        if not isinstance(event, dict):
            return False
        if any(isinstance(event.get(key), str) and len(event[key].strip()) >= 2
               and event[key].strip() in query for key in ("road_name", "name", "type_label")):
            return True
        label = str(event.get("type_label") or "")
        return any(term in query and term in label for term in ("积水", "事故", "拥堵", "施工"))

    conditions = sorted(conditions, key=lambda event: not requested_event(event))
    lines = []
    mode_names = {"walk": "步行", "bike": "骑行", "drive": "驾车"}
    for event in conditions[:5]:
        if not isinstance(event, dict):
            lines.append("有一条路况记录格式不完整，详情未知。")
            continue
        name = str(event.get("name") or "未命名事件")[:100]
        location = str(event.get("location") or event.get("road_name") or "位置未记录")[:100]
        status = event.get("status")
        source = event.get("source_kind")
        if status == "confirmed_active":
            action = str(event.get("action_label") or "影响方式未记录")[:30]
            affected = event.get("affected_modes")
            modes = "、".join(mode_names[x] for x in affected if x in mode_names) if isinstance(affected, list) else ""
            event_type = str(event.get("type_label") or "事件类型未记录")[:30]
            detail = f"{name}（{location}，{event_type}）：{action}"
            detail += f"，影响{modes}。" if modes else "，受影响的出行方式未记录。"
            direction = event.get("direction")
            direction_text = ({"forward": "地图 A → B", "reverse": "地图 B → A", "both": "双向"}.get(direction)
                              if isinstance(direction, str) else None)
            if direction_text:
                detail += f"影响方向：{direction_text}。"
            elif "direction" in event:
                detail += "影响方向未核实。"
            elif re.search(r"方向|单向|双向", query):
                detail += "影响方向未记录。"
            end_time = event.get("end_time")
            if isinstance(end_time, (int, float)) and not isinstance(end_time, bool):
                try:
                    rendered_end = datetime.fromtimestamp(end_time, timezone(timedelta(hours=8))).strftime("%Y-%m-%d %H:%M")
                except (ValueError, OverflowError, OSError):
                    rendered_end = "未能识别"
                detail += f"记录结束时间：{rendered_end}。"
            elif isinstance(end_time, str) and end_time.strip():
                try:
                    parsed_end = datetime.fromisoformat(end_time.strip().replace("Z", "+00:00"))
                    if parsed_end.tzinfo is None:
                        rendered_end = parsed_end.strftime("%Y-%m-%d %H:%M") + "（记录未注明时区）"
                    else:
                        rendered_end = parsed_end.astimezone(timezone(timedelta(hours=8))).strftime("%Y-%m-%d %H:%M")
                except ValueError:
                    rendered_end = "未能识别"
                detail += f"记录结束时间：{rendered_end}。"
            elif re.search(r"什么时候|何时|几点|多久|截止|结束时间|解封|解除", query):
                detail += "结束时间未记录。"
        else:
            detail = f"{name}（{location}）：尚不能确认该记录已发布并生效。"
        if source == "vision_job":
            evidence = event.get("vision_evidence")
            evidence = evidence if isinstance(evidence, dict) else {}
            candidate = evidence.get("candidate_index")
            has_review = (type(candidate) is int and candidate >= 0
                          and bool(evidence.get("reviewed_at")) and bool(evidence.get("reviewed_by")))
            if status == "confirmed_active" and has_review:
                detail += "影像候选经管理端复核后发布，是否现场核实未知。"
            elif status == "pending_review":
                detail += "影像候选尚未复核，不能作为已发布路况。"
            else:
                detail += "该记录与影像有关，候选复核或发布情况未记录，无法确认是否经过复核。"
        elif source == "manager_record":
            detail += "来源：管理记录。"
        elif source == "research_simulated":
            detail += "来源：实验模拟事件，不是现场事实。"
        else:
            detail += "来源未记录或无法确认。"
        lines.append(detail)
    if len(conditions) > 5:
        lines.append(f"另有 {len(conditions) - 5} 条记录未展开。")
    if road_query:
        lines.append("未覆盖路段的现场通行情况仍需确认。")
    return "当前路况记录：\n" + "\n".join(lines)
