from __future__ import annotations

from agents.road_condition_tool import (
    RoadConditionToolDependencies,
    list_road_conditions,
)


class _Unavailable(Exception):
    pass


def _run(conditions):
    return list_road_conditions(
        dependencies=RoadConditionToolDependencies(
            list_conditions=lambda *, strict: conditions,
            unavailable_error=_Unavailable,
            condition_labels={"construction": "施工"},
        ),
    )


def test_list_road_conditions_preserves_public_fields_and_vision_evidence():
    event = {
        "id": "event-1",
        "name": "施工缓行",
        "type": "construction",
        "action": "slowdown",
        "affected_modes": ["walk"],
        "cost_multiplier": 1.5,
        "edge": {"road_name": "自强大道"},
        "direction": "forward",
        "created_at": "2026-12-21T08:00:00Z",
        "source": {
            "kind": "vision_job",
            "captured_at": "2026-12-21T07:55:00Z",
            "job_id": "job-1",
            "reviewed_by": "reviewer",
            "review_note": "现场核验",
            "evidence_reference": {"image": "evidence-1"},
            "association_history": [1, 2, 3, 4],
        },
        "audit": [{"action": "confirmed", "at": "2026-12-21T08:00:00Z"}],
    }

    result, error = _run([event])

    assert error is None
    assert result["count"] == 1
    assert result["message"] == ""
    condition = result["conditions"][0]
    assert condition["type_label"] == "施工"
    assert condition["source_label"] == "无人机影像"
    assert condition["direction_label"] == "地图 A → B"
    assert condition["route_effect"]["direction"] == "forward"
    assert condition["vision_evidence"]["evidence_reference"] == {"image": "evidence-1"}
    assert condition["vision_evidence"]["association_history"] == [2, 3, 4]


def test_list_road_conditions_preserves_clue_evidence_and_empty_message():
    event = {
        "source": {
            "kind": "clue",
            "clue_ids": ["clue-1", "clue-2"],
            "primary_clue_id": "clue-1",
            "source_labels": ["同学反馈", "值班记录"],
        },
    }

    result, error = _run([event])

    assert error is None
    assert result["conditions"][0]["source_label"] == "同学反馈、值班记录"
    assert result["conditions"][0]["clue_evidence"] == {
        "clue_ids": ["clue-1", "clue-2"],
        "primary_clue_id": "clue-1",
        "source_labels": ["同学反馈", "值班记录"],
    }

    empty, empty_error = _run([])
    assert empty_error is None
    assert empty == {
        "conditions": [],
        "count": 0,
        "message": "当前没有生效的路况信息",
    }


def test_list_road_conditions_returns_existing_unavailable_contract():
    def unavailable(*, strict):
        raise _Unavailable

    result, error = list_road_conditions(
        dependencies=RoadConditionToolDependencies(
            list_conditions=unavailable,
            unavailable_error=_Unavailable,
            condition_labels={},
        ),
    )

    assert error is None
    assert result == {
        "error": "road_conditions_unavailable",
        "message": "当前路况数据暂不可用，不能确认是否存在管制信息；请稍后再试。",
    }
