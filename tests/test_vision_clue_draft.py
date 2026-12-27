from __future__ import annotations

from types import SimpleNamespace

from api import vision_clue_draft


def _construction_job(media_path="notice.jpg"):
    return {
        "purpose": "operational",
        "media_kind": "image",
        "media_path": media_path,
        "result": {},
    }


def test_non_construction_candidate_does_not_read_notice_ocr(monkeypatch, tmp_path):
    monkeypatch.setattr(
        vision_clue_draft.notice_ocr,
        "recognize_notice_file",
        lambda _path: (_ for _ in ()).throw(AssertionError("OCR must not run")),
    )

    result = vision_clue_draft.build_vision_clue_draft(
        _construction_job(),
        {"kind": "possible_flooding", "reason": "路面疑似积水"},
        [{"road_name": "自强大道"}],
        stale=False,
        upload_root=tmp_path,
        max_raw_text_chars=2000,
    )

    assert result.summary == "疑似积水：自强大道"
    assert result.draft["event_type"] == "flooding"
    assert result.onsite_ocr == {"status": "not_applicable", "line_count": 0}
    assert result.source_tags == ["vision", "human_review_required"]


def test_invalid_media_path_is_not_opened_for_onsite_ocr(monkeypatch, tmp_path):
    monkeypatch.setattr(
        vision_clue_draft.notice_ocr,
        "recognize_notice_file",
        lambda _path: (_ for _ in ()).throw(AssertionError("unsafe path was opened")),
    )

    result = vision_clue_draft.build_vision_clue_draft(
        _construction_job("../notice.jpg"),
        {"kind": "possible_construction", "reason": "疑似施工"},
        [{"road_name": ""}],
        stale=False,
        upload_root=tmp_path,
        max_raw_text_chars=2000,
    )

    assert result.summary == "疑似施工物体，待人工核对道路"
    assert result.onsite_ocr == {"status": "unavailable", "line_count": 0}
    assert "onsite_ocr_unavailable" in result.source_tags


def test_recent_construction_image_ocr_enriches_human_review_draft(monkeypatch, tmp_path):
    image = tmp_path / "notice.jpg"
    image.write_bytes(b"test image")
    monkeypatch.setattr(
        vision_clue_draft.notice_ocr,
        "recognize_notice_file",
        lambda _path: SimpleNamespace(text=" 自强大道施工，请绕行 ", lines=("line one",)),
    )
    monkeypatch.setattr(vision_clue_draft.road_clues, "extract_notice_draft", lambda _text: {
        "draft": {
            "event_type": "construction",
            "road_hint": "自强大道",
            "road_segments": [{
                "road_hint": "自强大道（南门路口—图书馆路口）",
                "start_location_hint": "南门路口",
                "end_location_hint": "图书馆路口",
            }],
            "evidence": ["请绕行"],
        },
    })

    result = vision_clue_draft.build_vision_clue_draft(
        _construction_job(),
        {"kind": "possible_construction", "reason": "疑似施工物体，待核对"},
        [{"road_name": "自强大道"}],
        stale=False,
        upload_root=tmp_path,
        max_raw_text_chars=2000,
    )

    assert result.onsite_text == "自强大道施工，请绕行"
    assert result.onsite_ocr == {"status": "recognized", "line_count": 1}
    assert result.field_extraction == {
        "status": "draft_ready",
        "fields": ["event_type", "road_hint", "road_segments", "evidence"],
    }
    assert result.draft["road_hint"] == "自强大道"
    assert result.draft["road_segments"][0]["start_location_hint"] == "南门路口"
    assert result.draft["road_segments"][0]["end_location_hint"] == "图书馆路口"
    assert result.draft["source_excerpt"] == "自强大道施工，请绕行"
    assert "onsite_notice_fields_drafted" in result.source_tags
