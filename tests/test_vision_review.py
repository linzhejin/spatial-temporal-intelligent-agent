from api.vision_review import build_review_evidence, valid_review_only_candidate


def test_review_evidence_keeps_allowed_fields_and_ignores_malformed_values():
    candidate = {
        "kind": "possible_construction",
        "review_required": True,
        "auto_publish": False,
        "confidence": 0.75,
        "reason": "现场需要人工确认",
        "media_path": "private/file.jpg",
        "evidence": {
            "segments": [
                {"start_seconds": 1, "end_seconds": 2},
                {"start_seconds": 10**1000, "end_seconds": 20},
            ],
            "summary": {
                "peak_vehicle_count": 4,
                "private_worker_state": "omit",
                "region_polygon": [[0.1, 0.2], [0.8, 0.2], [0.8, 0.9], [0.1, 0.9]],
            },
        },
        "road_association": {
            "status": "matched",
            "score_margin": 10**1000,
            "ranked_edges": {"malformed": True},
        },
    }

    evidence = build_review_evidence(
        candidate,
        2,
        onsite_notice_ocr={"status": [], "line_count": 1},
        field_notice_extraction={"status": "draft_ready", "fields": ["unknown"]},
    )

    assert evidence["candidate_index"] == 2
    assert evidence["candidate_kind"] == "possible_construction"
    assert evidence["segments"] == [{"start_seconds": 1.0, "end_seconds": 2.0}]
    assert evidence["summary"] == {"peak_vehicle_count": 4}
    assert evidence["region_polygon"] == [
        [0.1, 0.2], [0.8, 0.2], [0.8, 0.9], [0.1, 0.9],
    ]
    assert evidence["model_score"] == 0.75
    assert evidence["road_association"]["ranked_edges"] == []
    assert "score_margin" not in evidence["road_association"]
    assert "onsite_notice_ocr" not in evidence
    assert "field_notice_extraction" not in evidence
    assert "media_path" not in evidence


def test_review_only_candidate_requires_explicit_manual_review():
    base = {"kind": "possible_congestion", "auto_publish": False}
    assert valid_review_only_candidate({**base, "review_required": True})
    assert not valid_review_only_candidate({**base, "review_required": False})
    assert not valid_review_only_candidate({**base, "review_required": True, "auto_publish": True})
    assert not valid_review_only_candidate({"kind": [], "review_required": True, "auto_publish": False})
