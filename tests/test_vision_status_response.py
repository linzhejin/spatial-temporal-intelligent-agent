"""Response-shape tests for the manager vision readiness endpoint."""

from __future__ import annotations

from api.vision_status_response import build_vision_status_payload


def test_build_vision_status_payload_preserves_readiness_and_capability_fields():
    payload = build_vision_status_payload(
        inference_ready=True,
        weights_ready=True,
        dependencies_ready=True,
        worker_ready=True,
        worker_capabilities={
            "trial_traffic_supported": True,
            "trial_accident_supported": False,
            "trial_flood_supported": True,
            "trial_accident_media": "frame",
            "trial_flood_automatic_supported": True,
            "flood_assistance_automatic_supported": False,
            "flood_assistance_model_id": "flood-assistance",
            "flood_assistance_model_version": "v1",
            "flood_assistance_model_sha256": "abc123",
        },
        flood_assistance_ready=True,
        calibration={"mode": "off"},
        accident_recognition_supported=False,
        flood_segmentation_supported=True,
        accident_status="disabled",
        flood_status="ready",
    )

    assert payload["upload_enabled"] is True
    assert payload["auto_localization"]["calibration"] == {"mode": "off"}
    assert payload["trial"]["enabled"] is True
    assert payload["trial"]["traffic"] is True
    assert payload["trial"]["flood"] is True
    assert payload["trial"]["automatic_flood"] is True
    assert payload["flood_assistance"]["mode"] == "assisted_review"
    assert payload["flood_assistance"]["model_id"] == "flood-assistance"
    assert payload["capabilities"]["accident_recognition_supported"] is False
    assert payload["capabilities"]["flood_segmentation_supported"] is True
    assert payload["optional_model_status"] == {"accident": "disabled", "flood": "ready"}
    assert payload["notice"] == "车辆与行人检测、积水辅助识别可用。"


def test_build_vision_status_payload_reports_unavailable_notice_without_readiness():
    payload = build_vision_status_payload(
        inference_ready=False,
        weights_ready=False,
        dependencies_ready=False,
        worker_ready=False,
        worker_capabilities={},
        flood_assistance_ready=False,
        calibration={},
        accident_recognition_supported=False,
        flood_segmentation_supported=False,
        accident_status="disabled",
        flood_status="disabled",
    )

    assert payload["trial"]["enabled"] is False
    assert payload["flood_assistance"]["mode"] == "disabled"
    assert payload["notice"] == "视觉分析暂不可用。"
