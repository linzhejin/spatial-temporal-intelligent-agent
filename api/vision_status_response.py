"""Build the administrator-facing vision readiness response."""

from __future__ import annotations

import config


def build_vision_status_payload(
    *,
    inference_ready: bool,
    weights_ready: bool,
    dependencies_ready: bool,
    worker_ready: bool,
    worker_capabilities: dict,
    flood_assistance_ready: bool,
    calibration: dict,
    accident_recognition_supported: bool,
    flood_segmentation_supported: bool,
    accident_status: str,
    flood_status: str,
) -> dict:
    """Assemble readiness inputs into the stable manager API response shape."""
    return {
        "upload_enabled": inference_ready,
        "inference_ready": inference_ready,
        "weights_ready": weights_ready,
        "dependencies_ready": dependencies_ready,
        "worker_ready": worker_ready,
        "max_media_bytes": config.VISION_MAX_MEDIA_BYTES,
        "max_image_bytes": config.VISION_MAX_MEDIA_BYTES,
        "max_video_bytes": config.VISION_MAX_VIDEO_BYTES,
        "upload_chunk_bytes": config.VISION_CHUNK_BYTES,
        "auto_localization": {
            "mode": getattr(config, "VISION_AUTO_LOCALIZATION", "off"),
            "calibration": calibration,
        },
        "trial": {
            "enabled": bool((inference_ready and worker_capabilities.get("trial_traffic_supported") is True)
                or (config.VISION_TRIAL_ENABLED and inference_ready and (
                worker_capabilities.get("trial_accident_supported") is True
                or worker_capabilities.get("trial_flood_supported") is True))
                or flood_assistance_ready),
            "traffic": bool(inference_ready and worker_capabilities.get("trial_traffic_supported") is True),
            "accident": worker_capabilities.get("trial_accident_supported") is True,
            "accident_media": worker_capabilities.get("trial_accident_media", "frame"),
            "flood": worker_capabilities.get("trial_flood_supported") is True,
            "automatic_flood": worker_capabilities.get("trial_flood_automatic_supported") is True,
            "max_frame_pixels": config.VISION_TRIAL_MAX_FRAME_PIXELS,
            "max_video_seconds": config.VISION_TRIAL_MAX_VIDEO_SECONDS,
        },
        "flood_assistance": {
            "enabled": bool(
                config.VISION_FLOOD_ENABLED
                and config.VISION_FLOOD_RELEASE_MODE == "assisted_review"
            ),
            "ready": flood_assistance_ready,
            "mode": "assisted_review" if flood_assistance_ready else "disabled",
            "supported_media": ["image"],
            "automatic_flood": worker_capabilities.get("flood_assistance_automatic_supported") is True,
            "field_validated": False,
            "model_id": worker_capabilities.get("flood_assistance_model_id"),
            "model_version": worker_capabilities.get("flood_assistance_model_version"),
            "model_sha256": worker_capabilities.get("flood_assistance_model_sha256"),
            "probability_threshold": config.VISION_FLOOD_PROBABILITY_THRESHOLD,
            "area_threshold": config.VISION_FLOOD_MIN_AREA_RATIO,
        },
        "capabilities": {
            "aerial_vehicle_detection": inference_ready,
            "congestion_candidate_review": inference_ready,
            "pedestrian_region_counts": inference_ready,
            "accident_recognition_supported": accident_recognition_supported,
            "flood_segmentation_supported": flood_segmentation_supported,
            "automatic_routing_updates": False,
        },
        "optional_model_status": {"accident": accident_status, "flood": flood_status},
        "notice": (
            "车辆与行人检测、积水辅助识别可用。"
            if inference_ready and flood_assistance_ready else
            "积水辅助识别可用。"
            if flood_assistance_ready else
            "车辆与行人检测可用。"
            if inference_ready else
            "视觉分析暂不可用。"
        ),
    }
