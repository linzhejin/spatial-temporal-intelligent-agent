"""Resolve and validate a reviewed vision job used as a road condition source."""
from __future__ import annotations

import math
import uuid
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Callable


class VisionConditionSourceError(ValueError):
    """A client-facing rejection while linking a vision job to a road event."""

    def __init__(self, code: str, message: str, status: int):
        super().__init__(message)
        self.code = code
        self.status = status


class VisionConditionSourceStorageUnavailable(RuntimeError):
    """The vision-job store could not be read while checking event provenance."""


@dataclass(frozen=True)
class VisionConditionSourceDependencies:
    load_job: Callable[[str], dict[str, Any] | None]
    valid_review_only_candidate: Callable[[Any], bool]
    iso_review_time: Callable[[Any], str | None]
    review_evidence: Callable[[dict[str, Any], int], dict[str, Any]]
    worker_capabilities: Callable[[], dict[str, Any]]
    flood_assistance_ready: Callable[[dict[str, Any]], bool]
    file_sha256: Callable[[str], str]
    flood_model_path: str
    flood_model_revision: str
    max_event_age_seconds: int
    now: Callable[[], float]


@dataclass(frozen=True)
class VisionConditionSource:
    job_id: str | None = None
    source: dict[str, Any] | None = None
    assisted_flood_source: bool = False


def _reject(code: str, message: str, status: int) -> None:
    raise VisionConditionSourceError(code, message, status)


def resolve_vision_condition_source(
    body: dict[str, Any],
    condition_type: str,
    dependencies: VisionConditionSourceDependencies,
) -> VisionConditionSource:
    """Build a provenance record after verifying the selected job and candidate."""
    raw_job_id = body.get("source_vision_job_id")
    if not raw_job_id:
        return VisionConditionSource()

    try:
        job_id = str(uuid.UUID(str(raw_job_id)))
    except (ValueError, TypeError, AttributeError):
        _reject("invalid_vision_source", "影像任务标识无效。", 400)

    field_confirmation = str(body.get("field_confirmation") or "").strip()
    if not 8 <= len(field_confirmation) <= 300:
        _reject("field_confirmation_required", "请填写具体道路的现场核实依据（8 至 300 字）。", 400)

    try:
        job = dependencies.load_job(job_id)
    except Exception as error:
        raise VisionConditionSourceStorageUnavailable from error

    if job and job.get("purpose") == "trial":
        _reject("vision_trial_not_publishable", "试用影像不能发布为真实路况。", 409)
    result = job.get("result") if job else None
    if isinstance(result, dict) and "research_replay" in result:
        _reject("simulation_not_allowed", "历史回放只能在隔离实验中使用，不能发布为当前路况。", 400)
    candidates = (result or {}).get("candidates") if job else None
    if not job or not isinstance(candidates, list):
        _reject("vision_source_not_confirmed", "该影像任务没有可用的待复核候选。", 409)

    candidate_index = body.get("source_vision_candidate_index")
    manual_registration = not candidates and job.get("status") == "completed"
    candidate = None
    observation_region = None
    automatic_region = False
    if manual_registration:
        if candidate_index is not None:
            _reject("vision_candidate_invalid", "没有模型候选的影像不能指定候选编号。", 409)
    else:
        if job.get("status") != "needs_review" or not candidates:
            _reject("vision_source_not_confirmed", "该影像任务没有可用的待复核候选。", 409)
        if candidate_index is None and job.get("review_status") == "confirmed":
            candidate_index = job.get("review_candidate_index")
            if candidate_index is None and len(candidates) == 1:
                candidate_index = 0
        if (isinstance(candidate_index, bool) or not isinstance(candidate_index, int)
                or not 0 <= candidate_index < len(candidates)):
            _reject("vision_candidate_ambiguous", "请明确选择已单独确认的影像候选。", 409)
        candidate = candidates[candidate_index]
        if not dependencies.valid_review_only_candidate(candidate):
            _reject("vision_candidate_invalid", "影像候选记录无效。", 409)
        reviews = job.get("candidate_reviews") or {}
        candidate_review = reviews.get(str(candidate_index)) if isinstance(reviews, dict) else None
        legacy_confirmed = (
            job.get("review_status") == "confirmed"
            and job.get("review_candidate_index") == candidate_index
        )
        if not (candidate_review and candidate_review.get("status") == "confirmed") and not legacy_confirmed:
            _reject("vision_source_not_confirmed", "该影像候选尚未单独确认，不能作为事件来源。", 409)

        evidence = candidate.get("evidence") if isinstance(candidate.get("evidence"), dict) else {}
        summary = evidence.get("summary") if isinstance(evidence.get("summary"), dict) else {}
        region_id = summary.get("region_id") or evidence.get("region_id")
        if region_id is not None:
            if not isinstance(region_id, str) or not region_id or len(region_id) > 64:
                _reject("vision_region_mismatch", "影像候选的观察区域标识无效，请重新分析。", 409)
            regions = job.get("observation_regions")
            matches = [region for region in regions if isinstance(region, dict)
                       and region.get("id") == region_id] if isinstance(regions, list) else []
            assistance = result.get("flood_assistance") if isinstance(result, dict) else None
            auto_marker = any(
                isinstance(region, dict) and region.get("kind") == "automatic_flood_analysis"
                and region.get("flood_assistance_mode") == "assisted_review"
                for region in regions or []
            )
            automatic_region = bool(
                not matches and auto_marker and isinstance(assistance, dict)
                and assistance.get("mode") == "assisted_review"
                and assistance.get("automatic_flood") is True
                and candidate.get("kind") == "possible_flooding"
                and summary.get("region_origin") == "automatic_model"
                and region_id.startswith("auto-flood-")
                and region_id[len("auto-flood-"):].isdigit()
                and summary.get("outline_polygons") == [summary.get("region_polygon")]
            )
            if automatic_region:
                observation_region = {
                    "id": region_id, "kind": "road_surface",
                    "polygon": summary.get("region_polygon"),
                }
            elif len(matches) == 1:
                observation_region = matches[0]
            else:
                _reject("vision_region_mismatch", "影像候选对应的观察区域已不存在或存在歧义，请重新分析。", 409)
            allowed_region_kinds = {
                "possible_flooding": {"road_surface"},
                "possible_accident": {"vehicle_lane", "road_surface"},
                "possible_congestion": {"vehicle_lane"},
                "possible_crowding": {"pedestrian"},
                "vehicle_cluster_review": {"vehicle_lane"},
            }.get(candidate.get("kind"), set())
            polygon = observation_region.get("polygon")
            if (observation_region.get("kind") not in allowed_region_kinds
                    or not isinstance(polygon, list) or not 3 <= len(polygon) <= 128):
                _reject("vision_region_mismatch", "影像候选与观察区域类型不匹配，请重新分析。", 409)
            for point in polygon:
                if (not isinstance(point, (list, tuple)) or len(point) != 2
                        or any(isinstance(value, bool) or not isinstance(value, (int, float))
                               or not math.isfinite(float(value)) or not 0 <= float(value) <= 1
                               for value in point)):
                    _reject("vision_region_mismatch", "影像观察区域坐标无效，请重新分析。", 409)

    captured_at = job.get("captured_at")
    if not captured_at:
        _reject("vision_capture_time_missing", "影像缺少实际拍摄时间，不能作为当前路况来源。", 409)
    captured_ts = captured_at.timestamp() if isinstance(captured_at, datetime) else float(captured_at)
    age_seconds = dependencies.now() - captured_ts
    if age_seconds < -300 or age_seconds > dependencies.max_event_age_seconds:
        _reject("vision_source_stale", "影像拍摄时间已超出当前路况有效窗口，请重新获取现场信息。", 409)

    source: dict[str, Any] = {
        "kind": "vision_job", "job_id": job_id,
        "candidate_index": candidate_index,
        "candidate_kind": "manual_visual_event" if manual_registration
        else str(candidate.get("kind") or "unknown"),
        "captured_at": captured_ts,
        "field_confirmation": field_confirmation,
        "road_association": "manager_selected_edge",
    }
    if manual_registration:
        source["manual_registration"] = True
    else:
        legacy_confirmed = (
            job.get("review_status") == "confirmed"
            and job.get("review_candidate_index") == candidate_index
        )
        review_record = candidate_review if isinstance(candidate_review, dict) else {}
        if legacy_confirmed:
            review_record = {
                "reviewed_by": job.get("reviewed_by"),
                "reviewed_at": job.get("reviewed_at"),
                "note": job.get("review_note"),
            }
        source.update({
            "reviewed_by": str(review_record.get("reviewed_by") or "unknown")[:100],
            "reviewed_at": dependencies.iso_review_time(review_record.get("reviewed_at")),
            "review_note": str(review_record.get("note") or "")[:1000],
            "evidence_reference": dependencies.review_evidence(candidate, candidate_index),
        })
    if observation_region is not None:
        source.update({
            "region_id": region_id,
            "region_kind": observation_region["kind"],
            "region_polygon": observation_region["polygon"],
        })
        if automatic_region:
            source["region_origin"] = "automatic_model"

    assistance = result.get("flood_assistance") if isinstance(result, dict) else None
    assisted_flood_source = False
    if isinstance(assistance, dict) and assistance.get("mode") == "assisted_review":
        if (manual_registration or job.get("media_kind") != "image"
                or not isinstance(candidate, dict)
                or candidate.get("kind") != "possible_flooding"
                or condition_type != "flooding"):
            _reject(
                "flood_assistance_candidate_required",
                "积水辅助识别结果只能用于发布已确认的图片积水候选。", 409,
            )
        capabilities = dependencies.worker_capabilities()
        try:
            current_hash = dependencies.file_sha256(dependencies.flood_model_path)
        except OSError:
            _reject("flood_assistance_model_unavailable", "当前积水模型无法核对，请刷新影像后再试。", 503)
        if (not dependencies.flood_assistance_ready(capabilities)
                or assistance.get("model_id") != "doodleverse-floodnet-resunet-v7"
                or assistance.get("model_version") != dependencies.flood_model_revision
                or assistance.get("model_sha256") != current_hash
                or capabilities.get("flood_assistance_model_sha256") != current_hash):
            _reject("flood_assistance_model_changed", "积水模型版本已变化，请重新分析并复核候选。", 409)
        assisted_flood_source = True
        source["flood_model"] = {
            "model_id": assistance["model_id"],
            "model_version": assistance["model_version"],
            "model_sha256": assistance["model_sha256"],
            "field_validated": False,
            "mode": "assisted_review",
        }

    return VisionConditionSource(
        job_id=job_id,
        source=source,
        assisted_flood_source=assisted_flood_source,
    )
