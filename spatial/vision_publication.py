"""Shared checks for adopting image-derived road clues as live conditions."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
import time

import config


@dataclass(frozen=True)
class VisionPublicationBlocker:
    message: str
    status: int = 409
    label: str | None = None


def vision_flag_blockers(flags: dict | None) -> list[VisionPublicationBlocker]:
    """Return all provenance blockers copied onto a clue when it was created."""
    if not isinstance(flags, dict):
        return []
    blockers = []
    if flags.get("trial"):
        blockers.append(VisionPublicationBlocker("试用影像不能发布为真实路况。", label="试用影像"))
    if flags.get("replay"):
        blockers.append(VisionPublicationBlocker(
            "历史回放只在隔离实验中使用，不能发布为当前路况。", label="历史回放",
        ))
    if flags.get("stale"):
        blockers.append(VisionPublicationBlocker(
            "影像拍摄时间已超出当前路况有效窗口。", label="拍摄时间过期",
        ))
    return blockers


def vision_flag_blocker(flags: dict | None) -> VisionPublicationBlocker | None:
    """Return the first provenance blocker for request rejection."""
    blockers = vision_flag_blockers(flags)
    return blockers[0] if blockers else None


def job_publication_blockers(job: dict | None, candidate_index: int, *,
                             flags: dict | None = None,
                             now: float | None = None) -> list[VisionPublicationBlocker]:
    """Return every reason an image candidate cannot become a live road event."""
    blockers = vision_flag_blockers(flags)
    if not isinstance(job, dict):
        blockers.append(VisionPublicationBlocker("影像任务已不存在，不能采纳该线索。"))
        return blockers

    if job.get("purpose") == "trial":
        blockers.append(VisionPublicationBlocker("试用影像不能发布为真实路况。", label="试用影像"))

    result = job.get("result") if isinstance(job.get("result"), dict) else {}
    if "research_replay" in result:
        blockers.append(VisionPublicationBlocker(
            "历史回放只在隔离实验中使用，不能发布为当前路况。", label="历史回放",
        )
    )

    captured_at = job.get("captured_at")
    if not captured_at:
        blockers.append(VisionPublicationBlocker(
            "影像缺少实际拍摄时间，不能发布为当前路况。", label="拍摄时间过期",
        ))
    else:
        try:
            captured_ts = (captured_at.timestamp() if isinstance(captured_at, datetime)
                           else float(captured_at))
        except (TypeError, ValueError, OverflowError, OSError):
            blockers.append(VisionPublicationBlocker(
                "影像拍摄时间无效，不能发布为当前路况。", label="拍摄时间无效",
            ))
        else:
            current_time = time.time() if now is None else float(now)
            age = current_time - captured_ts
            if age < -300 or age > config.VISION_MAX_EVENT_AGE_SECONDS:
                blockers.append(VisionPublicationBlocker(
                    "影像拍摄时间已超出当前路况有效窗口。", label="拍摄时间过期",
                ))

    if job.get("status") != "needs_review":
        blockers.append(VisionPublicationBlocker(
            "影像任务当前不在待复核状态，不能采纳为路况事件。",
            label="影像任务不在待复核状态",
        ))

    candidates = result.get("candidates")
    if (isinstance(candidate_index, bool) or not isinstance(candidate_index, int)
            or not isinstance(candidates, list)
            or not 0 <= candidate_index < len(candidates)):
        blockers.append(VisionPublicationBlocker(
            "影像候选已不存在，不能采纳该线索。", label="候选不存在",
        ))
        return blockers

    reviews = job.get("candidate_reviews")
    review = reviews.get(str(candidate_index)) if isinstance(reviews, dict) else None
    legacy_confirmed = (
        job.get("review_status") == "confirmed"
        and (job.get("review_candidate_index") == candidate_index
             or (job.get("review_candidate_index") is None and len(candidates) == 1))
    )
    if not (isinstance(review, dict) and review.get("status") == "confirmed") and not legacy_confirmed:
        blockers.append(VisionPublicationBlocker(
            "该影像候选尚未单独确认，不能采纳为路况事件。", label="候选尚未单独确认",
        ))
    return blockers


def job_publication_blocker(job: dict | None, candidate_index: int, *,
                            flags: dict | None = None,
                            now: float | None = None) -> VisionPublicationBlocker | None:
    """Return the first reason an adoption request must be rejected."""
    blockers = job_publication_blockers(job, candidate_index, flags=flags, now=now)
    return blockers[0] if blockers else None
