from __future__ import annotations

from datetime import datetime, timezone

import config
from spatial.vision_publication import (
    job_publication_blocker,
    job_publication_blockers,
    vision_flag_blocker,
)


def _reviewable_job(now: float) -> dict:
    return {
        "purpose": "operational",
        "status": "needs_review",
        "captured_at": now - 10,
        "result": {"candidates": [{"kind": "possible_construction"}]},
        "candidate_reviews": {"0": {"status": "confirmed"}},
    }


def test_confirmed_recent_operational_candidate_is_publishable(monkeypatch):
    now = 1_800_000_000.0
    monkeypatch.setattr(config, "VISION_MAX_EVENT_AGE_SECONDS", 300)

    assert job_publication_blocker(_reviewable_job(now), 0, now=now) is None


def test_publication_blocker_rejects_trial_replay_stale_and_unreviewed_jobs(monkeypatch):
    now = 1_800_000_000.0
    monkeypatch.setattr(config, "VISION_MAX_EVENT_AGE_SECONDS", 300)

    trial = _reviewable_job(now)
    trial["purpose"] = "trial"
    assert job_publication_blocker(trial, 0, now=now).message == "试用影像不能发布为真实路况。"
    assert job_publication_blocker(trial, 0, now=now).label == "试用影像"

    replay = _reviewable_job(now)
    replay["result"]["research_replay"] = {}
    assert "历史回放" in job_publication_blocker(replay, 0, now=now).message

    stale = _reviewable_job(now)
    stale["captured_at"] = now - 301
    assert "有效窗口" in job_publication_blocker(stale, 0, now=now).message

    pending = _reviewable_job(now)
    pending["status"] = "queued"
    assert "待复核" in job_publication_blocker(pending, 0, now=now).message


def test_publication_blockers_preserve_every_reason_for_manager_preview(monkeypatch):
    now = 1_800_000_000.0
    monkeypatch.setattr(config, "VISION_MAX_EVENT_AGE_SECONDS", 300)
    job = _reviewable_job(now)
    job["purpose"] = "trial"
    job["status"] = "queued"
    job["captured_at"] = now - 301
    job["result"]["research_replay"] = {}
    job["candidate_reviews"] = {}

    blockers = job_publication_blockers(job, 0, now=now)

    assert [blocker.label for blocker in blockers] == [
        "试用影像",
        "历史回放",
        "拍摄时间过期",
        "影像任务不在待复核状态",
        "候选尚未单独确认",
    ]
    assert job_publication_blocker(job, 0, now=now) == blockers[0]


def test_publication_blocker_requires_a_valid_confirmed_candidate(monkeypatch):
    now = 1_800_000_000.0
    monkeypatch.setattr(config, "VISION_MAX_EVENT_AGE_SECONDS", 300)
    job = _reviewable_job(now)

    assert "不存在" in job_publication_blocker(job, 1, now=now).message
    job["candidate_reviews"] = {}
    assert "尚未单独确认" in job_publication_blocker(job, 0, now=now).message

    job["captured_at"] = None
    assert job_publication_blockers(job, 0, now=now)[0].label == "拍摄时间过期"


def test_publication_blocker_accepts_timezone_aware_capture_time(monkeypatch):
    now = 1_800_000_000.0
    monkeypatch.setattr(config, "VISION_MAX_EVENT_AGE_SECONDS", 300)
    job = _reviewable_job(now)
    job["captured_at"] = datetime.fromtimestamp(now - 10, tz=timezone.utc)

    assert job_publication_blocker(job, 0, now=now) is None


def test_clue_provenance_flags_remain_blocking_after_task_refresh():
    assert vision_flag_blocker({"trial": True}).label == "试用影像"
    assert vision_flag_blocker({"replay": True}).label == "历史回放"
    assert vision_flag_blocker({"stale": True}).label == "拍摄时间过期"
    assert vision_flag_blocker({"trial": False, "replay": False, "stale": False}) is None

    refreshed_job = _reviewable_job(1_800_000_000.0)
    blocker = job_publication_blocker(
        refreshed_job, 0, flags={"trial": True}, now=1_800_000_000.0,
    )
    assert blocker is not None
    assert blocker.label == "试用影像"
