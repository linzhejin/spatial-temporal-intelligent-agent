"""Pure request parsing and observation-region tagging for vision submissions."""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class SubmissionPolicyIssue:
    code: str
    message: str
    status: int


def parse_trial_mode(purpose: str, value) -> tuple[str | None, SubmissionPolicyIssue | None]:
    mode = "legacy" if value is None or value == "" else value
    if not isinstance(mode, str) or mode not in {"legacy", "traffic", "flood"}:
        return None, SubmissionPolicyIssue(
            "invalid_trial_mode", "公开影像分析类型无效。", 400,
        )
    if purpose != "trial" and mode != "legacy":
        return None, SubmissionPolicyIssue(
            "invalid_trial_mode", "公开影像分析类型只能用于试用任务。", 400,
        )
    return mode, None


def parse_flood_assistance_flag(value) -> tuple[bool, SubmissionPolicyIssue | None]:
    if value is None or value is False or value == "" or value == "false" or value == "0":
        return False, None
    if value is True or value == "true" or value == "1":
        return True, None
    return False, SubmissionPolicyIssue(
        "invalid_flood_assistance", "积水辅助识别选项无效。", 400,
    )


def tag_public_trial_mode(regions, purpose: str, mode: str) -> list[dict]:
    tagged = list(regions or [])
    if purpose == "trial" and mode in {"traffic", "flood"}:
        tagged.append({"kind": "public_" + mode + "_analysis"})
    return tagged


def tag_assisted_flood_regions(regions, requested: bool) -> list[dict]:
    tagged = []
    for region in regions or []:
        copied = dict(region)
        copied.pop("flood_assistance_mode", None)
        if requested and copied.get("kind") == "road_surface":
            copied["flood_assistance_mode"] = "assisted_review"
        tagged.append(copied)
    if requested and not any(item.get("kind") == "road_surface" for item in tagged):
        tagged.append({"kind": "automatic_flood_analysis", "flood_assistance_mode": "assisted_review"})
    return tagged
