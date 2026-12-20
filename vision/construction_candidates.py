"""Convert experimental image detections into bounded review-only candidates.

The detector score is not a calibrated probability. A visible object does not
establish a road closure, direction, time window or affected travel mode.
"""
from __future__ import annotations

import math


def _number(value):
    return (isinstance(value, (int, float)) and not isinstance(value, bool)
            and math.isfinite(value))


def _iou(left, right):
    x1, y1 = max(left[0], right[0]), max(left[1], right[1])
    x2, y2 = min(left[2], right[2]), min(left[3], right[3])
    intersection = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    area_a = (left[2] - left[0]) * (left[3] - left[1])
    area_b = (right[2] - right[0]) * (right[3] - right[1])
    union = area_a + area_b - intersection
    return intersection / union if union > 0 else 0.0


def construction_candidates(predictions, *, width, height, model_revision,
                            threshold=0.1, max_candidates=12):
    """Return image-space proposals; no route action is inferred or published."""
    if not (_number(width) and _number(height) and width > 0 and height > 0):
        raise ValueError("图片尺寸无效")
    if not _number(threshold) or not 0 <= threshold <= 1:
        raise ValueError("候选阈值无效")
    if not isinstance(model_revision, str) or not model_revision.strip():
        raise ValueError("缺少模型版本")
    if isinstance(max_candidates, bool) or not isinstance(max_candidates, int) or not 1 <= max_candidates <= 50:
        raise ValueError("候选数量上限无效")
    if not isinstance(predictions, list):
        raise ValueError("检测结果格式无效")
    valid = []
    for item in predictions:
        if not isinstance(item, dict):
            continue
        score, box, label = item.get("score"), item.get("box"), item.get("label")
        if (not _number(score) or not threshold <= score <= 1
                or not isinstance(label, str) or not label.strip()
                or not isinstance(box, (list, tuple)) or len(box) != 4
                or not all(_number(value) for value in box)):
            continue
        x1, y1, x2, y2 = box
        x1, x2 = max(0.0, min(float(width), x1)), max(0.0, min(float(width), x2))
        y1, y2 = max(0.0, min(float(height), y1)), max(0.0, min(float(height), y2))
        if x2 <= x1 or y2 <= y1:
            continue
        valid.append((float(score), label.strip()[:120], [x1, y1, x2, y2]))
    valid.sort(key=lambda item: -item[0])
    accepted = []
    for score, label, box in valid:
        if any(_iou(box, previous[2]) >= 0.5 for previous in accepted):
            continue
        accepted.append((score, label, box))
        if len(accepted) == max_candidates:
            break
    candidates = []
    for score, label, (x1, y1, x2, y2) in accepted:
        polygon = [[round(x1 / width, 6), round(y1 / height, 6)],
                   [round(x2 / width, 6), round(y1 / height, 6)],
                   [round(x2 / width, 6), round(y2 / height, 6)],
                   [round(x1 / width, 6), round(y2 / height, 6)]]
        candidates.append({
            "kind": "possible_construction", "confidence": round(score, 4),
            "reason": "画面存在疑似施工相关物体，请结合原图和现场确认。",
            "review_required": True, "auto_publish": False, "status": "pending_review",
            "evidence": {"segments": [], "summary": {
                "region_polygon": polygon, "model_label": label,
                "model_revision": model_revision.strip()[:160],
                "score_semantics": "uncalibrated_detection_score",
                "impact_on_road": "unknown",
            }},
        })
    return candidates
