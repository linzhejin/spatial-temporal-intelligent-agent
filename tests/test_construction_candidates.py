import math

import pytest

from vision.construction_candidates import construction_candidates


def test_duplicate_objects_are_combined_and_only_create_review_candidates():
    predictions = [
        {"label": "construction barrier", "score": 0.7, "box": [10, 20, 50, 80]},
        {"label": "road construction", "score": 0.5, "box": [11, 21, 49, 79]},
        {"label": "traffic cone", "score": 0.4, "box": [70, 10, 100, 40]},
    ]
    result = construction_candidates(predictions, width=100, height=100, model_revision="model-test")
    assert len(result) == 2
    assert all(row["kind"] == "possible_construction" and row["review_required"] is True
               and row["auto_publish"] is False for row in result)
    assert result[0]["evidence"]["summary"]["region_polygon"] == [
        [0.1, 0.2], [0.5, 0.2], [0.5, 0.8], [0.1, 0.8],
    ]
    assert result[0]["evidence"]["summary"]["model_revision"] == "model-test"


@pytest.mark.parametrize("box", [[], [0, 0, 0, 5], [0, 0, math.nan, 5], [0, 0, math.inf, 5]])
def test_invalid_boxes_are_not_converted_to_road_events(box):
    assert construction_candidates([{"label": "road construction", "score": 0.5, "box": box}],
                                   width=100, height=100, model_revision="model-test") == []


def test_candidate_limit_and_threshold_do_not_invent_a_clear_road():
    predictions = [{"label": "road construction", "score": 0.05, "box": [1, 1, 9, 9]}]
    assert construction_candidates(predictions, width=100, height=100, model_revision="model-test") == []
