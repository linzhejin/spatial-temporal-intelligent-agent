import pytest

from api.vision_input import parse_observation_regions


def test_observation_region_parser_normalizes_polygons_and_rejects_overflowing_coordinates():
    regions = parse_observation_regions([{
        "kind": "vehicle_lane",
        "polygon": [[0, 0], [1, 0], [1, 1]],
    }])

    assert regions == [{
        "id": "region-1",
        "kind": "vehicle_lane",
        "polygon": [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0]],
    }]

    with pytest.raises(ValueError, match="观察区域坐标必须是 0 到 1 之间的画面比例"):
        parse_observation_regions([{
            "kind": "vehicle_lane",
            "polygon": [[10**1000, 0], [1, 0], [1, 1]],
        }])

    with pytest.raises(ValueError, match="观察区域类型无效"):
        parse_observation_regions([{
            "kind": [],
            "polygon": [[0, 0], [1, 0], [1, 1]],
        }])
