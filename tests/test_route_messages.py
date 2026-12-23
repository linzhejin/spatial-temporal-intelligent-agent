from agents.route_messages import build_route_message, road_condition_feedback


def test_route_message_formats_planned_route_from_structured_fields():
    message = build_route_message({
        "start_name": "信息学部",
        "end_name": "星湖园食堂",
        "mode": "walk",
        "recommended_length_m": 684,
        "duration_min": 9.1,
        "legs": [{"end_name": "篮球场"}, {"end_name": "星湖园食堂"}],
    })

    assert "从信息学部经篮球场到星湖园食堂" in message
    assert "684 米" in message
    assert "9.1 分钟" in message


def test_road_condition_feedback_names_records_without_claiming_route_impact():
    message = road_condition_feedback({
        "mode": "walk",
        "road_conditions_applied": 1,
        "road_condition_overview": [{
            "name": "施工管制", "road_name": "桂园路", "action": "closure",
        }],
    }, "先查当前路况再规划路线")

    assert "桂园路" in message
    assert "封闭" in message
    assert "不一定影响本路线" in message
