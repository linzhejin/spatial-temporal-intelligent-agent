from agents import planner_messages


def test_manual_map_start_reference_normalizes_valid_coordinates():
    assert planner_messages.manual_map_start_ref({
        "name": "地图起点", "lng": "114.36", "lat": "30.53",
    }) == {"name": "地图起点", "type": "coord", "lng": 114.36, "lat": 30.53}


def test_manual_map_start_reference_rejects_out_of_range_coordinates():
    assert planner_messages.manual_map_start_ref({
        "name": "地图起点", "lng": 181, "lat": 30.53,
    }) is None


def test_message_builder_keeps_recent_history_and_waypoint_order():
    history = [
        {"role": "user", "content": f"history {index}"}
        for index in range(9)
    ]
    messages = planner_messages.build_messages(
        "帮我规划",
        history=history,
        coord_waypoints=[
            {"lng": 114.36, "lat": 30.53},
            {"lng": 114.37, "lat": 30.54},
        ],
        load_prompt=lambda: "test prompt",
    )

    contents = [message["content"] for message in messages]
    waypoint_message = next(
        content for content in contents
        if "用户在地图上按顺序标记了途经点" in content
    )
    assert messages[0] == {"role": "system", "content": "test prompt"}
    assert "地图途经点1" in waypoint_message
    assert waypoint_message.index("地图途经点1") < waypoint_message.index("地图途经点2")
    assert "history 0" not in contents
    assert all(f"history {index}" in contents for index in range(1, 9))
    assert messages[-1] == {"role": "user", "content": "帮我规划"}
