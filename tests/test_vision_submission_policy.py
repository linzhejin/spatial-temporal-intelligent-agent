from api.vision_submission_policy import (
    parse_flood_assistance_flag,
    parse_trial_mode,
    tag_assisted_flood_regions,
    tag_public_trial_mode,
)


def test_trial_mode_defaults_to_legacy_and_rejects_non_trial_mode():
    assert parse_trial_mode("operational", None) == ("legacy", None)
    mode, issue = parse_trial_mode("operational", "traffic")
    assert mode is None
    assert issue.code == "invalid_trial_mode"
    assert issue.status == 400


def test_trial_mode_accepts_supported_trial_values():
    assert parse_trial_mode("trial", "traffic") == ("traffic", None)
    assert parse_trial_mode("trial", "flood") == ("flood", None)


def test_flood_assistance_flag_parses_boolean_and_form_values():
    assert parse_flood_assistance_flag(False) == (False, None)
    assert parse_flood_assistance_flag("0") == (False, None)
    assert parse_flood_assistance_flag(True) == (True, None)
    assert parse_flood_assistance_flag("true") == (True, None)
    requested, issue = parse_flood_assistance_flag(["true"])
    assert requested is False
    assert issue.code == "invalid_flood_assistance"


def test_public_trial_mode_adds_only_its_analysis_marker():
    regions = [{"id": "road", "kind": "road_surface"}]

    result = tag_public_trial_mode(regions, "trial", "flood")

    assert result == regions + [{"kind": "public_flood_analysis"}]
    assert regions == [{"id": "road", "kind": "road_surface"}]


def test_assisted_flood_tag_clears_client_tag_and_marks_road_regions():
    regions = [
        {"id": "road", "kind": "road_surface", "flood_assistance_mode": "forged"},
        {"id": "people", "kind": "pedestrian"},
    ]

    result = tag_assisted_flood_regions(regions, True)

    assert result == [
        {"id": "road", "kind": "road_surface", "flood_assistance_mode": "assisted_review"},
        {"id": "people", "kind": "pedestrian"},
    ]
    assert regions[0]["flood_assistance_mode"] == "forged"


def test_assisted_flood_adds_automatic_marker_when_no_road_region_exists():
    result = tag_assisted_flood_regions([{"kind": "pedestrian"}], True)

    assert result[-1] == {
        "kind": "automatic_flood_analysis", "flood_assistance_mode": "assisted_review",
    }
