import pytest

from api.condition_request import (
    ClueAdoptionOptions,
    InvalidConditionAdoption,
    parse_condition_adoption_options,
)


def _body(**overrides):
    return {
        "type": "construction",
        "direction": "both",
        "action": "closure",
        "affected_modes": ["walk"],
        "blocked_modes": ["walk"],
        **overrides,
    }


@pytest.mark.parametrize(("overrides", "expected_code"), [
    ({"type": []}, "invalid_type"),
    ({"direction": []}, "invalid_direction"),
    ({"action": []}, "invalid_action"),
    ({"affected_modes": [[]]}, "invalid_modes"),
    ({"affected_modes": ["walk", "walk"]}, "invalid_modes"),
    ({"action": None, "blocked_modes": [{}]}, "invalid_modes"),
    ({"action": "slowdown", "cost_multiplier": "slow"}, "invalid_cost_multiplier"),
    ({"action": "slowdown", "cost_multiplier": 6}, "invalid_cost_multiplier"),
])
def test_invalid_adoption_options_have_stable_error_codes(overrides, expected_code):
    with pytest.raises(InvalidConditionAdoption) as caught:
        parse_condition_adoption_options(_body(**overrides))

    assert caught.value.code == expected_code
    assert str(caught.value)


def test_valid_closure_options_are_returned_as_a_typed_record():
    result = parse_condition_adoption_options(_body())

    assert result == ClueAdoptionOptions(
        cond_type="construction",
        direction="both",
        action="closure",
        affected_modes=["walk"],
        blocked_modes=None,
        cost_multiplier=None,
    )


def test_valid_slowdown_multiplier_is_normalized_to_float():
    result = parse_condition_adoption_options(_body(action="slowdown", cost_multiplier="2.5"))

    assert result.cost_multiplier == 2.5
