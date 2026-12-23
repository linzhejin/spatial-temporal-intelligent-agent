"""Validation for the manager's road-condition adoption payload."""

from __future__ import annotations

from dataclasses import dataclass

from spatial.road_conditions import (
    CONDITION_ACTIONS,
    CONDITION_DIRECTIONS,
    CONDITION_EFFECTS,
    TRAVEL_MODE_KEYS,
)


class InvalidConditionAdoption(ValueError):
    """A client-facing validation failure with a stable API error code."""

    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code


@dataclass(frozen=True)
class ClueAdoptionOptions:
    cond_type: str
    direction: str
    action: str | None
    affected_modes: list | None
    blocked_modes: list | None
    cost_multiplier: float | None


def parse_condition_adoption_options(body: dict) -> ClueAdoptionOptions:
    """Validate and normalize the condition fields before road operations begin."""
    cond_type = body.get("type")
    if not isinstance(cond_type, str) or cond_type not in CONDITION_EFFECTS:
        raise InvalidConditionAdoption("invalid_type", "请选择有效的事件类型")

    direction = body.get("direction", "both")
    if not isinstance(direction, str) or direction not in CONDITION_DIRECTIONS:
        raise InvalidConditionAdoption("invalid_direction", "请选择有效的道路影响方向")

    action = body.get("action")
    requested_affected_modes = body.get("affected_modes")
    requested_blocked_modes = body.get("blocked_modes")
    cost_multiplier = body.get("cost_multiplier")

    if action is not None:
        if not isinstance(action, str) or action not in CONDITION_ACTIONS:
            raise InvalidConditionAdoption("invalid_action", "路况影响动作无效")
        if (not isinstance(requested_affected_modes, list) or not requested_affected_modes
                or any(not isinstance(mode, str) or mode not in TRAVEL_MODE_KEYS
                       for mode in requested_affected_modes)
                or len(requested_affected_modes) != len(set(requested_affected_modes))):
            raise InvalidConditionAdoption(
                "invalid_modes", "请选择有效且不重复的受影响出行方式",
            )
        affected_modes = requested_affected_modes
        blocked_modes = None
        if action == "slowdown":
            try:
                cost_multiplier = float(cost_multiplier)
            except (TypeError, ValueError) as error:
                raise InvalidConditionAdoption(
                    "invalid_cost_multiplier", "缓行成本倍数必须是数字",
                ) from error
            if not 1 <= cost_multiplier <= 5:
                raise InvalidConditionAdoption(
                    "invalid_cost_multiplier", "缓行成本倍数必须在 1 到 5 之间",
                )
        else:
            cost_multiplier = None
    else:
        if (not isinstance(requested_blocked_modes, list) or not requested_blocked_modes
                or any(not isinstance(mode, str) or mode not in TRAVEL_MODE_KEYS
                       for mode in requested_blocked_modes)
                or len(requested_blocked_modes) != len(set(requested_blocked_modes))):
            raise InvalidConditionAdoption(
                "invalid_modes", "请至少选择一种有效且不重复的禁行方式",
            )
        affected_modes = None
        blocked_modes = requested_blocked_modes
        cost_multiplier = None

    return ClueAdoptionOptions(
        cond_type=cond_type,
        direction=direction,
        action=action,
        affected_modes=affected_modes,
        blocked_modes=blocked_modes,
        cost_multiplier=cost_multiplier,
    )
