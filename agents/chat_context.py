"""Normalize conversation context from a persisted route snapshot."""

import logging

from agents.route_state import route_state_to_context


logger = logging.getLogger(__name__)


def normalize_chat_context(context):
    """Use route_state as the source of truth for completed-route continuations."""
    if not isinstance(context, dict):
        return context
    raw_state = context.get("previous_route_state")
    if not raw_state:
        return context
    try:
        projected = route_state_to_context(raw_state)
    except (TypeError, ValueError):
        logger.warning("忽略无效 previous_route_state")
        clean = dict(context)
        clean.pop("previous_route_state", None)
        return clean

    merged = dict(context)
    merged["previous_route_state"] = projected["previous_route_state"]
    # A pending ambiguity is newer than the last completed route. Otherwise the
    # canonical state supplies every legacy parser field from one snapshot.
    if not isinstance(merged.get("previous_intent"), dict):
        merged.update(projected)
    return merged
