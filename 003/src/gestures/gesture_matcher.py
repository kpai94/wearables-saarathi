"""Rule-based gesture matching.

Matches the current finger state against the gesture definitions
to identify which gesture (if any) is being performed.
No ML — pure geometric rules.
"""

from src.gestures.definitions import GestureDefinition, get_definitions_by_priority
from src.gestures.finger_state import FingerState, FingerStateCalculator


class GestureMatcher:
    """Matches finger states to named gestures using rule-based logic."""

    # Pinch threshold: normalized thumb-index distance below this = pinch
    PINCH_THRESHOLD = 0.35

    def __init__(self, definitions: list[GestureDefinition] | None = None):
        """Initialize the gesture matcher.

        Args:
            definitions: Custom gesture definitions. Uses defaults if None.
        """
        if definitions is not None:
            self.definitions = sorted(
                definitions, key=lambda g: g.priority, reverse=True
            )
        else:
            self.definitions = get_definitions_by_priority()

    def match(self, finger_state: FingerState) -> str:
        """Match the current finger state to a gesture name.

        Checks gestures in priority order (highest first). Returns the
        first matching gesture, or "unknown" if no match.

        Args:
            finger_state: Current finger state from FingerStateCalculator.

        Returns:
            Name of the matched gesture, or "unknown".
        """
        for gesture_def in self.definitions:
            if self._matches(gesture_def, finger_state):
                return gesture_def.name

        return "unknown"

    def _matches(self, gesture_def: GestureDefinition, state: FingerState) -> bool:
        """Check if a finger state matches a gesture definition."""

        # Check finger pattern (if defined)
        if gesture_def.finger_pattern is not None:
            if state.fingers_as_int_list != gesture_def.finger_pattern:
                return False

        # Check extra constraints
        extras = gesture_def.extras

        # Pinch check
        if extras.get("require_pinch", False):
            if state.thumb_index_distance > self.PINCH_THRESHOLD:
                return False

        # Palm facing direction
        if "require_palm_facing" in extras:
            allowed = extras["require_palm_facing"]
            if state.palm_facing not in allowed:
                return False

        # Hand pointing direction
        if "require_hand_pointing" in extras:
            required = extras["require_hand_pointing"]
            if state.hand_pointing != required:
                return False

        return True

    def get_gesture_description(self, gesture_name: str) -> str:
        """Get the human-readable description of a gesture."""
        for g in self.definitions:
            if g.name == gesture_name:
                return g.description
        return "Unknown gesture"
