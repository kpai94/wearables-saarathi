"""Gesture definitions — the vocabulary of recognized hand gestures.

Each gesture is defined by:
- finger_pattern: Which fingers must be extended [thumb, index, middle, ring, pinky]
                  None means finger state doesn't matter (check extras instead)
- extras: Additional geometric constraints (pinch, palm orientation, etc.)
- priority: Higher priority gestures are checked first (for disambiguation)

Gestures are ordered by specificity — more constrained gestures first
to prevent less specific patterns from matching prematurely.
"""

from dataclasses import dataclass, field


@dataclass
class GestureDefinition:
    """Definition of a single gesture."""

    name: str
    finger_pattern: list[int] | None  # [thumb, index, middle, ring, pinky] as 0/1
    extras: dict[str, any] = field(default_factory=dict)
    priority: int = 0  # Higher = checked first
    description: str = ""


# --- Core gesture definitions (8 gestures) ---
# Ordered by priority (higher priority = checked first)

GESTURE_DEFINITIONS: list[GestureDefinition] = [
    # Pinch: thumb + index close together (regardless of other fingers)
    # Highest priority because it uses distance, not finger pattern
    GestureDefinition(
        name="pinch",
        finger_pattern=None,  # Don't check finger pattern
        extras={"require_pinch": True},
        priority=100,
        description="Thumb and index fingertips touching",
    ),
    # Thumbs up: only thumb extended, palm facing sideways (thumb points up)
    GestureDefinition(
        name="thumbs_up",
        finger_pattern=[1, 0, 0, 0, 0],
        extras={"require_palm_facing": ["side_up"]},
        priority=90,
        description="Thumb extended upward, fist closed, palm sideways",
    ),
    # Thumbs down: only thumb extended, palm facing sideways (thumb points down)
    GestureDefinition(
        name="thumbs_down",
        finger_pattern=[1, 0, 0, 0, 0],
        extras={"require_palm_facing": ["side_down"]},
        priority=90,
        description="Thumb extended downward, fist closed, palm sideways",
    ),
    # Point up: only index finger, hand pointing up
    GestureDefinition(
        name="point_up",
        finger_pattern=[0, 1, 0, 0, 0],
        extras={"require_hand_pointing": "up"},
        priority=80,
        description="Index finger pointing up",
    ),
    # Point down: only index finger, hand pointing down
    GestureDefinition(
        name="point_down",
        finger_pattern=[0, 1, 0, 0, 0],
        extras={"require_hand_pointing": "down"},
        priority=80,
        description="Index finger pointing down",
    ),
    # Peace / V: index + middle extended
    GestureDefinition(
        name="peace",
        finger_pattern=[0, 1, 1, 0, 0],
        extras={},
        priority=50,
        description="Index and middle fingers extended (V sign)",
    ),
    # Three: index + middle + ring extended
    GestureDefinition(
        name="three",
        finger_pattern=[0, 1, 1, 1, 0],
        extras={},
        priority=50,
        description="Index, middle, and ring fingers extended",
    ),
    # Open palm: all 5 fingers extended
    GestureDefinition(
        name="open_palm",
        finger_pattern=[1, 1, 1, 1, 1],
        extras={},
        priority=30,
        description="All five fingers extended",
    ),
    # Fist: all fingers curled
    GestureDefinition(
        name="fist",
        finger_pattern=[0, 0, 0, 0, 0],
        extras={},
        priority=20,
        description="All fingers curled into a fist",
    ),
]


def get_definitions_by_priority() -> list[GestureDefinition]:
    """Return gesture definitions sorted by priority (highest first)."""
    return sorted(GESTURE_DEFINITIONS, key=lambda g: g.priority, reverse=True)
