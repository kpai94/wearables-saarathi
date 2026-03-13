"""Gesture stabilization — prevents flickering and double-triggers.

Implements a state machine that requires gestures to be held for
a minimum number of frames before triggering, supports both
tap (fire-once) and continuous (fire-repeatedly) modes, and
enforces cooldown periods to prevent accidental re-triggers.
"""

from dataclasses import dataclass
from typing import Any


@dataclass
class GestureAction:
    """Represents a gesture configuration for stabilization."""

    action: str
    mode: str  # "tap" or "continuous"
    hold_frames: int  # Frames before first trigger
    repeat_every: int  # Frames between repeats (continuous mode only)


class GestureStabilizer:
    """Stabilizes gesture detection with hold-to-trigger and cooldown logic."""

    # Default stabilization parameters
    DEFAULT_COOLDOWN_FRAMES = 10  # ~0.33 sec at 30fps after a tap

    def __init__(
        self,
        gesture_configs: dict[str, dict[str, Any]],
        cooldown_frames: int = DEFAULT_COOLDOWN_FRAMES,
    ):
        """Initialize the gesture stabilizer.

        Args:
            gesture_configs: Mapping of gesture_name -> config dict with
                keys: action, mode, hold_frames, repeat_every (optional).
            cooldown_frames: Frames to suppress after a tap trigger.
        """
        self.cooldown_frames = cooldown_frames

        # Parse configs into GestureAction objects
        self.actions: dict[str, GestureAction] = {}
        for gesture_name, cfg in gesture_configs.items():
            self.actions[gesture_name] = GestureAction(
                action=cfg.get("action", gesture_name),
                mode=cfg.get("mode", "tap"),
                hold_frames=cfg.get("hold_frames", 4),
                repeat_every=cfg.get("repeat_every", 5),
            )

        # State
        self.current_gesture: str = "unknown"
        self.hold_count: int = 0
        self.cooldown_remaining: int = 0
        self.last_triggered_gesture: str | None = None

    def update(self, detected_gesture: str) -> str | None:
        """Process a new frame's gesture detection.

        Args:
            detected_gesture: The gesture detected in this frame
                (from GestureMatcher), or "unknown" if none.

        Returns:
            The action string to execute, or None if no action should fire.
        """
        # Tick cooldown
        if self.cooldown_remaining > 0:
            self.cooldown_remaining -= 1
            # During cooldown, still track the gesture for hold counting
            # but don't fire any actions
            if detected_gesture == self.current_gesture:
                self.hold_count += 1
            else:
                self.current_gesture = detected_gesture
                self.hold_count = 1
            return None

        # Update hold counter
        if detected_gesture == self.current_gesture:
            self.hold_count += 1
        else:
            self.current_gesture = detected_gesture
            self.hold_count = 1

        # Look up action config for this gesture
        gesture_action = self.actions.get(self.current_gesture)
        if gesture_action is None:
            # No action mapped to this gesture (e.g., "unknown")
            return None

        # Tap mode: fire once when hold threshold is reached
        if gesture_action.mode == "tap":
            if self.hold_count == gesture_action.hold_frames:
                self.cooldown_remaining = self.cooldown_frames
                self.last_triggered_gesture = self.current_gesture
                return gesture_action.action

        # Continuous mode: fire repeatedly while held
        elif gesture_action.mode == "continuous":
            if self.hold_count >= gesture_action.hold_frames:
                frames_since_threshold = (
                    self.hold_count - gesture_action.hold_frames
                )
                if frames_since_threshold % gesture_action.repeat_every == 0:
                    self.last_triggered_gesture = self.current_gesture
                    return gesture_action.action

        return None

    def reset(self):
        """Reset all state (e.g., when pausing detection)."""
        self.current_gesture = "unknown"
        self.hold_count = 0
        self.cooldown_remaining = 0
        self.last_triggered_gesture = None

    @property
    def is_in_cooldown(self) -> bool:
        """Whether the stabilizer is currently in cooldown."""
        return self.cooldown_remaining > 0

    @property
    def status(self) -> dict:
        """Current stabilizer status for debugging/display."""
        return {
            "gesture": self.current_gesture,
            "hold_count": self.hold_count,
            "cooldown": self.cooldown_remaining,
            "last_triggered": self.last_triggered_gesture,
        }
