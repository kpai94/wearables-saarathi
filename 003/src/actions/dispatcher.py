"""Action dispatcher — routes gesture triggers to OS-level actions.

Maps action names (from gesture config) to actual system operations
like scrolling, key presses, media control, etc.
"""

import logging
from typing import Callable

from src.actions import keys
from src.actions import macos

logger = logging.getLogger(__name__)


class ActionDispatcher:
    """Routes action names to system-level handlers."""

    def __init__(self, log_actions: bool = True):
        """Initialize the action dispatcher.

        Args:
            log_actions: If True, log each dispatched action.
        """
        self.log_actions = log_actions
        self._action_count = 0

        # Built-in action handlers
        self._handlers: dict[str, Callable] = {
            # Scroll
            "scroll_up": lambda: keys.scroll(3),
            "scroll_down": lambda: keys.scroll(-3),
            # Media control
            "play_pause": lambda: keys.press_key("play_pause"),
            "mute_toggle": lambda: macos.toggle_mute()
            if macos.is_macos()
            else keys.press_key("mute"),
            "volume_up": lambda: keys.press_key("volume_up"),
            "volume_down": lambda: keys.press_key("volume_down"),
            "next_track": lambda: keys.press_key("next_track"),
            "prev_track": lambda: keys.press_key("prev_track"),
            # Navigation
            "next_slide": lambda: keys.press_key("right"),
            "prev_slide": lambda: keys.press_key("left"),
            # Mouse
            "click": lambda: keys.click(),
            # Keyboard shortcuts
            "screenshot": lambda: keys.press_hotkey("command", "shift", "3")
            if macos.is_macos()
            else keys.press_hotkey("printscreen"),
            "tab_switch": lambda: keys.press_hotkey("command", "tab")
            if macos.is_macos()
            else keys.press_hotkey("alt", "tab"),
        }

    def dispatch(self, action: str) -> bool:
        """Execute an action by name.

        Args:
            action: Action name (e.g., "scroll_up", "play_pause").

        Returns:
            True if the action was handled, False if unknown.
        """
        handler = self._handlers.get(action)
        if handler is None:
            logger.warning(f"Unknown action: {action}")
            return False

        try:
            handler()
            self._action_count += 1
            if self.log_actions:
                logger.debug(f"Action dispatched: {action} (#{self._action_count})")
            return True
        except Exception as e:
            logger.error(f"Action '{action}' failed: {e}")
            return False

    def register_action(self, name: str, handler: Callable):
        """Register a custom action handler.

        Args:
            name: Action name.
            handler: Callable to execute when this action fires.
        """
        self._handlers[name] = handler

    @property
    def available_actions(self) -> list[str]:
        """List of all registered action names."""
        return sorted(self._handlers.keys())

    @property
    def action_count(self) -> int:
        """Total number of actions dispatched in this session."""
        return self._action_count
