"""Key simulation helpers.

Wraps pyautogui and pynput for cross-platform key/mouse simulation.
Falls back gracefully if libraries aren't available.
"""

import platform
import subprocess
import logging

logger = logging.getLogger(__name__)

# Try to import key simulation libraries
_pyautogui = None
_pynput_controller = None

try:
    import pyautogui

    pyautogui.FAILSAFE = True  # Move mouse to corner to abort
    pyautogui.PAUSE = 0.0  # No delay between actions
    _pyautogui = pyautogui
except ImportError:
    logger.warning("pyautogui not installed — key simulation will be limited")

try:
    from pynput.keyboard import Controller, Key

    _pynput_controller = Controller()
    _pynput_key = Key
except ImportError:
    logger.warning("pynput not installed — media key simulation will be limited")


def press_key(key_name: str):
    """Press and release a single key.

    Args:
        key_name: Key name (e.g., "right", "left", "space", "volume_up").
    """
    # Handle media/special keys via pynput (more reliable on macOS)
    if _pynput_controller is not None:
        pynput_key = _get_pynput_key(key_name)
        if pynput_key is not None:
            try:
                _pynput_controller.press(pynput_key)
                _pynput_controller.release(pynput_key)
                return
            except Exception as e:
                logger.debug(f"pynput failed for {key_name}: {e}")

    # Fall back to pyautogui for regular keys
    if _pyautogui is not None:
        pyautogui_key = _get_pyautogui_key(key_name)
        if pyautogui_key is not None:
            try:
                _pyautogui.press(pyautogui_key)
                return
            except Exception as e:
                logger.debug(f"pyautogui failed for {key_name}: {e}")

    # Last resort: macOS osascript
    if platform.system() == "Darwin":
        _macos_key_press(key_name)


def press_hotkey(*keys: str):
    """Press a key combination (e.g., cmd+shift+3).

    Args:
        keys: Key names to press simultaneously.
    """
    if _pyautogui is not None:
        mapped = [_get_pyautogui_key(k) or k for k in keys]
        try:
            _pyautogui.hotkey(*mapped)
            return
        except Exception as e:
            logger.debug(f"pyautogui hotkey failed: {e}")


def scroll(amount: int):
    """Scroll the mouse wheel.

    Args:
        amount: Positive = scroll up, negative = scroll down.
    """
    if _pyautogui is not None:
        try:
            _pyautogui.scroll(amount)
            return
        except Exception as e:
            logger.debug(f"pyautogui scroll failed: {e}")


def click():
    """Perform a left mouse click at the current cursor position."""
    if _pyautogui is not None:
        try:
            _pyautogui.click()
            return
        except Exception as e:
            logger.debug(f"pyautogui click failed: {e}")


# --- Key mapping helpers ---

_PYNPUT_KEY_MAP = {}
if _pynput_controller is not None:
    _PYNPUT_KEY_MAP = {
        "volume_up": _pynput_key.media_volume_up,
        "volume_down": _pynput_key.media_volume_down,
        "mute": _pynput_key.media_volume_mute,
        "play_pause": _pynput_key.media_play_pause,
        "next_track": _pynput_key.media_next,
        "prev_track": _pynput_key.media_previous,
        "right": _pynput_key.right,
        "left": _pynput_key.left,
        "up": _pynput_key.up,
        "down": _pynput_key.down,
        "space": _pynput_key.space,
        "enter": _pynput_key.enter,
        "escape": _pynput_key.esc,
    }

_PYAUTOGUI_KEY_MAP = {
    "right": "right",
    "left": "left",
    "up": "up",
    "down": "down",
    "space": "space",
    "enter": "enter",
    "escape": "escape",
    "tab": "tab",
    "volume_up": "volumeup",
    "volume_down": "volumedown",
    "mute": "volumemute",
}


def _get_pynput_key(key_name: str):
    """Map a key name to a pynput Key object."""
    return _PYNPUT_KEY_MAP.get(key_name)


def _get_pyautogui_key(key_name: str) -> str | None:
    """Map a key name to a pyautogui key string."""
    return _PYAUTOGUI_KEY_MAP.get(key_name, key_name)


def _macos_key_press(key_name: str):
    """Fallback: use osascript for key simulation on macOS."""
    # AppleScript key codes for special keys
    osascript_map = {
        "volume_up": 'set volume output volume ((output volume of (get volume settings)) + 6.25)',
        "volume_down": 'set volume output volume ((output volume of (get volume settings)) - 6.25)',
        "mute": 'set volume output muted (not (output muted of (get volume settings)))',
    }

    script = osascript_map.get(key_name)
    if script:
        try:
            subprocess.run(
                ["osascript", "-e", script],
                capture_output=True,
                timeout=2,
            )
        except Exception as e:
            logger.debug(f"osascript failed for {key_name}: {e}")
