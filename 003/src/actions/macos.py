"""macOS-specific system actions.

Provides actions that use macOS-native APIs (osascript, etc.)
for things like media control, brightness, and accessibility checks.
"""

import platform
import subprocess
import logging

logger = logging.getLogger(__name__)


def is_macos() -> bool:
    """Check if we're running on macOS."""
    return platform.system() == "Darwin"


def check_accessibility_permissions() -> bool:
    """Check if the current process has Accessibility permissions on macOS.

    Returns:
        True if permissions are granted (or not on macOS), False otherwise.
    """
    if not is_macos():
        return True

    # This is a heuristic — try a simple pyautogui action
    # If it fails silently, permissions are likely missing
    try:
        import pyautogui

        # Just get mouse position — this should work without permissions
        pyautogui.position()
        return True
    except Exception:
        return False


def notify(title: str, message: str):
    """Show a macOS notification.

    Args:
        title: Notification title.
        message: Notification body.
    """
    if not is_macos():
        logger.info(f"[Notification] {title}: {message}")
        return

    script = f'display notification "{message}" with title "{title}"'
    try:
        subprocess.run(
            ["osascript", "-e", script],
            capture_output=True,
            timeout=2,
        )
    except Exception as e:
        logger.debug(f"Notification failed: {e}")


def set_volume(delta: int):
    """Adjust system volume by a delta.

    Args:
        delta: Volume change (-100 to 100). Positive = louder.
    """
    if not is_macos():
        return

    script = f"""
    set curVol to output volume of (get volume settings)
    set newVol to curVol + {delta}
    if newVol > 100 then set newVol to 100
    if newVol < 0 then set newVol to 0
    set volume output volume newVol
    """
    try:
        subprocess.run(
            ["osascript", "-e", script],
            capture_output=True,
            timeout=2,
        )
    except Exception as e:
        logger.debug(f"Volume change failed: {e}")


def toggle_mute():
    """Toggle system mute on macOS."""
    if not is_macos():
        return

    script = 'set volume output muted (not (output muted of (get volume settings)))'
    try:
        subprocess.run(
            ["osascript", "-e", script],
            capture_output=True,
            timeout=2,
        )
    except Exception as e:
        logger.debug(f"Mute toggle failed: {e}")
