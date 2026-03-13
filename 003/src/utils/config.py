"""Configuration loader for gesture mappings.

Loads gesture-to-action mappings from YAML config files.
Falls back to built-in defaults if no config file is found.
"""

import os
from pathlib import Path
from typing import Any

import yaml


# Default gesture configuration (used if no YAML file is found)
DEFAULT_CONFIG = {
    "gestures": {
        "open_palm": {
            "action": "play_pause",
            "mode": "tap",
            "hold_frames": 4,
        },
        "fist": {
            "action": "mute_toggle",
            "mode": "tap",
            "hold_frames": 4,
        },
        "point_up": {
            "action": "scroll_up",
            "mode": "continuous",
            "hold_frames": 2,
            "repeat_every": 3,
        },
        "point_down": {
            "action": "scroll_down",
            "mode": "continuous",
            "hold_frames": 2,
            "repeat_every": 3,
        },
        "peace": {
            "action": "next_slide",
            "mode": "tap",
            "hold_frames": 4,
        },
        "three": {
            "action": "prev_slide",
            "mode": "tap",
            "hold_frames": 4,
        },
        "thumbs_up": {
            "action": "volume_up",
            "mode": "continuous",
            "hold_frames": 2,
            "repeat_every": 5,
        },
        "pinch": {
            "action": "click",
            "mode": "tap",
            "hold_frames": 3,
        },
    }
}


def load_config(config_path: str | Path | None = None) -> dict[str, Any]:
    """Load gesture configuration from a YAML file.

    Args:
        config_path: Path to the YAML config file. If None, searches
            for config/gestures.yaml relative to the project root,
            falling back to built-in defaults.

    Returns:
        Configuration dictionary with gesture mappings.
    """
    if config_path is not None:
        config_path = Path(config_path)
        if config_path.exists():
            with open(config_path) as f:
                return yaml.safe_load(f)

    # Try to find config relative to this file's location
    project_root = Path(__file__).parent.parent.parent
    default_path = project_root / "config" / "gestures.yaml"

    if default_path.exists():
        with open(default_path) as f:
            return yaml.safe_load(f)

    # Fall back to built-in defaults
    return DEFAULT_CONFIG


def get_gesture_config(config: dict[str, Any]) -> dict[str, dict]:
    """Extract the gesture mapping from the full config.

    Args:
        config: Full configuration dictionary.

    Returns:
        Dictionary mapping gesture names to their action config.
    """
    return config.get("gestures", {})
