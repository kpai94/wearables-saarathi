# Saarathi (सारथि) — Gesture-Based Device Control

Control your computer with hand gestures using just a webcam. No special hardware, no cloud, no ML training required.

## Quick Start

```bash
# Install dependencies
pip install -r requirements.txt

# Run gesture control
python scripts/run_gesture_control.py

# Run calibration (test your gestures)
python scripts/calibrate.py
```

## Supported Gestures

| Gesture | Hand Shape | Default Action | Mode |
|---------|-----------|----------------|------|
| Open Palm | All 5 fingers up | Play/Pause | Tap |
| Fist | All fingers closed | Mute toggle | Tap |
| Point Up | Index finger up | Scroll Up | Continuous |
| Point Down | Index finger, hand flipped | Scroll Down | Continuous |
| Peace (V) | Index + middle up | Next Slide | Tap |
| Three | Index + middle + ring up | Previous Slide | Tap |
| Thumbs Up | Thumb up, palm sideways | Volume Up | Continuous |
| Pinch | Thumb + index touching | Click | Tap |

## macOS Permissions

For gesture actions to work, grant Accessibility permissions:

```
System Settings → Privacy & Security → Accessibility
  → Add your terminal app (Terminal.app, iTerm, VS Code, etc.)
```

## Configuration

Edit `config/gestures.yaml` to customize gesture-to-action mappings:

```yaml
gestures:
  open_palm:
    action: play_pause
    mode: tap
    hold_frames: 4
```

## Controls

While running:
- Press `q` to quit
- Press `p` to pause/resume gesture detection
- Press `l` to toggle latency display

## Project Structure

See [RFC-003](RFC-003-SAARATHI-GESTURE-CONTROL.md) for full architecture documentation.
