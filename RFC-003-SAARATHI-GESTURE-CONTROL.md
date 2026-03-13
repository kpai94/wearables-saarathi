# RFC-003: Saarathi (सारथि) — Gesture-Based Device Control

| Field          | Value                                      |
| -------------- | ------------------------------------------ |
| **Status**     | DRAFT                                      |
| **Author**     | —                                          |
| **Created**    | 2026-02-06                                 |
| **Target**     | POC / Feasibility Validation               |
| **Timeline**   | 1–2 weeks                                  |
| **Depends on** | None (parallel track / warm-up for RFC-001)|

---

## 1. Problem Statement

Interacting with a computer requires constant contact with a keyboard, mouse, or trackpad. This is a problem for:

- **People with motor disabilities** (muscular dystrophy, RSI, paralysis) who cannot use traditional input devices comfortably or at all
- **Presenters** who need to advance slides, control media, or interact with demos from across the room
- **Professionals in sterile/messy environments** (surgeons, chefs, mechanics) who cannot touch devices with their hands
- **Anyone with temporary injuries** (broken arm, carpal tunnel flare-up) who needs a hands-free alternative

Existing gesture-control solutions are either:
- **Expensive hardware** (Leap Motion, Tobii eye trackers, specialized cameras)
- **Proprietary ecosystems** (tied to specific apps or OSes)
- **Unreliable** (Kinect-era gesture recognition had high error rates)
- **Too complex** (trying to replace the entire mouse with hand tracking)

The insight is that you don't need to replace the mouse — you need **5–10 high-confidence gestures mapped to high-value actions**. A small, reliable gesture vocabulary is more useful than an unreliable large one.

---

## 2. Hypothesis

> A standard webcam combined with **MediaPipe hand landmark extraction** and **rule-based gesture classification** (no ML training required) can reliably detect **8–10 distinct hand gestures** and map them to system-level actions (scroll, click, volume, media control, presentation navigation) with **> 95% accuracy** and **< 100ms latency** — entirely on a laptop CPU.

If this hypothesis holds, it validates:
- That gesture control can be practical with zero training data
- The MediaPipe landmark pipeline (shared with RFC-001 and RFC-002)
- A standalone accessibility tool that is immediately useful

---

## 3. Relationship to RFC-001 and RFC-002

This RFC shares infrastructure with the Saarathi family but takes a **different application direction**:

| Component                 | RFC-003 (this) | RFC-002 (Fingerspelling) | RFC-001 (Full) |
|---------------------------|:--------------:|:------------------------:|:--------------:|
| Webcam capture module     | ✓ Build        | ✓ Reuse                  | ✓ Reuse        |
| MediaPipe landmarks       | ✓ Build        | ✓ Reuse                  | ✓ Reuse        |
| Normalization pipeline    | ✓ Build (lite) | ✓ Extend                 | ✓ Extend       |
| Feature engineering       | Partial        | ✓ Full                   | ✓ Full         |
| ML classifier (MLP)       | Not needed     | ✓ Build                  | ✓ Reuse        |
| Rule-based classifier     | ✓ Build        | —                        | —              |
| Latency instrumentation   | ✓ Build        | ✓ Reuse                  | ✓ Reuse        |
| OS-level action dispatch  | ✓ Build (new)  | —                        | —              |

> **Key difference**: This RFC uses **rule-based classification** (finger states + geometric rules) instead of a trained ML model. This means zero training data, zero training time, and deterministic behavior — at the cost of being limited to gestures that are geometrically unambiguous.

---

## 4. POC Scope

### 4.1 In Scope (Must Have)

| # | Requirement                              | Success Metric                              |
|---|------------------------------------------|---------------------------------------------|
| 1 | Webcam-based hand landmark extraction    | Stable 21-point tracking, single hand       |
| 2 | 8 core gesture recognition (rule-based)  | > 95% accuracy per gesture in live testing  |
| 3 | OS-level action dispatch (macOS primary) | Actions execute reliably on trigger         |
| 4 | Gesture hold vs. gesture tap distinction | Hold = continuous action, tap = single fire |
| 5 | "Idle" state detection                   | No false triggers when hand is resting      |
| 6 | Real-time inference loop                 | Per-frame latency p95 < 100ms              |
| 7 | Visual feedback overlay                  | Show hand skeleton + detected gesture name  |
| 8 | Latency instrumentation                  | Per-stage timing logged (p50/p95)           |
| 9 | Configurable gesture → action mapping    | YAML/JSON config file for remapping         |

### 4.2 Nice to Have (Stretch)

| # | Requirement                              | Notes                                       |
|---|------------------------------------------|---------------------------------------------|
| 1 | Two-gesture combos                       | e.g., pinch + swipe = zoom                  |
| 2 | Gesture-to-keyboard-shortcut bridge      | Map any gesture to any key combo            |
| 3 | macOS menu bar integration               | Tray icon with enable/disable toggle        |
| 4 | Per-app gesture profiles                 | Different mappings for Keynote vs. YouTube  |
| 5 | Swipe gestures (directional motion)      | Left/right/up/down hand movement            |

### 4.3 Out of Scope (Explicitly Deferred)

- Full mouse cursor replacement (pointer control via hand)
- Multi-hand gesture detection
- Cross-platform support (Linux/Windows) beyond basic testing
- Mobile/tablet gesture control
- Voice + gesture multimodal input
- Sign language recognition (→ RFC-001, RFC-002)
- App Store / distribution packaging

---

## 5. Architecture

### 5.1 Pipeline Overview

```
┌──────────┐    ┌──────────────┐    ┌──────────────┐    ┌───────────┐    ┌──────────┐
│  Webcam   │───▶│  MediaPipe   │───▶│  Finger      │───▶│  Gesture  │───▶│    OS    │
│  (30fps)  │    │    Hands     │    │  State Calc  │    │  Matcher  │    │  Action  │
└──────────┘    └──────────────┘    └──────────────┘    └───────────┘    └──────────┘
     │                │                     │                  │              │
   ~0ms            <50ms                  <2ms              <1ms          <10ms
                                                                    ─────────────
                                                              Total: <60–100ms
```

### 5.2 Stage Breakdown

#### Stage 1: Frame Capture
- **Source**: OpenCV `VideoCapture` (webcam, 30 fps)
- **Output**: BGR frame
- **Latency budget**: ~0ms (async read)

#### Stage 2: Landmark Extraction
- **Library**: MediaPipe Hands
- **Configuration**: `max_num_hands=1`, `min_detection_confidence=0.7`, `min_tracking_confidence=0.5`
- **Output per frame**: 21 landmarks × (x, y, z) = 63 floats + handedness
- **Latency budget**: < 50ms

#### Stage 3: Finger State Calculation

Instead of the full normalization + feature engineering pipeline from RFC-001/002, gesture control needs only a **lightweight finger state representation**:

```
Raw Landmarks (21 × 3)
        │
        ▼
┌─────────────────────────────┐
│  1. Finger Extension State   │  For each finger: is it extended or curled?
│     Per-finger boolean       │  Compare TIP.y vs PIP.y (index–pinky)
│                              │  Thumb: compare TIP.x vs MCP.x
└─────────────────────────────┘
        │
        ▼
┌─────────────────────────────┐
│  2. Fingertip Distances      │  Thumb-to-index distance (for pinch)
│     Key pairs only           │  Thumb-to-middle distance
└─────────────────────────────┘
        │
        ▼
┌─────────────────────────────┐
│  3. Hand Orientation         │  Palm facing camera? (z-depth of landmarks)
│     Palm direction           │  Palm up vs palm down (wrist-to-MCP vector)
└─────────────────────────────┘
        │
        ▼
  Finger State Vector: [thumb, index, middle, ring, pinky, pinch_dist, palm_dir]
```

##### Finger Extension Detection

```python
def is_finger_extended(landmarks, finger_tip, finger_pip):
    """A finger is extended if its TIP is above (lower y) its PIP joint."""
    return landmarks[finger_tip].y < landmarks[finger_pip].y

def is_thumb_extended(landmarks, handedness):
    """Thumb extension depends on handedness — compare x not y."""
    if handedness == "Right":
        return landmarks[THUMB_TIP].x < landmarks[THUMB_MCP].x
    else:
        return landmarks[THUMB_TIP].x > landmarks[THUMB_MCP].x

# Finger state = [thumb, index, middle, ring, pinky]
# Example: [False, True, True, False, False] = peace sign / V
```

> **Why rule-based?** The 8 core gestures are defined by which fingers are up/down and whether specific fingertips are touching. This is a geometric truth that doesn't require statistical learning. An MLP would be overkill and add unnecessary complexity.

#### Stage 4: Gesture Matching

A gesture is a **named finger state pattern** with optional additional constraints:

```python
GESTURE_DEFINITIONS = {
    "open_palm":    {"fingers": [1, 1, 1, 1, 1], "extra": None},
    "fist":         {"fingers": [0, 0, 0, 0, 0], "extra": None},
    "point_up":     {"fingers": [0, 1, 0, 0, 0], "extra": None},
    "peace":        {"fingers": [0, 1, 1, 0, 0], "extra": None},
    "thumbs_up":    {"fingers": [1, 0, 0, 0, 0], "extra": "palm_facing_side"},
    "thumbs_down":  {"fingers": [1, 0, 0, 0, 0], "extra": "palm_facing_side_inverted"},
    "pinch":        {"fingers": None,              "extra": "thumb_index_close"},
    "three":        {"fingers": [0, 1, 1, 1, 0], "extra": None},
}
```

##### Matching Logic

```python
def match_gesture(finger_states, landmarks, handedness):
    """Match current hand state to a named gesture."""
    for gesture_name, definition in GESTURE_DEFINITIONS.items():
        if definition["fingers"] is not None:
            if finger_states != definition["fingers"]:
                continue

        if definition["extra"] == "thumb_index_close":
            dist = distance(landmarks[THUMB_TIP], landmarks[INDEX_TIP])
            if dist > PINCH_THRESHOLD:
                continue
        
        if definition["extra"] == "palm_facing_side":
            if not is_palm_sideways(landmarks):
                continue

        return gesture_name

    return "unknown"
```

> **No softmax, no probabilities** — gesture matching is binary. Either the finger state matches or it doesn't. This gives us deterministic, explainable behavior.

#### Stage 5: Gesture Stabilization

Same problem as RFC-002 but simpler — we need to avoid:
- Flickering between gestures during transitions
- Accidental triggers during natural hand movement

```python
# Parameters
HOLD_FRAMES_TAP = 4              # ~0.13 sec at 30fps — quick tap gestures
HOLD_FRAMES_CONTINUOUS = 2       # ~0.07 sec — for hold-to-repeat actions
COOLDOWN_FRAMES = 10             # ~0.33 sec — prevent double-triggers
IDLE_TRANSITION_FRAMES = 3       # Frames of "unknown" before resetting

class GestureStabilizer:
    def __init__(self):
        self.current_gesture = "unknown"
        self.hold_count = 0
        self.cooldown_count = 0
        self.last_triggered = None
    
    def update(self, detected_gesture):
        if self.cooldown_count > 0:
            self.cooldown_count -= 1
            return None  # In cooldown, suppress
        
        if detected_gesture == self.current_gesture:
            self.hold_count += 1
        else:
            self.current_gesture = detected_gesture
            self.hold_count = 1
        
        action_config = ACTION_MAP.get(self.current_gesture)
        if action_config is None:
            return None
        
        if action_config["mode"] == "tap":
            if self.hold_count == HOLD_FRAMES_TAP:  # Fire once
                self.cooldown_count = COOLDOWN_FRAMES
                return action_config["action"]
        
        elif action_config["mode"] == "continuous":
            if self.hold_count >= HOLD_FRAMES_CONTINUOUS:
                if self.hold_count % action_config["repeat_every"] == 0:
                    return action_config["action"]
        
        return None
```

#### Stage 6: OS Action Dispatch

The final stage translates gesture triggers into actual system actions.

##### macOS Implementation (Primary)

```python
import subprocess

def dispatch_action(action):
    """Execute a system action on macOS."""
    ACTIONS = {
        "scroll_up":      lambda: pyautogui.scroll(3),
        "scroll_down":    lambda: pyautogui.scroll(-3),
        "volume_up":      lambda: press_key("volume_up"),
        "volume_down":    lambda: press_key("volume_down"),
        "play_pause":     lambda: press_key("play_pause"),
        "next_slide":     lambda: press_key("right"),
        "prev_slide":     lambda: press_key("left"),
        "screenshot":     lambda: press_keys("cmd+shift+3"),
        "tab_switch":     lambda: press_keys("cmd+tab"),
        "brightness_up":  lambda: press_key("brightness_up"),
        "brightness_down":lambda: press_key("brightness_down"),
    }
    
    handler = ACTIONS.get(action)
    if handler:
        handler()
```

##### Cross-Platform Strategy

| Action Type       | macOS                      | Linux (stretch)        | Windows (stretch)      |
|-------------------|----------------------------|------------------------|------------------------|
| Key simulation    | `pyautogui` or `pynput`    | `pyautogui` / `xdotool`| `pyautogui`           |
| Media keys        | `osascript` / CoreAudio    | `playerctl` / `pactl`  | `pycaw` / `nircmd`    |
| Scroll            | `pyautogui.scroll()`       | `pyautogui.scroll()`   | `pyautogui.scroll()`  |
| System commands   | `subprocess` → `osascript` | `subprocess` → `dbus`  | `subprocess` → `nircmd`|

> **POC focuses on macOS** since that's the development machine. `pyautogui` gives us basic cross-platform for free; platform-specific media key handling is stretch.

---

## 6. Gesture Vocabulary

### 6.1 Core Gestures (8 — Must Have)

| # | Gesture        | Hand Shape                         | Action (Default)   | Mode       |
|---|----------------|------------------------------------|--------------------|------------|
| 1 | **Open Palm**  | All 5 fingers extended             | Play / Pause       | Tap        |
| 2 | **Fist**       | All fingers curled                 | Stop / Mute toggle | Tap        |
| 3 | **Point Up**   | Index finger only                  | Scroll Up          | Continuous |
| 4 | **Point Down** | Index finger, hand inverted        | Scroll Down        | Continuous |
| 5 | **Peace / V**  | Index + middle extended            | Next Slide         | Tap        |
| 6 | **Three**      | Index + middle + ring extended     | Previous Slide     | Tap        |
| 7 | **Thumbs Up**  | Thumb extended, palm sideways      | Volume Up          | Continuous |
| 8 | **Pinch**      | Thumb + index fingertips touching  | Click / Select     | Tap        |

### 6.2 Stretch Gestures (4 — Nice to Have)

| # | Gesture            | Hand Shape                         | Action (Default)   | Mode       |
|---|--------------------|------------------------------------|---------------------|------------|
| 9 | **Thumbs Down**    | Thumb extended, inverted           | Volume Down         | Continuous |
| 10| **L Shape**        | Thumb + index at 90°               | Screenshot          | Tap        |
| 11| **Swipe Left**     | Open palm → move hand left         | Back / Prev Tab     | Tap        |
| 12| **Swipe Right**    | Open palm → move hand right        | Forward / Next Tab  | Tap        |

> **Design principle**: Each core gesture uses a **different finger combination**, making them geometrically impossible to confuse. This is why rule-based classification works — the gestures are chosen to be maximally distinct.

### 6.3 Confusion Analysis (Pre-Designed)

| Potential Confusion | Why It Won't Happen                                    |
|---------------------|--------------------------------------------------------|
| Open Palm vs Peace  | 5 fingers up vs 2 — different finger count              |
| Fist vs Thumbs Up   | Thumbs Up requires palm sideways + thumb extended       |
| Point Up vs L Shape | L-Shape has thumb extended at 90°                       |
| Peace vs Three      | 2 fingers vs 3 — different finger count                 |
| Pinch vs Point      | Pinch requires thumb-index distance < threshold         |

> Because we chose the gestures to be distinct, the **theoretical confusion rate is 0%** for correctly detected landmarks. Real-world confusion will come from MediaPipe tracking errors, not classification ambiguity.

### 6.4 Configurable Mapping (YAML)

```yaml
# config/gestures.yaml
gestures:
  open_palm:
    action: play_pause
    mode: tap
    hold_frames: 4

  fist:
    action: mute_toggle
    mode: tap
    hold_frames: 4

  point_up:
    action: scroll_up
    mode: continuous
    hold_frames: 2
    repeat_every: 3          # Fire every 3 frames while held

  point_down:
    action: scroll_down
    mode: continuous
    hold_frames: 2
    repeat_every: 3

  peace:
    action: next_slide
    mode: tap
    hold_frames: 4

  three:
    action: prev_slide
    mode: tap
    hold_frames: 4

  thumbs_up:
    action: volume_up
    mode: continuous
    hold_frames: 2
    repeat_every: 5

  pinch:
    action: click
    mode: tap
    hold_frames: 3

# Profiles (stretch)
profiles:
  default: *gestures
  keynote:
    open_palm:
      action: start_slideshow
    peace:
      action: next_slide
    three:
      action: prev_slide
    fist:
      action: end_slideshow
```

---

## 7. Latency Budget & Measurement

### 7.1 Target Latency Breakdown

| Stage                  | Budget (ms) | Measurement Point            |
|------------------------|-------------|------------------------------|
| Frame capture          | 0–5         | `t_capture`                  |
| Landmark extraction    | 30–50       | `t_landmarks - t_capture`    |
| Finger state calc      | 1–2         | `t_fingers - t_landmarks`    |
| Gesture matching       | < 1         | `t_gesture - t_fingers`      |
| Stabilization          | < 1         | `t_stable - t_gesture`       |
| OS action dispatch     | 5–10        | `t_action - t_stable`        |
| **Total (p95 target)** | **< 100**   | `t_action - t_capture`       |

> **Why tighter than RFC-001/002?** Device control must feel instant. A 300ms delay between a gesture and a scroll action feels sluggish. Sub-100ms makes the gesture feel like a direct manipulation.

### 7.2 Measurement Protocol

```python
timings = {
    "capture": [],
    "landmarks": [],
    "finger_state": [],
    "gesture_match": [],
    "stabilization": [],
    "dispatch": [],
    "end_to_end": [],
}
# Log every frame, report p50/p95 every 30 seconds
```

Report format:

```
[LATENCY] Last 30s — Capture: 2ms | Landmarks: 38ms | Fingers: 1ms |
          Match: <1ms | Stab: <1ms | Dispatch: 7ms | E2E p50: 49ms p95: 68ms
```

---

## 8. Evaluation Plan

### 8.1 Gesture Recognition Accuracy

| Metric                    | Target   | Notes                                      |
|---------------------------|----------|--------------------------------------------|
| Per-gesture accuracy      | > 95%    | 50 test presentations per gesture          |
| Overall accuracy          | > 95%    | Across all 8 gestures                      |
| False positive rate       | < 2%     | Triggers when no gesture intended           |
| False negative rate       | < 5%     | Gesture performed but not detected          |
| Confusion rate            | < 1%     | Wrong gesture detected                     |

### 8.2 Action Reliability

| Metric                   | Target           | Method                                |
|--------------------------|------------------|---------------------------------------|
| Action success rate      | > 98%            | OS action executes when gesture fires |
| Double-trigger rate      | < 1%             | Same tap gesture fires twice          |
| Continuous action smooth | No stutter       | Scroll/volume feels continuous        |
| Idle false trigger       | 0 per minute     | Hands resting, no actions fire        |

### 8.3 Scenario Tests

| Scenario                              | Gestures Used            | Success Criteria                    |
|---------------------------------------|--------------------------|-------------------------------------|
| Navigate a 20-slide presentation      | Peace (next), Three (prev)| All 20 slides navigated correctly  |
| Scroll through a long web article     | Point Up, Point Down     | Smooth scroll, no false triggers    |
| Adjust volume during a video          | Thumbs Up, Fist (mute)  | Volume changes, mute toggles        |
| Play/pause a YouTube video            | Open Palm                | Toggles play/pause 10/10 times     |
| Mixed workflow (browse → present)     | All gestures             | All actions fire correctly          |

### 8.4 Environment Matrix

| Condition              | Test? | Notes                                 |
|------------------------|-------|---------------------------------------|
| Normal indoor light    | Yes   | Baseline                              |
| Dim light              | Yes   | Lamp only                             |
| Bright backlight       | Yes   | Window behind user                    |
| Cluttered background   | Yes   | Other people, objects                 |
| Sitting at desk (~60cm)| Yes   | Primary use case                      |
| Standing (~1m away)    | Yes   | Presentation mode                     |
| Slight angle           | Yes   | Not facing camera directly            |

---

## 9. Technical Risks & Mitigations

| # | Risk                                     | Likelihood | Impact | Mitigation                                         |
|---|------------------------------------------|------------|--------|-----------------------------------------------------|
| 1 | Natural hand rest triggers gestures      | High       | High   | Require intentional "activation zone" or explicit idle detection (no hand / below frame) |
| 2 | Thumbs up ambiguous with fist (thumb)    | Medium     | Medium | Add palm orientation check — thumbs up requires sideways palm |
| 3 | pyautogui blocked by OS permissions      | Medium     | High   | Document Accessibility permission setup; test on first run |
| 4 | Point Up vs Point Down detection         | Medium     | Medium | Use hand orientation (wrist above/below fingertips), not just index finger |
| 5 | Continuous actions too fast / too slow    | Medium     | Low    | Make `repeat_every` configurable; tune per action type |
| 6 | MediaPipe drops tracking during fast move| Low        | Medium | Require gesture hold, not instant detection; recovers next frame |
| 7 | Multiple people visible in webcam        | Low        | Low    | `max_num_hands=1` + take nearest/largest hand |
| 8 | Pinch threshold varies by hand size      | Medium     | Medium | Normalize pinch distance by palm size (same as RFC-001 scale normalization) |

---

## 10. Open Design Questions

| # | Question                                                               | How to Answer                                   |
|---|------------------------------------------------------------------------|------------------------------------------------|
| 1 | Should there be an "activation gesture" to enter control mode?         | Test with always-on vs. activation (e.g., wave to start) |
| 2 | What is the ideal HOLD_FRAMES for tap gestures?                        | User test: sweep 2–8 frames, find sweet spot    |
| 3 | Is `repeat_every` better as frames or as a time interval?              | Compare frame-based vs. timer-based repeat       |
| 4 | Does palm orientation detection work reliably with MediaPipe z-depth?  | Test thumbs up/down, log z-values               |
| 5 | Should Point Down be a separate gesture or Point Up + hand flip?       | Test both approaches, measure confusion rate     |
| 6 | Is pyautogui sufficient or do we need pynput for media keys?           | Test media key simulation on macOS               |
| 7 | How far from the camera can gestures reliably work?                    | Test at 30cm, 60cm, 100cm, 150cm intervals      |

---

## 11. Technology Stack

| Component          | Choice                  | Rationale                                       |
|--------------------|-------------------------|-------------------------------------------------|
| Language           | Python 3.10+            | MediaPipe support, fast iteration                |
| Landmark engine    | MediaPipe Hands (0.10+) | Real-time, CPU-only, shared with RFC-001/002    |
| Camera             | OpenCV                  | Webcam access, frame processing                  |
| Key simulation     | pyautogui + pynput      | Cross-platform key/mouse/media control           |
| macOS extras       | subprocess → osascript  | Media keys, brightness, system commands          |
| Config format      | YAML                    | Human-readable gesture mapping                   |
| UI (minimal)       | OpenCV window overlay   | Show hand skeleton + detected gesture            |

> **No ML framework required**. No PyTorch, no training loop, no dataset. This is pure geometry + engineering.

---

## 12. Project Structure (Proposed)

```
saarathi/
├── RFC-001-SAARATHI-POC.md
├── RFC-002-SAARATHI-FINGERSPELLING.md
├── RFC-003-SAARATHI-GESTURE-CONTROL.md   ← this document
├── README.md
├── requirements.txt
├── pyproject.toml
│
├── src/
│   ├── __init__.py
│   ├── capture/
│   │   ├── __init__.py
│   │   ├── webcam.py                 # Frame capture (shared)
│   │   └── landmarks.py             # MediaPipe wrapper (shared)
│   │
│   ├── preprocessing/
│   │   ├── __init__.py
│   │   ├── normalize.py             # Shared with RFC-001/002
│   │   └── features.py              # Shared with RFC-001/002
│   │
│   ├── gestures/                     # NEW — gesture control specific
│   │   ├── __init__.py
│   │   ├── finger_state.py          # Finger extension detection
│   │   ├── gesture_matcher.py       # Rule-based gesture matching
│   │   ├── stabilizer.py            # Hold detection, cooldown
│   │   └── definitions.py           # Gesture definitions registry
│   │
│   ├── actions/                      # NEW — OS action dispatch
│   │   ├── __init__.py
│   │   ├── dispatcher.py            # Action router
│   │   ├── macos.py                 # macOS-specific actions
│   │   └── keys.py                  # Key simulation helpers
│   │
│   ├── inference/
│   │   ├── __init__.py
│   │   └── pipeline.py              # Real-time loop (adapted)
│   │
│   └── utils/
│       ├── __init__.py
│       ├── timing.py                # Latency instrumentation (shared)
│       └── config.py                # Config loader (YAML)
│
├── config/
│   ├── gestures.yaml                # Default gesture → action mapping
│   ├── gestures_keynote.yaml        # Keynote presentation profile
│   └── gestures_media.yaml          # Media playback profile
│
├── scripts/
│   ├── run_gesture_control.py       # Main entry point
│   ├── calibrate.py                 # Interactive gesture testing
│   └── test_actions.py              # Verify OS actions work
│
├── notebooks/
│   └── 01_gesture_exploration.ipynb # Visualize finger states, thresholds
│
├── experiments/
│   └── logs/                         # Session logs, latency data
│
└── tests/
    ├── test_finger_state.py
    ├── test_gesture_matcher.py
    ├── test_stabilizer.py
    └── test_dispatcher.py
```

---

## 13. Milestones & Schedule

### Week 1: Core Pipeline + 8 Gestures Working

| Task                                   | Deliverable                              |
|----------------------------------------|------------------------------------------|
| Set up project, deps, MediaPipe        | Working webcam → landmarks display       |
| Implement finger state detection       | `finger_state.py` with tests             |
| Define 8 gesture patterns              | `definitions.py`, `gesture_matcher.py`   |
| Implement gesture stabilizer           | `stabilizer.py` — tap + continuous modes |
| Implement OS action dispatch (macOS)   | `dispatcher.py`, `macos.py`, `keys.py`   |
| Wire full pipeline                     | `run_gesture_control.py` — gesture → action |
| Test all 8 gestures live               | > 90% accuracy on first pass             |
| Latency instrumentation                | Per-stage timing, p50/p95 report         |

**Exit criteria**: All 8 gestures detected and dispatching OS actions, < 100ms p95, low false-trigger rate.

### Week 2: Polish + Robustness + Config

| Task                                   | Deliverable                              |
|----------------------------------------|------------------------------------------|
| Tune stabilization parameters          | Optimal hold frames, cooldowns           |
| Handle edge cases (idle, transition)   | No false triggers during normal use      |
| Implement YAML config loader           | Swappable gesture profiles               |
| Add visual overlay (skeleton + label)  | OpenCV overlay showing detected gesture  |
| Scenario testing (presentation, media) | All 5 scenarios pass                     |
| Environment robustness testing         | Document performance across conditions   |
| Build calibration script               | Interactive: "show me a thumbs up"       |
| Document findings + open questions     | Answers to Section 10                    |
| Record demo video                      | Presentation + media control demo        |

**Exit criteria**: Reliable gesture control for presentations and media, configurable mappings, documented performance.

### Stretch (Remaining Time)

- Swipe gestures (directional hand movement)
- Two-gesture combos (e.g., pinch + drag)
- Per-app profiles
- Menu bar integration (macOS)
- Basic cross-platform testing (Linux)

---

## 14. Success Criteria (POC "Done" Definition)

The POC is **successful** if all of the following are demonstrated:

- [ ] 8 distinct gestures recognized with > 95% accuracy
- [ ] Each gesture triggers the correct OS action
- [ ] No perceptible lag (< 100ms end-to-end, p95)
- [ ] Zero false triggers per minute when hands are resting/idle
- [ ] Tap gestures don't double-fire
- [ ] Continuous gestures (scroll, volume) feel smooth
- [ ] Navigate a 20-slide presentation using only gestures
- [ ] Control media playback (play/pause, volume) using gestures
- [ ] Gesture → action mapping is configurable via YAML
- [ ] Works in a normal indoor setting (desk + standing)
- [ ] Calibration script helps new users test their gestures

---

## 15. Learning Objectives (Personal)

| Concept                    | Where You'll Learn It                          |
|----------------------------|------------------------------------------------|
| MediaPipe hand tracking    | Core of the entire pipeline                    |
| Geometric reasoning        | Finger extension detection, palm orientation   |
| State machine design       | Gesture stabilization, tap vs. hold modes      |
| OS-level automation        | pyautogui, pynput, osascript                   |
| Real-time system design    | Frame-rate management, async dispatch          |
| Configuration design       | YAML profiles, runtime-swappable mappings      |
| Edge case handling         | Idle detection, transitions, false triggers    |
| User experience for input  | Latency sensitivity, feedback loops            |

---

## 16. Why This RFC Stands Alone

Unlike RFC-002 (Fingerspelling), which is explicitly Phase 0 of RFC-001 (Sign Language), this RFC is a **parallel, independent product** that happens to share infrastructure:

```
                    ┌─────────────────┐
                    │  Shared infra   │
                    │  (capture,      │
                    │   landmarks,    │
                    │   timing)       │
                    └────────┬────────┘
                             │
              ┌──────────────┼──────────────┐
              │              │              │
    ┌─────────▼──────┐ ┌────▼─────┐ ┌──────▼───────┐
    │  RFC-003       │ │ RFC-002  │ │  RFC-001     │
    │  Gesture Ctrl  │ │ Finger-  │ │  Full Sign   │
    │  (standalone)  │ │ spelling │ │  Language    │
    │                │ │ (Phase 0)│ │  (ultimate)  │
    └────────────────┘ └──────────┘ └──────────────┘
      Rule-based        MLP           MLP + LSTM
      No training       Training      Training
      OS actions        Text output   TTS output
      1–2 weeks         2–3 weeks     4–6 weeks
```

It's the fastest to ship, the most fun to demo, and a good way to validate the MediaPipe pipeline before investing in ML-heavy work.

---

## Appendix A: Finger Landmark Reference

```
        8   12  16  20        ← TIP (fingertips)
        |   |   |   |
        7   11  15  19        ← DIP
        |   |   |   |
        6   10  14  18        ← PIP  ← extension check: TIP.y < PIP.y
        |   |   |   |
  4     5   9   13  17        ← MCP
  |      \  |  /   /
  3       +-+-+---+
  |       |
  2       |                   ← Thumb: TIP.x vs MCP.x (handedness-aware)
  |       |
  1       0                   ← WRIST

Finger indices:
  Thumb:  landmarks 1–4   (TIP=4,  IP=3,  MCP=2, CMC=1)
  Index:  landmarks 5–8   (TIP=8,  DIP=7, PIP=6, MCP=5)
  Middle: landmarks 9–12  (TIP=12, DIP=11,PIP=10,MCP=9)
  Ring:   landmarks 13–16 (TIP=16, DIP=15,PIP=14,MCP=13)
  Pinky:  landmarks 17–20 (TIP=20, DIP=19,PIP=18,MCP=17)
```

---

## Appendix B: macOS Permissions Setup

For `pyautogui` and `pynput` to simulate key presses on macOS, the terminal (or Python process) needs **Accessibility permissions**:

```
System Settings → Privacy & Security → Accessibility
  → Add: Terminal.app (or iTerm, VS Code, etc.)
```

Without this, key simulation will silently fail. The POC should detect this on first run and prompt the user.

---

## Appendix C: References

- [MediaPipe Hands Documentation](https://developers.google.com/mediapipe/solutions/vision/hand_landmarker)
- [pyautogui Documentation](https://pyautogui.readthedocs.io/)
- [pynput Documentation](https://pynput.readthedocs.io/)
- [Hand Gesture Recognition with MediaPipe (Google AI Blog)](https://ai.googleblog.com/2019/08/on-device-real-time-hand-tracking-with.html)
- RFC-001: Saarathi — Real-Time Sign Language to Speech POC
- RFC-002: Saarathi — Real-Time Fingerspelling Recognition
