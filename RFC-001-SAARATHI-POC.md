# RFC-001: Saarathi (सारथि) — Real-Time Sign Language to Speech POC

| Field          | Value                                      |
| -------------- | ------------------------------------------ |
| **Status**     | DRAFT                                      |
| **Author**     | —                                          |
| **Created**    | 2026-02-06                                 |
| **Target**     | POC / Feasibility Validation               |
| **Timeline**   | 4–6 weeks                                  |

---

## 1. Problem Statement

Approximately **70 million deaf people** worldwide use sign language as their primary communication method. In India alone, there are an estimated **18 million deaf/hard-of-hearing individuals**, many of whom use Indian Sign Language (ISL). Communication with hearing people who don't know sign language remains a daily friction point — at hospitals, banks, shops, public transport, and workplaces.

Current assistive tools are either:
- **Expensive** (specialized hardware)
- **Offline-only** (pre-recorded phrase books)
- **Too slow** (type-to-speech apps)
- **Not Indian-language aware**

There is no widely available, real-time, sign-to-speech system that works affordably on commodity hardware.

---

## 2. Hypothesis

> A lightweight pipeline of **camera → hand/pose landmark extraction → temporal classification → text-to-speech** can translate a constrained vocabulary of sign language gestures into spoken words in **under 300ms**, running entirely on a laptop with a webcam — no cloud, no GPU server, no specialized hardware.

If this hypothesis holds, it validates a path toward:
- A mobile app (phone camera)
- A smart-glasses integration (Meta Ray-Ban style)
- Multi-language TTS output (Hindi, English, regional)

---

## 3. POC Scope

### 3.1 In Scope (Must Have)

| # | Requirement                              | Success Metric                          |
|---|------------------------------------------|-----------------------------------------|
| 1 | Webcam-based hand landmark extraction    | Stable 21-point tracking per hand       |
| 2 | Two-hand support                         | Detect and encode both hands per frame  |
| 3 | 20–50 word vocabulary (ASL to start)     | Labeled dataset collected and versioned |
| 4 | Frame-level classifier (MLP baseline)    | >85% validation accuracy on 20 words    |
| 5 | Temporal classifier (LSTM/GRU/1D-Conv)   | Reduced flicker vs. frame-level model   |
| 6 | Prediction smoothing                     | Stable output within 5–10 frames        |
| 7 | Real-time inference loop                 | End-to-end p95 < 300ms                  |
| 8 | Text-to-speech output                    | Audible spoken word on stable prediction|
| 9 | Latency instrumentation                  | Per-stage timing logged (p50/p95)       |
| 10| Environment robustness testing           | Works in normal + dim indoor light      |

### 3.2 Out of Scope (Explicitly Deferred)

- Full ASL / ISL vocabulary
- Sentence-level or grammar-aware translation
- Production mobile app
- Meta glasses integration
- Cloud infrastructure / APIs
- Multi-user real-time communication
- Non-manual markers (facial expressions, mouth shapes)

---

## 4. Architecture

### 4.1 Pipeline Overview

```
┌──────────┐    ┌──────────────┐    ┌──────────────┐    ┌───────────┐    ┌─────┐
│  Webcam   │───▶│  MediaPipe   │───▶│  Classifier  │───▶│ Smoothing │───▶│ TTS │
│  (30fps)  │    │  Hands+Pose  │    │  (MLP→LSTM)  │    │  + Gate   │    │     │
└──────────┘    └──────────────┘    └──────────────┘    └───────────┘    └─────┘
     │                │                     │                  │              │
   ~0ms            <50ms                 <30ms             <10ms          <100ms
                                                                    ─────────────
                                                              Total: <200–300ms
```

### 4.2 Stage Breakdown

#### Stage 1: Frame Capture
- **Source**: OpenCV `VideoCapture` (webcam, 30 fps)
- **Output**: BGR frame
- **Latency budget**: ~0ms (async read)

#### Stage 2: Landmark Extraction
- **Library**: MediaPipe Hands (+ optionally MediaPipe Pose for upper body)
- **Output per frame**:
  - Left hand: 21 landmarks × (x, y, z) = 63 floats
  - Right hand: 21 landmarks × (x, y, z) = 63 floats
  - (Optional) Pose: 33 landmarks × (x, y, z) = 99 floats
- **Total raw feature vector**: 126–225 floats per frame
- **Latency budget**: < 50ms

#### Stage 3: Preprocessing / Normalization

This is **the most critical engineering decision** in the entire pipeline. Raw landmarks are sensitive to:
- **Distance from camera** (scale)
- **Position in frame** (translation)
- **Hand orientation** (rotation)
- **Person-to-person variation** (hand size)

##### Proposed Normalization Pipeline

```
Raw Landmarks (21 × 3 per hand)
        │
        ▼
┌─────────────────────────┐
│  1. Translation          │  Subtract wrist (landmark 0) from all points
│     Origin = wrist       │  → position-invariant
└─────────────────────────┘
        │
        ▼
┌─────────────────────────┐
│  2. Scale                │  Divide all coords by distance(wrist, middle_MCP)
│     Unit = palm size     │  → scale-invariant (hand size, camera distance)
└─────────────────────────┘
        │
        ▼
┌─────────────────────────┐
│  3. (Optional) Rotation  │  Align palm plane to canonical orientation
│     Canonical orient.    │  → rotation-invariant (harder, may not be needed)
└─────────────────────────┘
        │
        ▼
┌─────────────────────────┐
│  4. Feature Engineering  │  Compute derived features:
│     - Fingertip angles   │  - angle between finger segments
│     - Inter-finger dist  │  - distances between fingertips
│     - Curl ratios        │  - finger curl (tip-to-MCP distance / segment length)
│     - Hand separation    │  - distance between left and right wrist (two-hand)
└─────────────────────────┘
        │
        ▼
  Normalized Feature Vector
```

> **Open question**: Is rotation normalization necessary for a 20-word vocabulary, or does training data augmentation cover it?

##### Feature Vector Design (Per Frame)

| Feature Group          | Dimensions | Notes                              |
|------------------------|------------|------------------------------------|
| Normalized landmarks L | 63         | 21 × 3, wrist-relative, scaled    |
| Normalized landmarks R | 63         | 21 × 3, wrist-relative, scaled    |
| Finger angles L        | 20         | 4 angles × 5 fingers              |
| Finger angles R        | 20         | 4 angles × 5 fingers              |
| Fingertip distances    | 10         | Pairwise tips per hand             |
| Curl ratios            | 10         | 5 per hand                         |
| Two-hand features      | 5          | Wrist distance, relative position  |
| Hand presence flags    | 2          | Is left/right detected? (0 or 1)  |
| **Total**              | **~193**   | Per frame                          |

> **Design principle**: Engineered features (angles, curls) encode *gesture semantics* better than raw coordinates. They also reduce the model's burden of learning spatial geometry.

#### Stage 4: Classification

##### Phase A — Frame-Level Baseline (MLP)

```
Input:  193-dim feature vector (single frame)
        │
        ▼
  Dense(256, ReLU) → BatchNorm → Dropout(0.3)
        │
        ▼
  Dense(128, ReLU) → BatchNorm → Dropout(0.3)
        │
        ▼
  Dense(num_classes, Softmax)
        │
        ▼
Output: class probabilities
```

- **Purpose**: Validate that landmarks carry enough signal
- **Target**: > 85% validation accuracy, 20 words
- **Weakness**: No temporal context → flickering predictions

##### Phase B — Temporal Model (LSTM / GRU)

```
Input:  Sequence of T frames → (T, 193) tensor
        │
        ▼
  LSTM(128, return_sequences=False) or GRU(128)
        │
        ▼
  Dense(64, ReLU) → Dropout(0.3)
        │
        ▼
  Dense(num_classes, Softmax)
        │
        ▼
Output: class probabilities (one prediction per sequence)
```

- **Sequence window T**: 15–30 frames (0.5–1.0 sec at 30fps)
- **Purpose**: Capture motion trajectory, reduce flicker
- **Target**: Higher real-world accuracy, smoother predictions

##### Phase C — (Stretch) 1D Temporal Convolution

```
Input:  (T, 193)
        │
        ▼
  Conv1D(64, kernel=5) → ReLU → BatchNorm
        │
        ▼
  Conv1D(128, kernel=3) → ReLU → BatchNorm
        │
        ▼
  GlobalAveragePooling1D
        │
        ▼
  Dense(num_classes, Softmax)
```

- **Advantage**: Potentially faster inference than LSTM (parallelizable)
- **When**: Only if LSTM latency is too high

#### Stage 5: Prediction Smoothing & Speech Gate

Raw model output will flicker. The smoothing layer is **essential** for usable output.

##### Smoothing Strategy

```python
# Exponential Moving Average on logits
smoothed_logits = alpha * new_logits + (1 - alpha) * prev_smoothed_logits
# alpha = 0.3–0.5 (tunable)

# Majority vote buffer (alternative / complementary)
prediction_buffer = deque(maxlen=10)  # last 10 predictions
stable_prediction = mode(prediction_buffer)
```

##### Speech Gate Logic

```python
# Only speak when:
# 1. Confidence exceeds threshold
# 2. Prediction is stable for N consecutive frames
# 3. Cooldown period has elapsed since last speech

CONFIDENCE_THRESHOLD = 0.75
STABILITY_FRAMES = 8          # ~0.27 sec at 30fps
COOLDOWN_MS = 1500            # Don't repeat same word for 1.5s

if (
    max_confidence >= CONFIDENCE_THRESHOLD
    and stable_for >= STABILITY_FRAMES
    and (now - last_speech_time) >= COOLDOWN_MS
    and predicted_word != last_spoken_word  # or cooldown expired
):
    speak(predicted_word)
    last_spoken_word = predicted_word
    last_speech_time = now
```

> **Open question**: Should we add an explicit "idle / no sign" class to prevent false triggers when the user isn't signing?

#### Stage 6: Text-to-Speech

- **Engine**: `pyttsx3` (offline, cross-platform) or macOS `say` command
- **Latency**: ~50–150ms to start speaking
- **Non-blocking**: TTS runs in a separate thread to not block the inference loop

---

## 5. Data Strategy

### 5.1 Vocabulary Selection (20 Words — Starter Set)

Priority: high-frequency, visually distinct signs that are practical for daily use.

| #  | Word     | Hands | Type    | Rationale                    |
|----|----------|-------|---------|------------------------------|
| 1  | Hello    | 1     | Static  | Universal greeting           |
| 2  | Thank you| 1     | Motion  | Politeness                   |
| 3  | Yes      | 1     | Motion  | Basic response               |
| 4  | No       | 1     | Motion  | Basic response               |
| 5  | Please   | 1     | Motion  | Politeness                   |
| 6  | Help     | 2     | Motion  | Emergency / practical        |
| 7  | Water    | 1     | Static  | Basic need                   |
| 8  | Food     | 1     | Motion  | Basic need                   |
| 9  | Stop     | 1     | Static  | Safety                       |
| 10 | Go       | 2     | Motion  | Navigation                   |
| 11 | Name     | 2     | Static  | Introduction                 |
| 12 | Good     | 1     | Motion  | Common adjective             |
| 13 | Bad      | 1     | Motion  | Common adjective             |
| 14 | Sorry    | 1     | Motion  | Politeness                   |
| 15 | Doctor   | 2     | Static  | Medical context              |
| 16 | Money    | 2     | Motion  | Transaction context          |
| 17 | Home     | 1     | Motion  | Navigation                   |
| 18 | Family   | 2     | Motion  | Personal context             |
| 19 | Pain     | 2     | Motion  | Medical context              |
| 20 | Where    | 1     | Motion  | Question word                |

### 5.2 Data Collection Plan

```
Data Collection App (built in Week 1)
        │
        ├── Prompt user: "Sign: HELLO"
        ├── Record 3–5 seconds of landmarks (not video)
        ├── Save as: data/raw/{word}/{timestamp}.json
        ├── Each sample = list of frames, each frame = landmark dict
        └── Metadata: signer_id, lighting, hand_dominance
```

**Target volumes:**

| Phase        | Words | Samples/word | Signers | Total Samples |
|--------------|-------|-------------|---------|---------------|
| Initial      | 10    | 100         | 1       | 1,000         |
| Expanded     | 20    | 150         | 1–2     | 3,000         |
| Robust       | 20    | 200+        | 2–3     | 4,000+        |

### 5.3 Data Augmentation

To compensate for single-signer data:

| Augmentation         | Method                                      | Purpose                      |
|----------------------|---------------------------------------------|------------------------------|
| Spatial jitter       | Add Gaussian noise (σ=0.01) to landmarks    | Simulate tracking noise      |
| Scale variation      | Multiply all coords by uniform(0.9, 1.1)   | Simulate distance changes    |
| Temporal stretch     | Resample sequence to ±20% length            | Simulate speed variation     |
| Mirror               | Flip left↔right hand landmarks              | Double data, handedness      |
| Dropout              | Zero out random landmarks (p=0.05)          | Robustness to tracking loss  |

---

## 6. Latency Budget & Measurement

### 6.1 Target Latency Breakdown

| Stage                  | Budget (ms) | Measurement Point            |
|------------------------|-------------|------------------------------|
| Frame capture          | 0–5         | `t_capture`                  |
| Landmark extraction    | 30–50       | `t_landmarks - t_capture`    |
| Preprocessing          | 1–5         | `t_preprocess - t_landmarks` |
| Model inference        | 10–30       | `t_inference - t_preprocess` |
| Smoothing + gate       | < 1         | `t_gate - t_inference`       |
| TTS trigger            | 50–150      | `t_speech - t_gate`          |
| **Total (p95 target)** | **< 300**   | `t_speech - t_capture`       |

### 6.2 Measurement Protocol

```python
# Instrumented in the main loop
timings = {
    "capture": [],
    "landmarks": [],
    "preprocess": [],
    "inference": [],
    "gate": [],
    "tts_trigger": [],
    "end_to_end": [],
}
# Log every frame, report p50/p95 every 30 seconds
```

Report format (printed to console periodically):

```
[LATENCY] Last 30s — Capture: 2ms | Landmarks: 38ms | Preprocess: 2ms |
          Inference: 15ms | Gate: <1ms | TTS: 82ms | E2E p50: 142ms p95: 198ms
```

---

## 7. Evaluation Plan

### 7.1 Accuracy Metrics

| Metric               | Target   | Notes                                      |
|----------------------|----------|--------------------------------------------|
| Training accuracy    | > 95%    | Sanity check (should overfit easily)       |
| Validation accuracy  | > 85%    | Held-out split from same signer            |
| Cross-signer acc.    | > 70%    | If 2+ signers available                    |
| Real-world accuracy  | > 75%    | Live webcam, natural signing, varied light |
| Confusion rate       | < 10%    | No two words confused more than 10% of time|

### 7.2 Stability Metrics

| Metric                   | Target            | Method                                |
|--------------------------|-------------------|---------------------------------------|
| Prediction settle time   | < 10 frames       | Frames from sign start to stable pred |
| False trigger rate       | < 5%              | Triggers when user is not signing     |
| Flicker rate             | < 2 changes/sec   | Prediction switches per second        |
| Repeated speech          | 0                 | Same word spoken twice in sequence    |

### 7.3 Environment Matrix

| Condition              | Test? | Notes                                 |
|------------------------|-------|---------------------------------------|
| Normal indoor light    | Yes   | Baseline                              |
| Dim light              | Yes   | Lamp only, no overhead                |
| Bright backlight       | Yes   | Window behind signer                  |
| Cluttered background   | Yes   | Bookshelves, other people             |
| Close to camera        | Yes   | ~30cm                                 |
| Far from camera        | Yes   | ~1.5m                                 |
| Slight angle           | Yes   | Not facing camera directly            |

---

## 8. Technical Risks & Mitigations

| # | Risk                                     | Likelihood | Impact | Mitigation                                         |
|---|------------------------------------------|------------|--------|-----------------------------------------------------|
| 1 | MediaPipe tracking fails in low light     | Medium     | High   | Test early (Week 1); if bad, add IR camera fallback |
| 2 | Landmarks insufficient for similar signs  | Medium     | High   | Add finger angles + curl features; increase vocab carefully |
| 3 | Single-signer model doesn't generalize    | High       | Medium | Data augmentation; collect from 2+ signers early    |
| 4 | Temporal model adds too much latency      | Low        | Medium | Use 1D-Conv instead of LSTM; profile on target HW   |
| 5 | TTS blocking the inference loop           | Low        | Medium | Run TTS in separate thread / process                |
| 6 | Two-hand signs misdetected as one hand    | Medium     | High   | Ensure MediaPipe `max_num_hands=2`; validate in Week 1 |
| 7 | Prediction flicker despite smoothing      | Medium     | Medium | Tune alpha, stability frames, confidence threshold  |
| 8 | Dynamic signs (motion) harder than static | High       | Medium | Temporal model is the answer; prioritize in Week 3–4|

---

## 9. Open Design Questions

These should be **answered during the POC**, not before:

| # | Question                                                                | How to Answer                                   |
|---|-------------------------------------------------------------------------|------------------------------------------------|
| 1 | Is rotation normalization necessary?                                    | Compare model accuracy with/without             |
| 2 | How many samples per word are actually needed?                          | Plot accuracy vs. dataset size (learning curve) |
| 3 | Is temporal modeling necessary for static signs?                        | Compare MLP vs LSTM accuracy per sign type      |
| 4 | What is the minimum confidence threshold that avoids false triggers?    | Sweep threshold, plot precision/recall          |
| 5 | Should there be an explicit "idle / no sign" class?                     | Test with and without; measure false trigger rate|
| 6 | Optimal sequence window length T?                                       | Grid search: 10, 15, 20, 30 frames              |
| 7 | Can engineered features alone match raw landmarks + deep model?         | Ablation study on feature groups                 |
| 8 | Does MediaPipe Pose (upper body) add signal for ASL?                    | Train with/without pose landmarks               |

---

## 10. Technology Stack

| Component          | Choice                  | Rationale                                       |
|--------------------|-------------------------|-------------------------------------------------|
| Language           | Python 3.10+            | ML ecosystem, MediaPipe support, fast iteration |
| Landmark engine    | MediaPipe Hands (0.10+) | Real-time, CPU-only, well-documented            |
| ML framework       | PyTorch                 | Flexibility, educational value, LSTM support     |
| Camera             | OpenCV                  | Webcam access, frame processing                  |
| TTS                | pyttsx3 / macOS `say`   | Offline, low-latency                            |
| Data format        | JSON (raw), NPZ (train) | Human-readable collection, efficient training    |
| Experiment tracking| Manual CSV + plots      | Keep simple for POC                              |
| UI (minimal)       | OpenCV window overlay   | Show landmarks, prediction, confidence, latency  |

---

## 11. Project Structure (Proposed)

```
saarathi/
├── RFC-001-SAARATHI-POC.md          ← this document
├── README.md
├── requirements.txt
├── setup.py                          (or pyproject.toml)
│
├── src/
│   ├── __init__.py
│   ├── capture/
│   │   ├── __init__.py
│   │   ├── webcam.py                 # Frame capture
│   │   └── landmarks.py             # MediaPipe wrapper
│   │
│   ├── preprocessing/
│   │   ├── __init__.py
│   │   ├── normalize.py             # Translation, scale, rotation
│   │   └── features.py              # Angles, curls, distances
│   │
│   ├── models/
│   │   ├── __init__.py
│   │   ├── mlp.py                   # Frame-level baseline
│   │   ├── lstm.py                  # Temporal model
│   │   └── conv1d.py                # 1D conv alternative
│   │
│   ├── inference/
│   │   ├── __init__.py
│   │   ├── smoother.py              # EMA + majority vote
│   │   ├── gate.py                  # Speech gate logic
│   │   └── pipeline.py             # Full real-time loop
│   │
│   ├── speech/
│   │   ├── __init__.py
│   │   └── tts.py                   # Text-to-speech wrapper
│   │
│   └── utils/
│       ├── __init__.py
│       ├── timing.py                # Latency instrumentation
│       └── config.py                # Hyperparameters, paths
│
├── data/
│   ├── raw/                          # Collected landmark sequences
│   │   ├── hello/
│   │   ├── thankyou/
│   │   └── ...
│   ├── processed/                    # Train/val splits, NPZ
│   └── vocab.json                    # Word list + metadata
│
├── scripts/
│   ├── collect_data.py              # Data collection app
│   ├── train_mlp.py                 # Train frame-level model
│   ├── train_lstm.py                # Train temporal model
│   ├── evaluate.py                  # Run evaluation suite
│   └── run_live.py                  # Full real-time demo
│
├── notebooks/
│   ├── 01_landmark_exploration.ipynb
│   ├── 02_feature_analysis.ipynb
│   ├── 03_model_comparison.ipynb
│   └── 04_latency_profiling.ipynb
│
├── experiments/
│   └── logs/                         # Training logs, metrics
│
└── tests/
    ├── test_normalize.py
    ├── test_features.py
    ├── test_smoother.py
    └── test_gate.py
```

---

## 12. Milestones & Schedule

### Week 1–2: Landmark Pipeline + Data Collection

| Task                                   | Deliverable                              |
|----------------------------------------|------------------------------------------|
| Set up project, deps, MediaPipe        | Working webcam → landmarks display       |
| Implement normalization pipeline       | `normalize.py`, `features.py` with tests |
| Build data collection script           | `collect_data.py` with prompts + saving  |
| Collect 10 words × 100 samples         | `data/raw/` populated                    |
| Test two-hand detection                | Document success/failure rate            |
| Test lighting conditions               | Document MediaPipe reliability           |

**Exit criteria**: Stable landmark tracking, 1000+ samples collected, normalization pipeline tested.

### Week 3: Frame-Level Classifier

| Task                                   | Deliverable                              |
|----------------------------------------|------------------------------------------|
| Build MLP model                        | `mlp.py`, training script                |
| Train on 10–20 words                   | >85% validation accuracy                 |
| Analyze confusion matrix               | Identify hard-to-distinguish pairs       |
| Plot learning curves                   | Accuracy vs. samples, loss vs. epochs    |
| Test with/without feature engineering  | Document impact of engineered features   |

**Exit criteria**: Working classifier with documented accuracy, understanding of which features matter.

### Week 4: Temporal Model

| Task                                   | Deliverable                              |
|----------------------------------------|------------------------------------------|
| Implement LSTM/GRU model               | `lstm.py`, training script               |
| Sequence dataset loader                | Sliding window over raw data             |
| Compare MLP vs temporal accuracy       | Side-by-side metrics                     |
| Measure inference latency              | Profile model forward pass               |
| Identify optimal window length         | Grid search results                      |

**Exit criteria**: Temporal model with measurably better stability than MLP.

### Week 5: Real-Time Loop + TTS

| Task                                   | Deliverable                              |
|----------------------------------------|------------------------------------------|
| Implement smoothing + speech gate      | `smoother.py`, `gate.py`                 |
| Implement TTS wrapper (async)          | `tts.py` with non-blocking speech        |
| Wire full pipeline                     | `pipeline.py` — camera to speech         |
| Latency instrumentation                | Per-stage timing, p50/p95 report         |
| Full system test (20 words)            | Live demo working                        |

**Exit criteria**: End-to-end demo: sign → speak, < 300ms p95, minimal flicker.

### Week 6 (Buffer / Stretch)

- Expand to 50 words if 20 works well
- Confidence thresholding + "unknown sign" class
- Environment robustness hardening
- Documentation of findings
- Record demo video

---

## 13. Success Criteria (POC "Done" Definition)

The POC is **successful** if all of the following are demonstrated:

- [ ] Sign any of 20 words in front of a webcam
- [ ] System correctly identifies the word > 75% of the time (real-world)
- [ ] System speaks the word audibly
- [ ] No perceptible lag (< 300ms end-to-end, p95)
- [ ] No repeated/flickering speech output
- [ ] Works in a normal indoor setting (not just lab-perfect conditions)
- [ ] Two-hand signs are supported
- [ ] Technical findings documented (answers to Section 9 questions)

---

## 14. Learning Objectives (Personal)

Since this POC doubles as applied ML learning:

| Concept                    | Where You'll Learn It                          |
|----------------------------|------------------------------------------------|
| Loss functions & curves    | Training MLP + LSTM, plotting convergence      |
| Overfitting & regularization| Dropout, dataset size experiments              |
| Generalization gap         | Train vs. val vs. real-world accuracy delta     |
| Feature engineering value  | Raw landmarks vs. engineered features ablation  |
| Model size vs. latency     | MLP vs LSTM vs Conv1D profiling                 |
| Temporal modeling          | Sequence windows, LSTM gating behavior          |
| Data augmentation          | Impact on accuracy with limited data            |
| Real-time ML constraints   | Latency budgeting, async design                 |

---

## 15. Future Vision (Post-POC, Not In Scope)

If the POC succeeds, the roadmap looks like:

1. **ISL vocabulary** — Expand to Indian Sign Language
2. **Mobile app** — iOS/Android with on-device inference
3. **Multi-language TTS** — Hindi, Tamil, Telugu, Kannada
4. **Sentence construction** — Sign sequence → grammatical sentence
5. **Reverse direction** — Speech → sign (avatar/animation)
6. **Smart glasses** — Meta Ray-Ban integration for ambient translation
7. **Community platform** — Sign language learning + practice

---

## Appendix A: Key Concepts Explained

### MediaPipe Hand Landmarks

MediaPipe Hands detects 21 3D landmarks per hand:

```
        8   12  16  20        ← Fingertips (TIP)
        |   |   |   |
        7   11  15  19        ← DIP (distal interphalangeal)
        |   |   |   |
        6   10  14  18        ← PIP (proximal interphalangeal)
        |   |   |   |
  4     5   9   13  17        ← MCP (metacarpophalangeal)
  |      \  |  /   /
  3       +-+-+---+
  |       |
  2       |                   ← Thumb CMC, MCP, IP, TIP = 1,2,3,4
  |       |
  1       0                   ← WRIST = 0
```

Each landmark has `(x, y, z)` in normalized image coordinates (0–1 for x,y; z is relative depth).

### Finger Curl Ratio

```
curl_ratio = distance(TIP, MCP) / (len(MCP→PIP) + len(PIP→DIP) + len(DIP→TIP))
```

- Fully extended finger: curl ≈ 1.0
- Fully curled finger: curl ≈ 0.2–0.3

### Exponential Moving Average (EMA)

```
smoothed_t = α × raw_t + (1 − α) × smoothed_{t-1}
```

- Higher α (0.7–0.9): more responsive, more noise
- Lower α (0.1–0.3): smoother, more lag

For this POC, α = 0.3–0.5 on the logit vector is a good starting point.

---

## Appendix B: References

- [MediaPipe Hands Documentation](https://developers.google.com/mediapipe/solutions/vision/hand_landmarker)
- [WLASL: Word-Level ASL Dataset](https://dxli94.github.io/WLASL/)
- [Sign Language Recognition using MediaPipe (survey)](https://arxiv.org/abs/2110.15455)
- [ASL Citizen Dataset](https://www.microsoft.com/en-us/research/project/asl-citizen/)
- [Real-Time Hand Gesture Recognition (2023)](https://arxiv.org/abs/2309.11510)
