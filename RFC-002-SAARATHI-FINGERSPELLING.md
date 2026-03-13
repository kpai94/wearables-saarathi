# RFC-002: Saarathi (सारथि) — Real-Time Fingerspelling Recognition

| Field          | Value                                      |
| -------------- | ------------------------------------------ |
| **Status**     | DRAFT                                      |
| **Author**     | —                                          |
| **Created**    | 2026-02-06                                 |
| **Target**     | POC / Feasibility Validation               |
| **Timeline**   | 2–3 weeks                                  |
| **Depends on** | None (Phase 0 toward RFC-001)              |

---

## 1. Problem Statement

Fingerspelling is the backbone of every sign language. When there is no dedicated sign for a word — names, places, technical terms, acronyms — signers spell it out letter by letter using hand shapes from a manual alphabet. In ASL, fingerspelling accounts for an estimated **12–35% of all signing** depending on context, and even more in educational and professional settings.

Despite its importance, there is no widely available, free, real-time tool that converts fingerspelling into text on a standard laptop. Existing solutions are either:

- **Research prototypes** that require GPU servers or custom hardware
- **Image classifiers** that work on single static photos, not a live camera feed
- **Full sign-language systems** that are too ambitious and never ship

A focused fingerspelling recognizer is:
- **Simpler to build** — all 26 letters are static hand poses (no motion modeling required)
- **Immediately useful** — spelling out a name at a reception desk, a pharmacy, or a classroom
- **A natural stepping stone** — the pipeline architecture (camera → landmarks → classifier → output) is identical to what RFC-001 needs, de-risking the full Saarathi vision

---

## 2. Hypothesis

> A pipeline of **webcam → MediaPipe hand landmarks → normalized feature vector → lightweight MLP classifier** can recognize the 26 letters of the ASL manual alphabet in **real-time (< 150ms per frame)** with **> 90% accuracy**, running entirely on a laptop CPU — no cloud, no GPU, no temporal modeling.

If this hypothesis holds, it validates:
- The landmark extraction + normalization pipeline shared with RFC-001
- The feature engineering approach (angles, curls, distances)
- The real-time inference loop architecture
- A usable standalone tool for fingerspelling-to-text

---

## 3. Relationship to RFC-001 (Saarathi Full)

This RFC is **Phase 0** of the Saarathi roadmap. The following components carry forward directly:

| Component                 | Built Here | Reused in RFC-001 |
|---------------------------|:----------:|:------------------:|
| Webcam capture module     | ✓          | ✓                  |
| MediaPipe landmarks       | ✓          | ✓                  |
| Normalization pipeline    | ✓          | ✓                  |
| Feature engineering       | ✓          | ✓                  |
| MLP classifier            | ✓          | ✓ (as baseline)    |
| Latency instrumentation   | ✓          | ✓                  |
| Real-time inference loop  | ✓          | ✓                  |
| Temporal model (LSTM)     | —          | New in RFC-001     |
| Prediction smoothing      | Simplified | Extended in RFC-001|
| TTS output                | —          | New in RFC-001     |

> **Outcome**: If fingerspelling works well, adding motion-based signs (RFC-001) is an incremental step, not a leap.

---

## 4. POC Scope

### 4.1 In Scope (Must Have)

| # | Requirement                              | Success Metric                              |
|---|------------------------------------------|---------------------------------------------|
| 1 | Webcam-based hand landmark extraction    | Stable 21-point tracking, single hand       |
| 2 | Landmark normalization pipeline          | Position, scale, and handedness invariant    |
| 3 | Feature engineering (angles, curls, dist)| Documented feature vector with rationale     |
| 4 | 26-letter ASL alphabet classifier (MLP)  | > 90% validation accuracy                   |
| 5 | Real-time inference loop                 | Per-frame latency p95 < 150ms               |
| 6 | Live text output                         | Recognized letter displayed on screen        |
| 7 | Letter-to-word buffering                 | Accumulate letters into a word with spacing  |
| 8 | Latency instrumentation                  | Per-stage timing logged (p50/p95)            |
| 9 | Confusion matrix analysis                | Identify and document hard letter pairs      |
| 10| Environment robustness testing           | Works in normal + dim indoor light           |

### 4.2 Nice to Have (Stretch)

| # | Requirement                              | Notes                                       |
|---|------------------------------------------|---------------------------------------------|
| 1 | Dominant-hand auto-detection             | Detect left vs. right handed signer          |
| 2 | Backspace gesture                        | Closed fist or shake to delete last letter   |
| 3 | Space gesture                            | Open palm hold to insert word boundary       |
| 4 | Simple GUI overlay                       | Show hand skeleton + predicted letter + word |
| 5 | J and Z support (motion letters)         | These two letters involve motion in ASL      |

### 4.3 Out of Scope (Explicitly Deferred)

- Full sign language vocabulary (→ RFC-001)
- Temporal / motion-based signs (→ RFC-001)
- Text-to-speech output (→ RFC-001)
- Indian Sign Language (ISL) alphabet
- Mobile app
- Cloud infrastructure
- Multi-hand / multi-user support
- Sentence-level language modeling

---

## 5. Architecture

### 5.1 Pipeline Overview

```
┌──────────┐    ┌──────────────┐    ┌──────────────┐    ┌───────────┐    ┌──────────┐
│  Webcam   │───▶│  MediaPipe   │───▶│  Normalize   │───▶│    MLP    │───▶│  Letter  │
│  (30fps)  │    │    Hands     │    │ + Features   │    │ Classify  │    │  Buffer  │
└──────────┘    └──────────────┘    └──────────────┘    └───────────┘    └──────────┘
     │                │                     │                  │              │
   ~0ms            <50ms                  <5ms              <10ms          <1ms
                                                                    ─────────────
                                                              Total: <70–150ms
```

### 5.2 Stage Breakdown

#### Stage 1: Frame Capture
- **Source**: OpenCV `VideoCapture` (webcam, 30 fps)
- **Output**: BGR frame
- **Latency budget**: ~0ms (async read)

#### Stage 2: Landmark Extraction
- **Library**: MediaPipe Hands
- **Configuration**: `max_num_hands=1`, `min_detection_confidence=0.7`
- **Output per frame**:
  - 21 landmarks × (x, y, z) = 63 floats
  - Handedness classification (left / right)
- **Latency budget**: < 50ms

#### Stage 3: Preprocessing / Normalization

Identical to RFC-001 Section 4.2, Stage 3, but simplified for single-hand only:

```
Raw Landmarks (21 × 3)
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
│  3. Handedness Norm.     │  If left hand detected, mirror x-coordinates
│     Always right-hand    │  → handedness-invariant
└─────────────────────────┘
        │
        ▼
┌─────────────────────────┐
│  4. Feature Engineering  │  Compute derived features:
│     - Fingertip angles   │  - angle between finger segments
│     - Inter-finger dist  │  - distances between fingertips
│     - Curl ratios        │  - finger curl (tip-to-MCP / segment length)
│     - Thumb position     │  - thumb-to-each-finger distances
└─────────────────────────┘
        │
        ▼
  Normalized Feature Vector
```

##### Feature Vector Design (Per Frame)

| Feature Group             | Dimensions | Notes                              |
|---------------------------|------------|------------------------------------|
| Normalized landmarks      | 63         | 21 × 3, wrist-relative, scaled    |
| Finger angles             | 20         | 4 angles × 5 fingers              |
| Fingertip pairwise dist.  | 10         | C(5,2) = 10 pairwise distances    |
| Curl ratios               | 5          | 1 per finger                       |
| Thumb-to-finger distances | 4          | Thumb tip to each fingertip        |
| Hand presence flag        | 1          | Is hand detected? (0 or 1)        |
| **Total**                 | **~103**   | Per frame                          |

> **Key simplification vs. RFC-001**: No two-hand features, no pose landmarks, no temporal dimension. Feature vector is ~103 floats instead of ~193.

#### Stage 4: Classification (MLP)

```
Input:  103-dim feature vector (single frame)
        │
        ▼
  Dense(256, ReLU) → BatchNorm → Dropout(0.3)
        │
        ▼
  Dense(128, ReLU) → BatchNorm → Dropout(0.3)
        │
        ▼
  Dense(26, Softmax)
        │
        ▼
Output: probability distribution over A–Z
```

- **No temporal model needed**: All 24 core ASL letters are static hand poses (J and Z are stretch goals since they involve motion)
- **Target**: > 90% validation accuracy on 26 classes
- **Inference**: Single forward pass per frame, < 10ms on CPU

#### Stage 5: Letter Stabilization & Word Buffering

Fingerspelling needs a **different smoothing strategy** than sign-word recognition. The challenge is distinguishing between:
- Holding a letter (should output one letter)
- Transitioning between letters (should not output anything)
- Pausing between words (should output a space)

##### Stabilization Logic

```python
# Parameters
CONFIDENCE_THRESHOLD = 0.80      # Minimum softmax probability
HOLD_FRAMES = 12                 # ~0.4 sec at 30fps to confirm a letter
TRANSITION_THRESHOLD = 5         # Frames of low-confidence = transition
WORD_PAUSE_FRAMES = 45           # ~1.5 sec pause = word boundary

# State machine
class LetterState:
    IDLE = "idle"                 # No hand / below threshold
    CANDIDATE = "candidate"      # Seeing a letter, counting hold frames
    CONFIRMED = "confirmed"      # Letter accepted, waiting for transition
    TRANSITIONING = "transition" # Between letters
```

```python
# State machine flow
if state == IDLE:
    if confidence >= CONFIDENCE_THRESHOLD:
        candidate_letter = predicted
        hold_count = 1
        state = CANDIDATE

elif state == CANDIDATE:
    if predicted == candidate_letter and confidence >= CONFIDENCE_THRESHOLD:
        hold_count += 1
        if hold_count >= HOLD_FRAMES:
            emit_letter(candidate_letter)
            state = CONFIRMED
    else:
        state = IDLE  # Reset — changed mind or noise

elif state == CONFIRMED:
    if confidence < CONFIDENCE_THRESHOLD:
        low_conf_count += 1
        if low_conf_count >= TRANSITION_THRESHOLD:
            state = TRANSITIONING
    # Stay confirmed while holding same letter (don't re-emit)

elif state == TRANSITIONING:
    if confidence >= CONFIDENCE_THRESHOLD:
        candidate_letter = predicted
        hold_count = 1
        state = CANDIDATE
    elif no_hand_frames >= WORD_PAUSE_FRAMES:
        emit_space()
        state = IDLE
```

> **Why not EMA here?** Sign-word recognition (RFC-001) benefits from smoothing over a continuous prediction stream. Fingerspelling is discrete — you need crisp letter boundaries, not smooth transitions. A state machine gives better control over when to emit vs. suppress.

---

## 6. Data Strategy

### 6.1 The ASL Manual Alphabet

```
A B C D E F G H I J K L M
N O P Q R S T U V W X Y Z
```

- **24 static letters**: A–I, K–Y (excluding J and Z)
- **2 motion letters**: J (traces a hook), Z (traces a zigzag) — stretch goal
- **Key confusable pairs**: A/S/T (fist variants), M/N (thumb position), K/V (similar shape), U/V/R (finger proximity)

### 6.2 Dataset Options

Unlike RFC-001, **existing public datasets are available** for fingerspelling:

| Dataset                    | Size        | Format     | Notes                                    |
|----------------------------|-------------|------------|------------------------------------------|
| ASL Alphabet (Kaggle)      | 87,000 imgs | RGB images | 3,000/class, good for CNN but not landmarks |
| ASL Alphabet (landmarks)   | Community   | CSV/JSON   | Pre-extracted MediaPipe landmarks          |
| Self-collected             | Custom      | JSON       | Best quality, uses our exact pipeline      |

##### Recommended approach: Hybrid

1. **Bootstrap with public data** — use an existing landmark-extracted ASL alphabet dataset for initial model training (skip the cold-start problem)
2. **Validate with self-collected data** — collect 50–100 samples per letter using your own pipeline to verify that the model works with *your* landmarks (not someone else's extraction)
3. **Fine-tune if needed** — if there's a distribution gap between public and self-collected data, fine-tune on your data

### 6.3 Self-Collection Plan

```
Data Collection App (same as RFC-001, simplified)
        │
        ├── Prompt user: "Show letter: A"
        ├── Countdown 3-2-1, then capture 30 frames (~1 sec)
        ├── Extract landmarks + features per frame
        ├── Save as: data/raw/fingerspelling/{letter}/{timestamp}.json
        └── Metadata: signer_id, hand_dominance, lighting
```

**Target self-collected volumes:**

| Phase        | Letters | Samples/letter | Signers | Total Samples |
|--------------|---------|----------------|---------|---------------|
| Validation   | 26      | 50             | 1       | 1,300         |
| Robust       | 26      | 100            | 1–2     | 2,600+        |

> **Key advantage over RFC-001**: The public dataset bootstrap means you can have a working model on Day 1 and spend data-collection effort on validation rather than training from scratch.

### 6.4 Data Augmentation

| Augmentation         | Method                                      | Purpose                      |
|----------------------|---------------------------------------------|------------------------------|
| Spatial jitter       | Add Gaussian noise (σ=0.01) to landmarks    | Simulate tracking noise      |
| Scale variation      | Multiply all coords by uniform(0.9, 1.1)   | Simulate distance changes    |
| Mirror               | Flip x-coordinates                          | Simulate left-handedness     |
| Dropout              | Zero out random landmarks (p=0.05)          | Robustness to tracking loss  |
| Rotation (small)     | Rotate landmark cloud ±15° around wrist     | Simulate wrist angle changes |

---

## 7. Latency Budget & Measurement

### 7.1 Target Latency Breakdown

| Stage                  | Budget (ms) | Measurement Point            |
|------------------------|-------------|------------------------------|
| Frame capture          | 0–5         | `t_capture`                  |
| Landmark extraction    | 30–50       | `t_landmarks - t_capture`    |
| Preprocessing          | 1–5         | `t_preprocess - t_landmarks` |
| Model inference        | 5–10        | `t_inference - t_preprocess` |
| Stabilization + buffer | < 1         | `t_output - t_inference`     |
| **Total (p95 target)** | **< 150**   | `t_output - t_capture`       |

> **Note**: No TTS stage means the total budget is much tighter than RFC-001's 300ms. The perceived latency is the time from holding a letter to seeing it appear on screen.

### 7.2 Measurement Protocol

Same instrumentation approach as RFC-001 Section 6.2:

```python
timings = {
    "capture": [],
    "landmarks": [],
    "preprocess": [],
    "inference": [],
    "stabilization": [],
    "end_to_end": [],
}
# Log every frame, report p50/p95 every 30 seconds
```

Report format:

```
[LATENCY] Last 30s — Capture: 2ms | Landmarks: 38ms | Preprocess: 2ms |
          Inference: 6ms | Stab: <1ms | E2E p50: 48ms p95: 72ms
```

---

## 8. Evaluation Plan

### 8.1 Accuracy Metrics

| Metric                    | Target   | Notes                                      |
|---------------------------|----------|--------------------------------------------|
| Training accuracy         | > 98%    | Should overfit easily on 26 static poses   |
| Validation accuracy       | > 90%    | Held-out split                             |
| Cross-signer accuracy     | > 80%    | If 2+ signers available                    |
| Real-world accuracy       | > 85%    | Live webcam, natural hand positioning      |
| Per-letter accuracy       | > 80%    | No letter below this threshold             |
| Confusable pair accuracy  | > 75%    | A/S/T, M/N, K/V, U/V/R clusters           |

### 8.2 Stability Metrics

| Metric                   | Target           | Method                                |
|--------------------------|------------------|---------------------------------------|
| Letter settle time       | < 15 frames      | Frames from pose to confirmed letter  |
| False emission rate      | < 3%             | Letters emitted during transitions    |
| Repeated letter rate     | 0                | Same letter emitted twice for one hold|
| Missed letter rate       | < 10%            | Held letter not detected              |

### 8.3 End-to-End Word Test

Spell 10 common words live and measure:

| Word       | Letters | Expected Output | Accuracy Target |
|------------|---------|-----------------|-----------------|
| HELLO      | 5       | H-E-L-L-O      | 100%            |
| NAME       | 4       | N-A-M-E         | 100%            |
| WATER      | 5       | W-A-T-E-R      | ≥ 80%           |
| DOCTOR     | 6       | D-O-C-T-O-R    | ≥ 80%           |
| HELP       | 4       | H-E-L-P        | 100%            |
| MUMBAI     | 6       | M-U-M-B-A-I    | ≥ 80%           |
| PLEASE     | 6       | P-L-E-A-S-E    | ≥ 80%           |
| SORRY      | 5       | S-O-R-R-Y      | ≥ 80%           |
| MEDICINE   | 8       | M-E-D-I-C-I-N-E| ≥ 70%           |
| AIRPORT    | 7       | A-I-R-P-O-R-T  | ≥ 70%           |

> **Success metric**: ≥ 7 out of 10 words fully correct when spelled at a natural pace.

### 8.4 Environment Matrix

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

## 9. Technical Risks & Mitigations

| # | Risk                                     | Likelihood | Impact | Mitigation                                         |
|---|------------------------------------------|------------|--------|-----------------------------------------------------|
| 1 | Confusable letter pairs (A/S/T, M/N)    | High       | High   | Feature engineering (thumb position features), collect extra samples for confusable pairs |
| 2 | Public dataset landmarks ≠ our landmarks | Medium     | Medium | Validate on self-collected data, fine-tune if gap > 5% |
| 3 | MediaPipe tracking fails in low light    | Medium     | High   | Test early (Day 1); if bad, constrain usage guidance |
| 4 | Letter transition misdetected as letter  | Medium     | Medium | State machine with transition detection; tune HOLD_FRAMES |
| 5 | Left-handed signers mirror incorrectly   | Low        | Medium | Use MediaPipe handedness + mirror normalization     |
| 6 | J and Z (motion letters) don't work      | Expected   | Low    | Explicitly deferred to stretch; document limitation |
| 7 | Spelling speed too slow for practical use| Medium     | Medium | Optimize HOLD_FRAMES; explore confidence-based early emission |

---

## 10. Open Design Questions

To be **answered during the POC**, not before:

| # | Question                                                               | How to Answer                                   |
|---|------------------------------------------------------------------------|------------------------------------------------|
| 1 | Is the public ASL landmark dataset compatible with our pipeline?       | Compare feature distributions, measure accuracy |
| 2 | What is the minimum HOLD_FRAMES for reliable letter detection?         | Sweep 5–20, measure false emission vs. miss rate|
| 3 | Do engineered features (angles, curls) improve over raw landmarks?     | Ablation: raw-only vs. engineered-only vs. both  |
| 4 | What is the optimal confidence threshold?                              | Sweep 0.5–0.95, plot precision/recall           |
| 5 | How much does handedness normalization help?                           | Test with/without on left-hand data             |
| 6 | Is rotation normalization needed for fingerspelling?                   | Compare accuracy with/without                   |
| 7 | Can a single model handle both left and right hands without mirroring? | Train with augmented data, compare              |

---

## 11. Technology Stack

| Component          | Choice                  | Rationale                                       |
|--------------------|-------------------------|-------------------------------------------------|
| Language           | Python 3.10+            | ML ecosystem, MediaPipe support, fast iteration |
| Landmark engine    | MediaPipe Hands (0.10+) | Real-time, CPU-only, well-documented            |
| ML framework       | PyTorch                 | Flexibility, educational value, consistent with RFC-001 |
| Camera             | OpenCV                  | Webcam access, frame processing                  |
| Data format        | JSON (raw), NPZ (train) | Human-readable collection, efficient training    |
| Experiment tracking| Manual CSV + plots      | Keep simple for POC                              |
| UI (minimal)       | OpenCV window overlay   | Show landmarks, predicted letter, buffered word  |

---

## 12. Project Structure (Proposed)

```
saarathi/
├── RFC-001-SAARATHI-POC.md
├── RFC-002-SAARATHI-FINGERSPELLING.md   ← this document
├── README.md
├── requirements.txt
├── pyproject.toml
│
├── src/
│   ├── __init__.py
│   ├── capture/
│   │   ├── __init__.py
│   │   ├── webcam.py                 # Frame capture (shared with RFC-001)
│   │   └── landmarks.py             # MediaPipe wrapper (shared with RFC-001)
│   │
│   ├── preprocessing/
│   │   ├── __init__.py
│   │   ├── normalize.py             # Translation, scale, handedness (shared)
│   │   └── features.py              # Angles, curls, distances (shared)
│   │
│   ├── models/
│   │   ├── __init__.py
│   │   └── mlp.py                   # Frame-level classifier (shared)
│   │
│   ├── inference/
│   │   ├── __init__.py
│   │   ├── stabilizer.py            # Letter state machine (new)
│   │   ├── word_buffer.py           # Letter → word accumulation (new)
│   │   └── pipeline.py              # Full real-time loop
│   │
│   └── utils/
│       ├── __init__.py
│       ├── timing.py                # Latency instrumentation (shared)
│       └── config.py                # Hyperparameters, paths
│
├── data/
│   ├── external/                     # Public ASL alphabet datasets
│   │   └── README.md                # Download instructions + licenses
│   ├── raw/
│   │   └── fingerspelling/          # Self-collected landmark sequences
│   │       ├── A/
│   │       ├── B/
│   │       └── ...
│   ├── processed/                    # Train/val splits, NPZ
│   └── vocab.json                    # Letter list + metadata
│
├── scripts/
│   ├── download_dataset.py          # Fetch + preprocess public ASL data
│   ├── collect_data.py              # Self-collection app
│   ├── train_mlp.py                 # Train classifier
│   ├── evaluate.py                  # Run evaluation suite
│   ├── confusion_analysis.py        # Analyze confusable pairs
│   └── run_live.py                  # Full real-time demo
│
├── notebooks/
│   ├── 01_landmark_exploration.ipynb
│   ├── 02_feature_analysis.ipynb
│   └── 03_model_evaluation.ipynb
│
├── experiments/
│   └── logs/                         # Training logs, metrics
│
└── tests/
    ├── test_normalize.py
    ├── test_features.py
    ├── test_stabilizer.py
    └── test_word_buffer.py
```

> **Note**: The `capture/`, `preprocessing/`, `models/mlp.py`, and `utils/` modules are designed to be directly reusable in RFC-001. This is intentional — fingerspelling builds the foundation.

---

## 13. Milestones & Schedule

### Week 1: Pipeline + Data + Baseline Model

| Task                                   | Deliverable                              |
|----------------------------------------|------------------------------------------|
| Set up project, deps, MediaPipe        | Working webcam → landmarks display       |
| Implement normalization pipeline       | `normalize.py`, `features.py` with tests |
| Download + inspect public ASL dataset  | Dataset loaded, feature distributions plotted |
| Adapt public data to our feature format| Training-ready NPZ files                 |
| Train MLP baseline on public data      | > 85% validation accuracy                |
| Analyze confusion matrix               | Identify hard letter pairs               |
| Self-collect 50 samples per letter     | `data/raw/fingerspelling/` populated     |
| Validate model on self-collected data  | Document accuracy gap (if any)           |

**Exit criteria**: Working MLP with > 85% accuracy on public data, validated against self-collected samples.

### Week 2: Stabilization + Real-Time Loop + Polish

| Task                                   | Deliverable                              |
|----------------------------------------|------------------------------------------|
| Implement letter state machine         | `stabilizer.py` with tests               |
| Implement word buffer                  | `word_buffer.py` with tests              |
| Wire full real-time pipeline           | `pipeline.py` — camera to text           |
| Tune stabilization parameters          | Optimal HOLD_FRAMES, thresholds          |
| Latency instrumentation                | Per-stage timing, p50/p95 report         |
| Confusion pair analysis + fixes        | Extra features or samples for hard pairs |
| End-to-end word spelling test          | ≥ 7/10 words correct                    |
| Environment robustness testing         | Document performance across conditions   |

**Exit criteria**: End-to-end demo: fingerspell → text on screen, < 150ms p95, reliable letter detection.

### Week 3 (Buffer / Stretch)

- Fine-tune model on self-collected data if accuracy gap exists
- Add J and Z motion letter support (minimal temporal logic)
- Add backspace gesture (closed fist) and space gesture (open palm hold)
- Simple GUI improvements (letter history, word display)
- Documentation of findings + answers to Section 10 questions
- Record demo video
- Write up learnings and recommendations for RFC-001

---

## 14. Success Criteria (POC "Done" Definition)

The POC is **successful** if all of the following are demonstrated:

- [ ] Fingerspell any of 26 ASL letters in front of a webcam
- [ ] System correctly identifies the letter > 85% of the time (real-world)
- [ ] Letters accumulate into words on screen
- [ ] No perceptible lag (< 150ms end-to-end, p95)
- [ ] No repeated / flickering letter output during a single hold
- [ ] Clean transitions between letters (no false emissions)
- [ ] Spell at least 7 out of 10 test words correctly end-to-end
- [ ] Works in a normal indoor setting
- [ ] Confusion matrix documented with per-letter accuracy
- [ ] Technical findings documented (answers to Section 10 questions)
- [ ] Clear assessment of readiness for RFC-001 (what worked, what needs more work)

---

## 15. Learning Objectives (Personal)

| Concept                    | Where You'll Learn It                          |
|----------------------------|------------------------------------------------|
| Loss functions & curves    | Training MLP, plotting convergence              |
| Overfitting & regularization| Dropout, comparing public vs. self-collected   |
| Feature engineering value  | Raw landmarks vs. engineered features ablation  |
| Confusion analysis         | Identifying and solving similar-class problems  |
| Real-time ML constraints   | Latency budgeting, frame-rate management        |
| State machine design       | Letter stabilization logic                      |
| Dataset evaluation         | Public data quality, distribution matching      |
| Data augmentation          | Impact on accuracy with limited data            |

---

## 16. Future Progression

```
RFC-002 (this)           RFC-001 (next)              Beyond
─────────────            ──────────────              ──────────
26 static letters   →    20–50 sign words       →    Full ASL/ISL
MLP only            →    + LSTM/temporal model  →    + Transformer
Text output         →    + TTS speech output    →    + Multi-language
Single hand         →    + Two-hand signs       →    + Pose/face
Laptop only         →    + Latency optimization →    + Mobile/glasses
```

---

## Appendix A: ASL Manual Alphabet Reference

```
┌─────────────────────────────────────────────────────────────────┐
│  A: Fist, thumb beside index       N: Fist, thumb between     │
│  B: Flat hand, fingers up          O: Fingertips touching      │
│  C: Curved hand, open C shape      P: K-hand pointing down     │
│  D: Index up, others touch thumb   Q: G-hand pointing down     │
│  E: Curled fingers, thumb tucked   R: Crossed index+middle     │
│  F: O with index+thumb, 3 up      S: Fist, thumb over fingers │
│  G: Index+thumb out, side view     T: Fist, thumb between I+M  │
│  H: Index+middle out, side view    U: Index+middle up together │
│  I: Pinky up, fist                 V: Index+middle up, spread  │
│  J: I + hook motion (MOTION)       W: Index+middle+ring up     │
│  K: Index+middle up, thumb between X: Index hooked/bent        │
│  L: L-shape, index+thumb           Y: Pinky+thumb out          │
│  M: Fist, thumb under 3 fingers    Z: Index traces Z (MOTION)  │
└─────────────────────────────────────────────────────────────────┘

Known confusable clusters:
  • A / S / T — fist variants, differ by thumb position
  • M / N    — differ by number of fingers over thumb
  • K / V    — similar finger spread, differ by thumb
  • U / V / R — two fingers up, differ by spread/crossing
  • G / H    — side-presented, differ by number of fingers
  • D / F    — differ by which fingers touch thumb
```

---

## Appendix B: References

- [MediaPipe Hands Documentation](https://developers.google.com/mediapipe/solutions/vision/hand_landmarker)
- [ASL Alphabet Dataset (Kaggle)](https://www.kaggle.com/datasets/grassknoted/asl-alphabet)
- [ASL Fingerspelling Recognition (Google)](https://www.kaggle.com/competitions/asl-fingerspelling)
- [Sign Language Recognition using MediaPipe (survey)](https://arxiv.org/abs/2110.15455)
- RFC-001: Saarathi — Real-Time Sign Language to Speech POC
