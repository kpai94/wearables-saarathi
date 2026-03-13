# Saarathi 002 — ASL Fingerspelling Recognition

Real-time ASL fingerspelling to text, running entirely on your laptop CPU.

Point your webcam (or Meta Ray-Ban Smart Glasses camera) at someone fingerspelling,
and see the letters appear on screen — or hear the words through your glasses speakers.

## Quick Start

```bash
# 1. Create virtual environment
cd 002
uv venv --python 3.12
source .venv/bin/activate

# 2. Install dependencies
uv pip install -r requirements.txt

# 3. Prepare training data (choose one):

# Option A: Download public ASL Alphabet dataset from Kaggle
#   → First download from https://www.kaggle.com/datasets/grassknoted/asl-alphabet
#   → Extract to data/external/asl_alphabet_train/
python scripts/download_dataset.py

# Option B: Collect your own data (recommended for best results)
python scripts/collect_data.py --samples 50

# 4. Train the model
python scripts/train_mlp.py
# or if you used the Kaggle dataset:
python scripts/train_mlp.py --npz data/processed/asl_features.npz

# 5. Run live demo
python scripts/run_live.py
```

## Pipeline

```
Webcam → MediaPipe → Normalize → Features → MLP → Stabilizer → Word Buffer
 30fps    Hands       (21×3)     (103-dim)  (26)   (state       (text
                                            letters machine)     output)
```

## Supported Letters

All 26 ASL alphabet letters (A-Z). Letters J and Z involve motion and are
stretch goals — the remaining 24 are static hand poses.

**Known confusable clusters:**
- A / S / T — fist variants (differ by thumb position)
- M / N — differ by number of fingers over thumb
- K / V — similar finger spread
- U / V / R — two fingers up, differ by spread/crossing

## Controls (Live Demo)

| Key       | Action                    |
|-----------|---------------------------|
| `q`       | Quit                      |
| `c`       | Clear current word        |
| `x`       | Clear all text            |
| `SPACE`   | Manual word boundary      |
| `BACKSPACE` | Delete last letter      |

## Project Structure

```
002/
├── README.md
├── requirements.txt
├── pyproject.toml
├── config/
│   └── defaults.yaml          # Hyperparameters
├── src/
│   ├── capture/
│   │   ├── webcam.py          # OpenCV webcam wrapper (shared w/ 003)
│   │   └── landmarks.py       # MediaPipe hand landmarks (shared w/ 003)
│   ├── preprocessing/
│   │   ├── normalize.py        # Translation + scale + handedness norm
│   │   └── features.py         # Angles, curls, distances → 103-dim vector
│   ├── models/
│   │   └── mlp.py              # PyTorch MLP classifier (26 classes)
│   ├── inference/
│   │   ├── stabilizer.py       # Letter state machine (prevents flicker)
│   │   ├── word_buffer.py      # Letter accumulation → words
│   │   └── pipeline.py         # Full real-time loop with overlay
│   └── utils/
│       ├── timing.py           # Latency instrumentation (shared w/ 003)
│       └── config.py           # Config loading + constants
├── scripts/
│   ├── collect_data.py         # Interactive data collection
│   ├── download_dataset.py     # Fetch + process public ASL dataset
│   ├── train_mlp.py            # Train the MLP classifier
│   ├── evaluate.py             # Accuracy + confusion matrix
│   └── run_live.py             # Main entry point
├── data/
│   ├── external/               # Public ASL datasets
│   ├── raw/                    # Self-collected landmark data
│   └── processed/              # Training-ready NPZ files
├── experiments/
│   ├── models/                 # Saved model weights
│   └── logs/                   # Training logs
└── tests/
    ├── test_normalize.py
    ├── test_features.py
    ├── test_stabilizer.py
    └── test_word_buffer.py
```

## Meta Ray-Ban Integration

This prototype is designed with Meta Ray-Ban Smart Glasses Gen 2 in mind:

1. **First-Person Capture**: The glasses camera sees someone fingerspelling at you
2. **Phone Processing**: Camera stream → phone → MediaPipe + MLP pipeline
3. **Audio Output**: Recognized words spoken through the glasses speakers

The current webcam prototype validates the core pipeline. To run with glasses:
- Use `--source <stream_url>` to point at the glasses camera stream
- The same landmarks → features → MLP pipeline works regardless of camera source

## Training Tips

- **Start with public data** to get a baseline model quickly
- **Fine-tune with self-collected data** for your specific camera/lighting/hands
- **Collect extra samples** for confusable pairs (A/S/T, M/N, K/V, U/V/R)
- **Tune `hold_frames`** in config — lower = faster but more false positives
