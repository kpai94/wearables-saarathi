# External Data

Place public ASL alphabet datasets here.

## ASL Alphabet Dataset (Kaggle)

1. Download from: https://www.kaggle.com/datasets/grassknoted/asl-alphabet
2. Extract so the directory structure is:
   ```
   data/external/asl_alphabet_train/asl_alphabet_train/
   ├── A/
   │   ├── A1.jpg
   │   ├── A2.jpg
   │   └── ...
   ├── B/
   └── ...
   ```
3. Run: `python scripts/download_dataset.py`

## Alternative: Kaggle CLI

```bash
pip install kaggle
# Set up ~/.kaggle/kaggle.json with your API credentials
python scripts/download_dataset.py  # Will auto-download
```
