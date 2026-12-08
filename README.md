# Fruit Classification

A starter Python project for visual fruit identification and freshness classification.

## What is included

- Model 1: identifies watermelon, avocado, or orange.
- Model 2: classifies visual condition as fresh, overripe, or rotten.
- IF-ELSE decision logic produces a sale / inspect / reject recommendation.
- Image loading and preprocessing.
- Starter MobileNetV2 transfer-learning training scripts.
- A small unit test suite for decision logic.

**This is a project scaffold, not a trained or production-ready AI.** The model weight files and datasets are not included. Predictions will not work until you prepare datasets and train both models.

## Setup (Windows PowerShell)

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

If PowerShell blocks activation, you can run the environment's Python directly:
```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

## Dataset layouts

Fruit recognition:
```text
dataset/processed/fruit_recognition/
├── train/
│   ├── avocado/
│   ├── orange/
│   └── watermelon/
└── validation/
    ├── avocado/
    ├── orange/
    └── watermelon/
```

Freshness classification (one shared model):
```text
dataset/processed/freshness/
├── train/
│   ├── fresh/
│   ├── overripe/
│   └── rotten/
└── validation/
    ├── fresh/
    ├── overripe/
    └── rotten/
```

The freshness folders must include balanced, varied images from **all three fruit types**. Keep a separate test set for final evaluation; do not use test images during training or tuning.

The scripts use alphabetical folder ordering. Confirm that the printed class order matches `FRUIT_CLASSES` and `FRESHNESS_CLASSES` in `config.py`. If not, update the class lists to match before using predictions.

## Train the models

From the project root:
```powershell
python -m training.train_fruit_model
python -m training.train_freshness_model
```

The trained files are saved in `models/weights/`.

## Run an image

After both models have been trained:
```powershell
python main.py path\to\fruit_photo.jpg
```

## Run tests

```powershell
python -m unittest discover -s tests -v
```

## Important limitations

- This system estimates **visible appearance**, not food safety. A photo cannot reliably reveal internal decay, smell, texture, or pathogens.
- An overripe prediction must lead to inspection, not an automatic assumption that the fruit is safe to process.
- Collect images under varied lighting, backgrounds, camera angles, and stages of ripeness.
- Split data by physical fruit/source where possible to reduce near-duplicate leakage between training and test sets.
- The starter training scripts freeze the MobileNetV2 feature extractor. Fine-tuning can be added after the baseline works.
- For real selling decisions, define quality standards and use human inspection alongside the model.
