# Fruit Classification

This project identifies **orange, avocado, and watermelon** in a photo, estimates visible condition, and produces a handling recommendation. It detects a fruit region first when possible, then classifies the crop. The trained crop and full-frame model supports camera photos when the detector does not find a box.

## Setup

From the project root in PowerShell:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## Run a photo

```powershell
python main.py path\to\fruit_photo.jpg
```

The required trained models are in `models/weights/`. The detector can select one of the three supported fruits from a scene; the classifier reports the most likely fruit. The condition models are fruit-specific. Fruit categories outside those three are not supported.

Each run now saves an annotated copy at `results/predictions/<image-name>_hasil.png`. It draws a box and a label for every detected fruit, including its predicted condition and `Keyakinan Kondisi`. The terminal output reports the highest-confidence detection as the primary result.

`Diskon` uses the primary result's condition confidence: above 40% it is `Dibuang`; from 20% through 40% it is `True`; below 20% it is `False` with `Bayar penuh`. If there is no condition prediction, it reports `Tidak tersedia`.

Run the decision-logic checks with:

```powershell
python -m unittest discover -s tests -v
```

## Improve fruit recognition with the supplied camera data

The checked-in fruit model was fine-tuned from the original classifier using both full-frame orange photos and annotated fruit crops. Recreate the candidate with:

```powershell
python -m training.fine_tune_fruit_model
```

The training script uses the classification and orange-ripeness **training/validation** splits and the fruit-detection **train/valid** splits. It does not use the fruit-detection test split. It saves a candidate to `models/weights/fruit_model_candidate.keras`; compare its validation results before copying it to `fruit_crop_model.keras`.

## What the current evaluation shows

- Fruit recognition on the original held-out validation set: **100% (471 images)**.
- Orange visual condition on the separate held-out test set: **99.6% (246 images)**.
- Fruit type on annotated crops from the separate fruit-detection test set: **100% (52 fruit boxes)** after fine-tuning; the previous model scored **63.5%** on the same crops.
- Orange identification on full-frame orange test photos: **98.4% (246 images)** after adding full-frame orange training examples; the previous model scored **60.6%**.
- The object detector scored **76.0% mAP@0.5** on its 18-image test set, so it can still miss fruits or place imperfect boxes.

These test sets are small and come from a limited number of sources. Accuracy on arbitrary phone photos may differ, especially with multiple fruits, unusual lighting, occlusion, or fruit types outside the supported classes.

## Condition and safety limits

The condition result describes visible appearance only. A photo cannot detect internal decay, smell, texture, or pathogens. Treat uncertain results as requiring manual inspection, and do not use a visual prediction alone to decide whether food is safe.
