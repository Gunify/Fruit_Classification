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

## Desktop interface

Install the dependencies above, then start the graphical application:

```powershell
python app.py
```

Use **Pilih Gambar** to load a photo or **Kamera** to take one with the default camera. Press **Hitung / Periksa** to run the models. The result panel lets you browse each detected fruit; its box is highlighted in blue, while the other fruit boxes retain their condition colors. Use the previous and next buttons to switch fruit details.

The required trained models are in `models/weights/`. The detector can select one of the three supported fruits from a scene; the classifier reports the most likely fruit. The condition models are fruit-specific. Fruit categories outside those three are not supported.

Each run now saves an annotated copy at `results/predictions/<image-name>_hasil.png`. It draws a box and a label for every detected fruit, including its predicted condition and `Keyakinan Kondisi`. The terminal output reports the highest-confidence detection as the primary result.

`Diskon` uses the primary result's condition confidence: above 40% it is `Dibuang`; from 20% through 40% it is `True`; below 20% it is `False` with `Bayar penuh`. If there is no condition prediction, it reports `Tidak tersedia`.

Run the decision-logic checks with:

```powershell
python -m unittest discover -s tests -v
```

## Training

The trained models needed to run the app are included in `models/weights/`. Dataset images and training runs are intentionally excluded from GitHub to keep downloads smaller. To train or fine-tune, download and prepare the source datasets into the `dataset/processed/` layout used by the training scripts.

The fine-tuning script combines full-frame orange photos with annotated fruit crops. Run it with:

```powershell
python -m training.fine_tune_fruit_model
```

The script uses the classification and orange-ripeness **training/validation** splits and the fruit-detection **train/valid** splits. It does not use the fruit-detection test split. It saves a candidate to `models/weights/fruit_model_candidate.keras`; compare its validation results before copying it to `fruit_crop_model.keras`.

## Dataset attribution

The included trained weights were created using these datasets. Dataset files are not redistributed in this repository:

- [Fruit](https://universe.roboflow.com/5307/fruit-qgltj), MIT License.
- [Fruits](https://universe.roboflow.com/new-workspace-l2zmr/fruits-ma4dr), CC BY 4.0.
- [Orange Ripeness](https://universe.roboflow.com/rafis-workspace-9tp3d/orange-ripeness), CC BY 4.0.
- [Avocado Detect](https://universe.roboflow.com/yo-man-engm8/avocado-detect), Public Domain.
- [Watermelon Ripe SemiRipe UnRipe](https://universe.roboflow.com/saysayroboflow/watermelon-ripe-semiripe-unripe), CC BY 4.0.

## What the current evaluation shows

- Fruit recognition on the original held-out validation set: **100% (471 images)**.
- Orange visual condition on the separate held-out test set: **99.6% (246 images)**.
- Fruit type on annotated crops from the separate fruit-detection test set: **100% (52 fruit boxes)** after fine-tuning; the previous model scored **63.5%** on the same crops.
- Orange identification on full-frame orange test photos: **98.4% (246 images)** after adding full-frame orange training examples; the previous model scored **60.6%**.
- The object detector scored **76.0% mAP@0.5** on its 18-image test set, so it can still miss fruits or place imperfect boxes.

These test sets are small and come from a limited number of sources. Accuracy on arbitrary phone photos may differ, especially with multiple fruits, unusual lighting, occlusion, or fruit types outside the supported classes.

## Condition and safety limits

The condition result describes visible appearance only. A photo cannot detect internal decay, smell, texture, or pathogens. Treat uncertain results as requiring manual inspection, and do not use a visual prediction alone to decide whether food is safe.
