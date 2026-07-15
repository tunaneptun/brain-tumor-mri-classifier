# Brain Tumor MRI Classifier

A transfer-learning image classifier that distinguishes four categories of brain MRI scans — **glioma**, **meningioma**, **pituitary tumor**, and **no tumor** — using an Xception backbone. The focus of this project is on **critical evaluation and explainability**, not on chasing a high accuracy number.

## What it does

- Loads and explores the [Brain Tumor MRI Dataset](https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset) (~5,600 training + ~1,600 test images)
- Trains an Xception-based classifier with transfer learning (full fine-tuning)
- Evaluates with confusion matrix, per-class precision/recall/F1, ROC curves + AUC, and calibration analysis
- Visualizes model decisions with **Grad-CAM** (on correct *and* misclassified examples) and layer activation maps
- Provides an honest assessment of limitations and failure modes

## Approach

**Model:** Xception pre-trained on ImageNet, with a small classification head (Dropout → Dense 128 → Dropout → Dense 4 softmax). All layers are fine-tuned at lr=0.001 (Adamax). Early stopping (patience=3, restore best weights) prevents using an overfit final epoch.

**Data split:** The provided Training set is used for training. The provided Testing set is split 50/50 into validation (for model selection) and test (for final evaluation).

## Results

*Numbers below are from the existing run (before bug fixes). After fixing validation augmentation and adding early stopping, results may differ slightly. Re-run the notebook to get final numbers.*

| Metric | Value |
|--------|-------|
| Test accuracy | ~94% |
| Test loss | ~0.42 |
| Macro F1 | ~0.94 |

**Per-class breakdown (test set):**

| Class | Precision | Recall | F1 |
|-------|-----------|--------|----|
| Glioma | 0.99 | 0.81 | 0.89 |
| Meningioma | 0.94 | 0.95 | 0.95 |
| No tumor | 0.90 | 1.00 | 0.95 |
| Pituitary | 0.95 | 1.00 | 0.98 |

**Key observation:** Glioma has the lowest recall (~0.81) — the model misses roughly 1 in 5 glioma cases. This is the most clinically concerning failure mode because glioma (especially high-grade) is the most aggressive tumor type.

## Limitations

These are discussed in detail in the notebook. In brief:

1. **Same-source evaluation:** Train and test data come from the same dataset/scanners. Real-world accuracy on images from a different source would likely be lower.
2. **Possible patient-level data leakage:** No patient IDs are available, so we cannot verify that slices from the same patient don't appear in both splits. This could inflate accuracy.
3. **Known labeling issues:** The dataset combines three sources; the author notes that glioma images from the SARTAJ subset were originally mislabeled and replaced.
4. **Overfitting:** Training accuracy reaches ~100% while validation accuracy plateaus at ~95% and validation loss rises. Root cause: full fine-tuning of 21M parameters at a high learning rate.
5. **Not a diagnostic tool.** This is a learning/benchmark exercise. It has not been validated on external data and should never be used for clinical decisions.

## How to run

### Option A: Google Colab (recommended)

1. Upload the notebook to [Google Colab](https://colab.research.google.com/)
2. Download the dataset from [Kaggle](https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset)
3. Upload `Training/` and `Testing/` folders into a `data/` directory in Colab
4. Set runtime to **GPU** (Runtime → Change runtime type → T4 GPU)
5. Run all cells

### Option B: Local

```bash
git clone <this-repo>
cd brain-tumor-mri-classifier
pip install -r requirements.txt
```

Download the dataset from Kaggle and place the folders:
```
data/
  Training/
    glioma/
    meningioma/
    notumor/
    pituitary/
  Testing/
    glioma/
    meningioma/
    notumor/
    pituitary/
```

**Note:** Training on CPU is very slow (hours). A GPU is strongly recommended.

## Setup

```bash
pip install -r requirements.txt
```

Requires Python 3.8+ and TensorFlow 2.x.

## Data attribution

Dataset: [Brain Tumor MRI Dataset](https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset) by masoudnickparvar.
Combined from figshare, SARTAJ, and Br35H datasets. Licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

## Analyses included

- Class distribution exploration (EDA)
- Training curves (loss, accuracy, precision, recall) with overfitting analysis
- Confusion matrix with interpretation
- Per-class classification report (precision, recall, F1, support)
- ROC curves and AUC per class (one-vs-rest)
- Calibration / reliability diagram and prediction confidence histogram
- Individual prediction visualization with probability bars
- Grad-CAM heatmaps on correct and misclassified examples
- Layer activation visualizations (early / middle / deep)
