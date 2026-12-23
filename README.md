# HRA-Net: Hybrid Residual Attention Network for Multiclass Brain Tumor Classification Using MRI

Code, pretrained models and data split lists for the paper

> **A Hybrid Residual Attention Network (HRA-Net) for Automated Multiclass Brain Tumor Classification Using MRI**

HRA-Net is a lightweight CNN (about 1.1 M parameters) for grayscale 224 × 224 MRI slices. It has a convolutional stem, four residual stages, channel attention (squeeze-and-excitation, reduction 8) followed by spatial attention (7 × 7 convolution) after stages 2–4, and a classification head (1 × 1 convolution, global average pooling, dropout, dense 256, softmax). Hyperparameters were selected with KerasTuner random search.

| Dataset | Classes | Test images | Accuracy | Macro F1 | Macro AUC |
|---|---|---|---|---|---|
| Figshare (Cheng et al.) | glioma, meningioma, pituitary | 459 | 95.42 % | 94.88 % | 0.9906 |
| Kaggle Brain Tumor MRI (v1) | glioma, meningioma, no tumor, pituitary | 655 | 97.56 % | 97.52 % | 0.9976 |

---

## Repository structure

```
preprocessing/
  prepare_figshare.py          .mat -> JPEG conversion and exact train/val/test split
  prepare_kaggle.py            exact train/val/test split of the Kaggle images
  prepare_cross_validation.py  merges train/val/test into one folder per class for cross-validation
  splits/split_figshare3064.csv  split, class and source .mat file of every Figshare image
  splits/split_kaggle7023.csv    split and class of every Kaggle image
figshare/
  01_training.ipynb            KerasTuner search + final training (with saved outputs)
  02_evaluation_xai.ipynb      test-set evaluation + Grad-CAM, LIME, SHAP analysis
  03_cross_validation.ipynb    stratified 5-fold cross-validation (with saved outputs)
  HyRA_brain_best2.keras       pretrained HRA-Net weights (Figshare)
  tuning_logs/                 KerasTuner records of the 30 search trials (oracle.json, trial.json)
  figshare_test_masks.npz      expert tumor masks of the 459 test images (from the Figshare .mat files)
  ablation/
    ablation_no_channel_attention.ipynb   training of each ablation variant
    ablation_no_spatial_attention.ipynb
    ablation_no_attention.ipynb
    ablation_no_residual.ipynb
    ablation_comparison.ipynb  per-class metrics, confusion matrices and Grad-CAM of all variants
    HyRA_brain_best_no_*.zip   pretrained weights of the four ablation variants
  results/                     outputs of the XAI and ablation notebooks; cross_validation/ = fold metrics, training history of each fold, fold assignments, out-of-fold predictions
kaggle/
  01_training.ipynb            KerasTuner search + final training (with saved outputs)
  02_evaluation_xai.ipynb      test-set evaluation + Grad-CAM, LIME, SHAP analysis
  03_cross_validation.ipynb    stratified 5-fold cross-validation (with saved outputs)
  HyRA_brain_best7023.keras    pretrained HRA-Net weights (Kaggle)
  tuning_trials_kaggle.md      results of the 30 search trials
  results/                     outputs of the XAI notebook; cross_validation/ as above
analysis/
  roc_pr_curves.py             one-vs-rest ROC and precision-recall curves
  check_leakage.py             patient-level split audit and duplicate check
  check_cross_dataset.py       overlap between the Kaggle and Figshare datasets
results/                       ROC/PR figures and values
```

## 1. Environment

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

The final models were trained with Python 3.10 and TensorFlow/Keras 2.10 (the `.keras` checkpoints are Keras-2.10 HDF5 files). The ablation variants were trained on Kaggle with Keras 3. The evaluation, explainability and ablation-comparison notebooks were tested with TensorFlow 2.20 / Keras 3. They load the Keras-2 checkpoints with the legacy HDF5 loader, so both versions work for inference.

## 2. Data

The datasets are public and are not redistributed here. Download them into `data/`:

* **Figshare** (Cheng et al., 3,064 T1-weighted contrast-enhanced slices): https://doi.org/10.6084/m9.figshare.1512427.v8. Unzip the four `brainTumorDataPublic_*.zip` archives into `data/figshare_mat/`.
* **Kaggle Brain Tumor MRI Dataset, Version 1** (7,023 images): https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset/versions/1. Unzip into `data/kaggle_brain_mri/` (folders `Training/` and `Testing/`).

Then rebuild the exact splits used in the paper:

```bash
python preprocessing/prepare_figshare.py --mat_dir data/figshare_mat --out figshare/data3064
python preprocessing/prepare_kaggle.py --kaggle_dir data/kaggle_brain_mri --out kaggle/kaggel_7023
```

* **Figshare:** each slice is min-max normalised to 0–255 and saved as 8-bit JPEG (quality 75). Split 70/15/15, stratified by class (split-folders, seed 42): 2,146 / 459 / 459 images. The split is image-level, not patient-level.
* **Kaggle:** the 5,712 official training images form the training set; the 1,311 official testing images were divided, stratified by class, into validation (656) and test (655) sets.

The split lists in `preprocessing/splits/` give the assignment of every image, so the partitions are identical to the paper.

## 3. Reproducing the results

Run each notebook from its own folder (`figshare/` or `kaggle/`), so the relative paths resolve.

| Step | Notebook / script | Output |
|---|---|---|
| Training (hyperparameter search + final model) | `*/01_training.ipynb` | `HyRA_brain_best*.keras`, learning curves |
| Evaluation on the test set | `*/02_evaluation_xai.ipynb` (first part) | accuracy, precision, recall, F1, confusion matrix, classification report |
| Explainability (Grad-CAM, LIME, SHAP, deletion/insertion, pointing game) | `*/02_evaluation_xai.ipynb` (cells tagged `xai`) | `xai_outputs/` |
| Stratified 5-fold cross-validation | `*/03_cross_validation.ipynb` | fold-wise metrics, out-of-fold predictions (saved copies in `*/results/cross_validation/`) |
| ROC and PR curves | `python analysis/roc_pr_curves.py figshare` (or `kaggle`) | `results/roc_pr/` |
| Ablation training | `figshare/ablation/ablation_*.ipynb` | weights of each variant |
| Ablation comparison | `figshare/ablation/ablation_comparison.ipynb` | per-class metrics, confusion matrices, Grad-CAM grid |
| Data audit | `python analysis/check_leakage.py`, `python analysis/check_cross_dataset.py` | `results/data_audit/` |

**Cross-validation.** `03_cross_validation.ipynb` expects all images of a dataset in one folder per class (`figshare/data3064_cros/`, `kaggle/archive5_cros/`), i.e. the training, validation and test images merged. Create these folders with:

```bash
python preprocessing/prepare_cross_validation.py --src figshare/data3064 --out figshare/data3064_cros
python preprocessing/prepare_cross_validation.py --src kaggle/kaggel_7023 --out kaggle/archive5_cros
```

The runs used TensorFlow 2.20. Results (mean ± SD over five folds): Figshare accuracy 94.52 ± 1.77 %, macro F1 93.75 ± 2.00 %; Kaggle accuracy 96.84 ± 0.92 %, macro F1 96.77 ± 0.94 %. The evaluation fold was also used for checkpoint selection. The weights of the individual folds are not included.

To evaluate without retraining, skip `01_training.ipynb`: the evaluation notebooks load the pretrained weights. They reproduce the reported test accuracies of 95.42 % (Figshare) and 97.56 % (Kaggle).

**Training settings.** Images 224 × 224 grayscale, scaled to [0, 1]. Augmentation (training set only): rotation ±20°, horizontal and vertical flips, width/height shift ±20 %, brightness [0.1, 0.7]. KerasTuner RandomSearch: 30 trials × 30 epochs, seed 42, objective validation accuracy. Final training: up to 100 epochs, batch size 16, categorical cross-entropy, constant learning rate, early stopping on validation loss (patience 40, best weights restored), checkpoint at the lowest validation loss.

| Selected hyperparameters | Figshare | Kaggle |
|---|---|---|
| Optimizer, learning rate | AdamW, 1e-4 | Adam, 1e-4 |
| Dropout, L2 | 0.5, 1e-4 | 0.2, 1e-5 |
| Filters (stages 1–4), head | 24/96/128/192, 256 | 64/96/96/192, 256 |
| Parameters | 1,108,549 | 1,074,730 |

## Intended use

This is research code. HRA-Net was evaluated retrospectively on public benchmark datasets with an image-level split, and it is not a medical device. It must not be used for clinical diagnosis.

## Citation

If you use this code, please cite the paper (reference will be added after publication).

## License

The code is released under the MIT License (see `LICENSE`). The datasets are subject to the licenses of their original publishers.
