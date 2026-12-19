# Generative AI-Enhanced Data Augmentation for Robust Real-Time Type 2 Diabetes Prediction in IoT-Enabled Web-Based Digital Health Platforms

[![Conference](https://img.shields.io/badge/IEEE%20ICWR-2026%20(pp.%20440--446)-00629B?style=flat&logo=ieee&logoColor=white)](https://ieeexplore.ieee.org/)
[![Python](https://img.shields.io/badge/Python-3.10%2B%20(tested%20on%203.13)-3776AB?style=flat&logo=python&logoColor=white)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg?style=flat)](LICENSE)

Official code and experimental repository for the **IEEE ICWR 2026** paper:

> **Generative AI-Enhanced Data Augmentation for Robust Real-Time Type 2 Diabetes Prediction in IoT-Enabled Web-Based Digital Health Platforms**
> Karlo Abnoosian, Soroush Bayat, Mina Gholami, Mobina Shokouhi, and Sina Bayat
> *IEEE International Conference on Web Research (ICWR 2026)*, pp. 440–446.

---

## Overview

Class imbalance and limited clinical sample sizes can significantly degrade the reliability of real-time Type 2 Diabetes (T2D) risk prediction models deployed in IoT-enabled digital health platforms. This repository provides the preprocessing, data augmentation, and deep learning evaluation pipeline comparing three tabular augmentation techniques against unaugmented baselines across two clinical datasets:

- **Datasets**
  - **PIMA Indian Diabetes (`diabetes.csv`)**: 2,000 samples × 9 columns (8 clinical features + `Outcome`), stratified 80/20 split (1,600 train / 400 test; minority class `1` at 34.2%).
  - **Pabna Bangladesh Diabetes Dataset — BDD (`DIABETES DATASET.csv`)**: 465 samples × 9 aligned columns (8 features + `Outcome`), stratified 80/20 split (372 train / 93 test; minority class `0` at 19.9% in train).
- **Preprocessing**: Domain-specific zero-value median imputation (`Glucose`, `BloodPressure`, `SkinThickness`, `Insulin`, `BMI`) and `[0, 1]` Min-Max scaling prior to stratified train/test splitting.
- **Augmentation Methods** (applied strictly to training splits):
  1. **Original** (unaugmented baseline)
  2. **Gaussian Noise Injection** (`smart_gaussian_augment`, additive normal noise $\sigma = 0.05$ clipped to $[0, 1]$)
  3. **SMOTE** (Synthetic Minority Over-sampling Technique via `imbalanced-learn`)
  4. **CTGAN** (Conditional Tabular Generative Adversarial Network via `sdv`, trained for 100 epochs on the minority class)
- **Models & Evaluation**:
  - **Baseline Deep Learning Models (TensorFlow/Keras)**: Multi-Layer Perceptron (**MLP**) and 1D Convolutional Neural Network (**CNN**) with `BatchNormalization`, `Dropout`, balanced class weights, early stopping, learning-rate scheduling, and F1-optimal threshold tuning.
  - **Hyperparameter-Tuned Models (scikit-learn & PyTorch)**: Grid-searched `MLPClassifier` and a lightweight `SimpleCNN` with fine-grained probability threshold optimization (`0.25`–`0.65`).
  - **Statistical Validation**: Paired *t*-test comparing MLP vs. CNN and one-way ANOVA evaluating augmentation method effects on F1-Score.

---

## Repository Structure

```text
ICWR2026/
├── data/
│   ├── raw/
│   │   ├── diabetes.csv                          # Raw PIMA Indian Diabetes dataset
│   │   └── DIABETES DATASET.csv                  # Raw Pabna (BDD) diabetes dataset
│   └── augmented/
│       ├── pima_train_original.csv               # Stratified PIMA training split (1,600 rows)
│       ├── pima_train_gaussian.csv               # Gaussian-augmented PIMA training split (2,147 rows)
│       ├── pima_train_smote.csv                  # SMOTE-augmented PIMA training split (2,147 rows)
│       ├── pima_train_ctgan.csv                  # CTGAN-augmented PIMA training split (2,147 rows)
│       ├── pima_test_original.csv                # Held-out PIMA test split (400 rows)
│       ├── bdd_train_original.csv                # Stratified BDD training split (372 rows)
│       ├── bdd_train_gaussian.csv                # Gaussian-augmented BDD training split (594 rows)
│       ├── bdd_train_smote.csv                   # SMOTE-augmented BDD training split (594 rows)
│       ├── bdd_train_ctgan.csv                   # CTGAN-augmented BDD training split (594 rows)
│       └── bdd_test_original.csv                 # Held-out BDD test split (93 rows)
├── figures/
│   ├── PIMA_all_methods_class_comparison.png     # Class balance comparison across PIMA methods
│   ├── BDD_all_methods_class_comparison.png      # Class balance comparison across BDD methods
│   └── comparison_plots.png                      # Multi-panel model performance & statistical summary
├── notebooks/
│   ├── data_preprocess.ipynb                     # Preprocessing, augmentation, and verification
│   └── models.ipynb                              # MLP/CNN training, tuning, and statistical analysis
├── .gitignore
├── LICENSE
├── README.md
└── requirements.txt
```

---

## Quick Start & Reproduction

### 1. Clone the Repository

```bash
git clone https://github.com/soroushxy/ICWR2026.git
cd ICWR2026
```

### 2. Set Up the Python Environment

```bash
python -m venv venv
# Linux / macOS:
source venv/bin/activate
# Windows (PowerShell):
.\venv\Scripts\Activate.ps1

pip install --upgrade pip
pip install -r requirements.txt
```

### 3. Run the Notebooks

All paths in the notebooks are configured relative to the `notebooks/` directory (`../data/...` and `../figures/...`). Launch Jupyter from the repository root and run the notebooks in order:

```bash
jupyter notebook
```

1. **`notebooks/data_preprocess.ipynb`**: Loads raw CSVs from `data/raw/`, performs median imputation, normalization, and stratified splitting, generates `Gaussian`, `SMOTE`, and `CTGAN` augmented training sets in `data/augmented/`, saves class-balance plots in `figures/`, and runs the dataset integrity verification check.
2. **`notebooks/models.ipynb`**: Loads the prepared datasets from `data/augmented/`, trains and evaluates the Keras MLP and 1D-CNN baselines, performs paired *t*-test and ANOVA analyses, generates `figures/comparison_plots.png`, and runs the hyperparameter-tuned `MLPClassifier` and PyTorch `SimpleCNN` experiments.

---

## Experimental Results

All values below are taken directly from the recorded outputs in [`notebooks/models.ipynb`](notebooks/models.ipynb).

### Baseline Deep Learning Evaluation (Keras MLP & 1D-CNN)

| Dataset | Augmentation | Model | F1-Score | ROC-AUC | Best Threshold |
| :--- | :--- | :--- | :---: | :---: | :---: |
| **PIMA** | Original | MLP | 0.7667 | 0.9024 | 0.55 |
| **PIMA** | Original | CNN | 0.6210 | 0.7896 | 0.50 |
| **PIMA** | SMOTE | MLP | 0.7619 | 0.8880 | 0.55 |
| **PIMA** | SMOTE | CNN | 0.7548 | 0.9065 | 0.45 |
| **PIMA** | Gaussian | MLP | 0.7829 | 0.9135 | 0.50 |
| **PIMA** | Gaussian | CNN | 0.7849 | 0.9168 | 0.60 |
| **PIMA** | CTGAN | MLP | 0.7603 | 0.9053 | 0.50 |
| **PIMA** | CTGAN | CNN | 0.7571 | 0.9145 | 0.55 |
| **BDD** | Original | MLP | **0.9595** | **0.9744** | 0.40 |
| **BDD** | Original | CNN | 0.9459 | 0.9488 | 0.55 |
| **BDD** | SMOTE | MLP | 0.8916 | 0.6472 | 0.35 |
| **BDD** | SMOTE | CNN | 0.8862 | 0.6814 | 0.30 |
| **BDD** | Gaussian | MLP | 0.9510 | 0.9687 | 0.30 |
| **BDD** | Gaussian | CNN | 0.8862 | 0.6415 | 0.30 |
| **BDD** | CTGAN | MLP | 0.9437 | 0.9687 | 0.30 |
| **BDD** | CTGAN | CNN | 0.8862 | 0.7632 | 0.30 |

- **Paired *t*-test (MLP vs. CNN F1-Score)**: $t = 2.0502$, $p = 0.0795$ (no statistically significant difference at $\alpha = 0.05$).
- **One-Way ANOVA (Augmentation Method Effect on F1-Score)**: MLP ($F = 0.0453$, $p = 0.9854$), CNN ($F = 0.0531$, $p = 0.9817$).

### Hyperparameter-Tuned Evaluation (`MLPClassifier` & PyTorch `SimpleCNN`)

| Dataset | Augmentation | MLP (F1-Score) | CNN (F1-Score) |
| :--- | :--- | :---: | :---: |
| **PIMA** | Original | **0.9358** | 0.8173 |
| **PIMA** | SMOTE | 0.9197 | 0.9155 |
| **PIMA** | Gaussian | 0.9268 | **0.9203** |
| **PIMA** | CTGAN | 0.9185 | 0.9087 |
| **BDD** | Original | **1.0000** | **0.9867** |
| **BDD** | SMOTE | 0.9510 | 0.9577 |
| **BDD** | Gaussian | 0.9510 | 0.9577 |
| **BDD** | CTGAN | 0.9510 | 0.9577 |

### Performance Comparison Plots

![Model Performance Comparison Plots](figures/comparison_plots.png)

---

## Citation

If you use this repository or build upon our work, please cite our IEEE ICWR 2026 paper:

```bibtex
@inproceedings{abnoosian2026generative,
  author    = {Abnoosian, Karlo and Bayat, Soroush and Gholami, Mina and Shokouhi, Mobina and Bayat, Sina},
  title     = {Generative AI-Enhanced Data Augmentation for Robust Real-Time Type 2 Diabetes Prediction in IoT-Enabled Web-Based Digital Health Platforms},
  booktitle = {2026 International Conference on Web Research (ICWR)},
  year      = {2026},
  pages     = {440--446},
  organization = {IEEE}
}
```

---

## License

This project is released under the [MIT License](LICENSE).
