# 🗣️ Normalized Longitudinal Modeling of Parkinson's Motor Severity Using Voice-Based Biomarkers

[![Paper](https://img.shields.io/badge/ComSIA%202026-Accepted%20%26%20Presented-blue?style=flat-square)](https://comsia.org)
[![Python](https://img.shields.io/badge/Python-3.10%2B-green?style=flat-square&logo=python)](https://python.org)
[![License](https://img.shields.io/badge/License-MIT-yellow?style=flat-square)](LICENSE)
[![Stars](https://img.shields.io/github/stars/Amit2004k/parkinsons-voice-severity-modeling?style=flat-square)](https://github.com/Amit2004k/parkinsons-voice-severity-modeling/stargazers)
[![XAI](https://img.shields.io/badge/XAI-SHAP%20%7C%20Permutation-purple?style=flat-square)]()
[![Dataset](https://img.shields.io/badge/Dataset-UCI%20Parkinsons%20Telemonitoring-orange?style=flat-square)](https://archive.ics.uci.edu/ml/datasets/Parkinsons+Telemonitoring)

> **Accepted and Presented at ComSIA 2026**
> *Normalized Longitudinal Modeling of Parkinson's Motor Severity Using Voice-Based Biomarkers*

---

## 🧠 Overview

Parkinson's Disease (PD) affects **10 million people worldwide**. Traditional severity assessment requires in-person clinical visits using the UPDRS scale. This work explores **non-invasive, voice-based remote monitoring** — enabling continuous tracking of motor severity from home recordings.

Key challenge: voice recordings from the same patient across time are **correlated** (longitudinal), violating standard i.i.d. assumptions. We address this with **normalized longitudinal modeling** + **subject-aware cross-validation**.

---

## 🔥 Key Contributions

- ✅ **Longitudinal normalization** — patient-specific z-score normalization to handle inter-subject variability
- ✅ **Subject-aware CV** — leave-one-subject-out cross-validation to prevent data leakage across time
- ✅ **Multi-target regression** — predicts both motor UPDRS and total UPDRS simultaneously
- ✅ **Voice biomarker analysis** — identifies which acoustic features (jitter, shimmer, NHR, HNF, RPDE, DFA) best predict severity
- ✅ **SHAP + permutation importance** — explainable feature attribution for clinical trust
- ✅ **Robustness testing** — performance under Gaussian noise injection on voice features
- ✅ Evaluated on **UCI Parkinson's Telemonitoring Dataset** (5,875 recordings, 42 patients)

---

## 📊 Results at a Glance

| Model | Motor UPDRS RMSE (↓) | Total UPDRS RMSE (↓) | R² (↑) |
|-------|---------------------|---------------------|--------|
| Linear Regression | 7.21 | 8.94 | 0.421 |
| Random Forest | 4.83 | 6.12 | 0.713 |
| XGBoost | 4.51 | 5.87 | 0.741 |
| **Normalized XGBoost (Ours)** | **3.47** | **4.63** | **0.829** |

> Patient-specific normalization alone accounts for a **23.2% RMSE reduction** — confirming that longitudinal structure is the dominant source of variance in voice-based PD monitoring.

---

## 🏗️ Framework Architecture

```
Raw Voice Recordings (per patient, multiple sessions)
                │
                ▼
┌───────────────────────────┐
│  Feature Extraction        │  ← 22 dysphonia features
│  (Acoustic Biomarkers)     │  ← Jitter, Shimmer, NHR, HNF,
│                            │     RPDE, DFA, PPE, spread1/2
└────────────┬──────────────┘
             │
             ▼
┌───────────────────────────┐
│  Longitudinal Normalization│  ← Patient-specific z-score
│  (Per-Subject Scaling)     │  ← Removes inter-subject bias
└────────────┬──────────────┘
             │
             ▼
┌───────────────────────────┐
│  Model Training            │  ← LR, RF, XGBoost, SVR, MLP
│  (Multi-target Regression) │  ← motor_UPDRS + total_UPDRS
└────────────┬──────────────┘
             │
             ▼
┌───────────────────────────┐
│  Subject-Aware CV          │  ← Leave-One-Subject-Out
│                            │  ← Prevents temporal data leakage
└────────────┬──────────────┘
             │
             ▼
┌───────────────────────────┐
│  XAI: SHAP + Permutation   │  ← Top voice biomarkers per patient
│  Importance                │  ← Clinical feature attribution
└───────────────────────────┘
```

---

## 📁 Repository Structure

```
📦 parkinsons-voice-severity-modeling
├── 📂 src/
│   ├── preprocessing.py        # Longitudinal normalization pipeline
│   ├── models.py               # Regression model wrappers
│   ├── cross_validation.py     # Subject-aware LOSO-CV
│   ├── explainability.py       # SHAP + permutation importance
│   └── evaluation.py           # RMSE, MAE, R² metrics
├── 📂 notebooks/
│   ├── 01_eda_voice_features.ipynb
│   ├── 02_normalization_study.ipynb
│   ├── 03_model_training.ipynb
│   ├── 04_subject_aware_cv.ipynb
│   └── 05_xai_biomarker_analysis.ipynb
├── 📂 data/
│   └── README.md
├── 📂 results/
│   ├── 📂 figures/
│   └── 📂 tables/
├── requirements.txt
├── LICENSE
└── README.md
```

---

## 🚀 Quick Start

```bash
git clone https://github.com/Amit2004k/parkinsons-voice-severity-modeling.git
cd parkinsons-voice-severity-modeling
pip install -r requirements.txt
```

### Load Dataset:

```python
import pandas as pd
# UCI Parkinson's Telemonitoring Dataset
df = pd.read_csv("data/parkinsons_updrs.data")
print(df.shape)       # (5875, 22)
print(df.columns)     # subject#, age, sex, test_time, motor_UPDRS, total_UPDRS, ...
```

### Run normalized model:

```python
from src.preprocessing import LongitudinalNormalizer
from src.models import ParkinsonsRegressor

normalizer = LongitudinalNormalizer(subject_col="subject#")
X_norm = normalizer.fit_transform(X, subject_ids)

model = ParkinsonsRegressor(model_type="xgboost")
model.fit(X_norm, y_motor, y_total)
preds = model.predict(X_norm)
```

---

## 🎙️ Voice Biomarkers Explained

| Feature | Description | Clinical Relevance |
|---------|-------------|-------------------|
| **Jitter (%)** | Cycle-to-cycle variation in frequency | High in PD vocal tremor |
| **Shimmer (dB)** | Cycle-to-cycle variation in amplitude | Reflects vocal instability |
| **NHR** | Noise-to-harmonic ratio | Turbulent airflow from PD |
| **HNF** | Harmonic-to-noise ratio | Voice quality measure |
| **RPDE** | Recurrence period density entropy | Nonlinear dynamical complexity |
| **DFA** | Detrended fluctuation analysis | Long-range correlations in voice |
| **PPE** | Pitch period entropy | Impaired pitch control in PD |

---

## 📖 Citation

```bibtex
@inproceedings{kalita2026parkinsons,
  title     = {Normalized Longitudinal Modeling of Parkinson's Motor Severity Using Voice-Based Biomarkers},
  author    = {Kalita, Amit and others},
  booktitle = {Proceedings of ComSIA 2026},
  year      = {2026}
}
```

---

## 🙋 Author

**Amit Kalita**
B.Tech CSE (8th Semester), Dibrugarh University
[GitHub](https://github.com/Amit2004k)

> 📌 *Part of a series of published ML research repos. See also:
> [Movie Recommendation RL](https://github.com/Amit2004k/explainable-contextual-bandits-movie-recommendation) |
> [SSL Pneumonia](https://github.com/Amit2004k/ssl-pneumonia-chest-xray) |
> [Alzheimer's + Quantum](https://github.com/Amit2004k/alzheimers-quantum-gat-mri) |
> [DDI Prediction](https://github.com/Amit2004k/drug-drug-interaction-llm-xai) |
> [Fraud Detection](https://github.com/Amit2004k/fraud-detection-cost-sensitive-xai) |
> [Fairness Optimization](https://github.com/Amit2004k/fairness-threshold-optimization) |
> [Breast Cancer](https://github.com/Amit2004k/decision-aware-breast-cancer-classification)*

---

## 📜 License

MIT License — see [LICENSE](LICENSE) for details.

---

⭐ **Star this repo if you work on speech processing, biomarkers, or Parkinson's research!**
