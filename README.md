# City Hotel Booking Demand — End-to-End Machine Learning System (CSE382)

Complete modular machine learning application built on the **City Hotel (`H2.csv`)** booking demand dataset (`79,330` bookings, `31` source variables), integrating **Task A (ADR Regression)**, **Task B (IsCanceled Classification)**, **PCA / LDA Dimensionality Reduction**, **Task C (Unsupervised Clustering)**, saved inference artifacts, and a unified CLI application (`main.py`).

- **GitHub Repository:** https://github.com/Yahia-F21/City-Hotel-Booking-Demand
- **Contributors (GitHub Accounts):** `Yahia-F21`, `AhmedHossam-exe`, `YoussefAhmed-cmd`, `Ahmed Hashem`

---

## Project Architecture

```text
City-Hotel-Booking-Demand/
├── README.md
├── requirements.txt
├── config.yaml                 # Centralized project config (Tasks A, B, C)
├── main.py                     # Unified end-to-end CLI application
├── src/
│   ├── data/
│   │   ├── H2.csv              # City Hotel dataset only (no H1 merge)
│   │   └── output data/        # Prepared splits & aligned original rows
│   ├── preprocessing/
│   │   ├── EDAploting.ipynb
│   │   ├── preprocessing_regression.py
│   │   ├── preprocessing_classification.py
│   │   └── preprocessing_clustering.py
│   ├── features/
│   │   └── clustering_features.py
│   ├── regression/
│   │   ├── data.py, features.py, train.py, predict.py
│   │   ├── regression_baseline.py, lightgbm_baseline.py
│   │   ├── sample_booking.json, search_spaces.json
│   ├── classification/
│   │   ├── data.py, baseline.py, train.py
│   ├── clustering/
│   │   ├── config.py, evaluation.py, algorithms.py
│   │   ├── run_clustering.py, interpret.py, kmeans_baseline_m1.py
│   ├── tuning/
│   │   └── lightgbm_tuning.py
│   ├── evaluation/
│   │   └── pca_lda_comparison.py
│   └── inference/
│       ├── classification_inference.py
│       └── clustering_inference.py
├── artifacts/                  # Saved preprocessors & models (keep locally for demo; exclude .joblib from ZIP)
├── outputs/                    # Comparison CSVs, tuning logs, EDA & model figures
├── docs/
│   └── classification_findings.md
└── tests/
    └── test_regression.py
```

---

## Environment Setup

1. Create and activate a Python 3.12+ virtual environment.
2. Install all dependencies:

```bash
pip install -r requirements.txt
```

3. Ensure the City Hotel dataset is located at `src/data/H2.csv`.

---

## Exact CLI Commands (`main.py`)

All tasks can be inspected, evaluated, trained, tuned, and used for live predictions directly from the project root without opening source code or notebooks:

### 1. Dataset Analysis & EDA
```bash
python main.py analyze
```

### 2. Model Comparison & PCA / LDA Evaluation (Instant, Saved Outputs)
```bash
python main.py evaluate --task all            # Regression, Classification, PCA/LDA, and Clustering tables
python main.py evaluate --task regression
python main.py evaluate --task classification
python main.py evaluate --task pca_lda        # View Original vs. PCA vs. LDA comparisons
python main.py evaluate --task pca_lda --run-pca-lda   # Re-run Classification PCA/LDA experiment
```

### 3. Hyperparameter Tuning Inspection / Execution
```bash
python main.py tune --task all                # Inspect search spaces & best tuned configs (no retraining)
python main.py tune --task regression --run   # Re-run Regression RandomizedSearchCV tuning
python main.py tune --task regression --model lightgbm --run   # Re-run LightGBM Optuna tuning
python main.py tune --task classification --run
python main.py tune --task clustering --run
```

### 4. Live Predictions Using Saved Artifacts (Zero Retraining)
```bash
# All 3 tasks together on one booking (ADR + Cancellation Risk + Customer Segment)
python main.py predict --task all --input src/regression/sample_booking.json
python main.py predict --task all --interactive

# Individual task predictions
python main.py predict --task regression --input src/regression/sample_booking.json
python main.py predict --task classification --input src/regression/sample_booking.json
python main.py predict --task clustering --input src/regression/sample_booking.json
```

### 5. Task C — Clustering Commands
```bash
python main.py cluster --prepare              # Build clustering data, PCA scree plot & preprocessor artifact
python main.py cluster --algorithm all        # Run all 4 algorithms (baseline + tuning), plots & interpretation
python main.py cluster --algorithm kmeans     # Run a single algorithm (kmeans | agglomerative | gmm | dbscan)
python main.py cluster --view                 # View saved comparison, configs & segment profiles
python main.py cluster --assign               # Interactive segment assignment using saved artifacts
```

### 6. Fast-Rebuild Local Inference Artifacts & Run Tests
```bash
python main.py train --task regression --fast       # Rebuild artifacts/regression_best.joblib from saved best params
python main.py train --task classification --fast   # Rebuild artifacts/classification_preprocessor.joblib
python -m unittest discover -s tests -v             # Run all 15 regression & leakage unit tests
```

---

## Summary of Selected Models

| Task | Models Evaluated (Baseline vs. Tuned) | Selected Deployed Model | Key Test / Evaluation Results |
|---|---|---|---|
| **Task A — Regression (`ADR`)** | LinearRegression, KNN, RandomForest, XGBoost, LightGBM (Optuna) + PCA comparison (23 PCs = 95.2% var) | **XGBoost (Tuned)** | Test **MAE = 7.87**, **RMSE = 14.18**, **R² = 0.8706** |
| **Task B — Classification (`IsCanceled`)** | LogisticRegression, RandomForest, HistGradientBoosting (+ Country sensitivity + Original vs. PCA vs. LDA) | **Random Forest (Tuned, threshold = 0.435)** | Test **Accuracy = 79.46%**, **F1 = 0.7095**, **ROC-AUC = 0.8902**, **PR-AUC = 0.7883** |
| **Task C — Clustering (Unsupervised)** | K-Means (full), Agglomerative (10k + dendrogram), GMM (full + BIC), DBSCAN (10k + k-distance knee) | **K-Means (Tuned, k = 5)** | **Silhouette = 0.2408**, **DB = 1.3172**, **CH = 2369.96**, **5-Seed ARI = 0.9940**; 5 segments separating unseen ADR (€97–€154) & cancel rate (20%–43%) |

---

## Submission Note (CSE382 Section 17)
- Keep all generated `artifacts/*.joblib` files locally for the live discussion/demonstration.
- Exclude `artifacts/*.joblib` binary files from the submitted ZIP archive; regenerate them cleanly anytime using the commands above.
