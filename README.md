# City Hotel Booking Demand — End-to-End Machine Learning System (CSE382)

Complete modular machine learning application built on the **City Hotel (`H2.csv`)** booking demand dataset (`79,330` bookings, `31` source variables), integrating **Task A (ADR Regression)**, **Task B (IsCanceled Classification)**, **PCA / LDA Dimensionality Reduction (Section 9)**, **Task C (Unsupervised Customer Segmentation)**, saved `.joblib` inference artifacts, a unified CLI (`main.py`), and a real-time **FastAPI Web GUI (`app.py` / `main.py gui`)**.

- **GitHub Repository:** https://github.com/Yahia-F21/City-Hotel-Booking-Demand
- **Contributors (GitHub Accounts):** `Yahia-F21`, `AhmedHossam-exe`, `YoussefAhmed-cmd`, `Ahmed Hashem`, `YassinBassem2006`

---

## Interactive Web GUI & Real-Time Predictions (ML Studio)

Launch the self-contained FastAPI web interface (loads all 5 saved `.joblib` artifacts once at startup with **zero retraining** and streams live predictions in **~50–75 ms** as you adjust any slider or dropdown):

```bash
python main.py gui
# or equivalently:
python app.py
```

Open **http://127.0.0.1:8000** (opens automatically unless `--no-browser` is passed).

### GUI Showcase

#### 1. Real-Time Multi-Task Predictor (Live ADR, Cancellation Risk & Customer Segment)
Every slider, dropdown, or quick guest preset updates **Task A (Predicted ADR & Est. Stay Revenue)**, **Task B (Cancellation Probability Gauge with 43.5% Threshold)**, and **Task C (Customer Segment & Hotel Action)** in real time — plus supports a custom quoted-ADR what-if override and Dark/Light themes.

![Real-Time Multi-Task Predictor](docs/screenshots/gui_realtime_predictor.png)

#### 2. Live What-If Scenario & High-Risk Cancellation Alert
Switching to a high-risk group booking (`LeadTime = 195d`, `Non Refund`, `Groups`) instantly updates the animated gauge (`99.3% Likely to Cancel`), switches the assigned persona (`Cluster 2 — Advance Standard Leisure Stays`), and appends to the **Live What-If Comparison Log**.

![Live What-If High-Risk Scenario](docs/screenshots/gui_whatif_high_risk.png)

#### 3. Task A — Regression Comparison & Hyperparameter Search Spaces
Displays baseline vs. tuned models (`LinearRegression`, `KNN`, `RandomForest`, `XGBoost`, PCA, and `LightGBM Optuna`), training & tuning times, and documented search spaces / best configurations.

![Regression Comparison Tab](docs/screenshots/gui_regression_tab.png)

#### 4. Task B — Classification Comparison, Fit Times & Search Spaces
Shows Stratified 5-fold CV F1, validation/test metrics, Country sensitivity audit, decision threshold tuning (`0.4350`), CV/fit times, and full hyperparameter search spaces.

![Classification Comparison and Search Spaces Tab](docs/screenshots/gui_classification_tab.png)

#### 5. Task C — 3-Algorithm Unsupervised Clustering & Search Spaces
Compares **K-Means**, **Agglomerative**, and **GMM** (baseline vs. tuned, all passing unsupervised guardrails with `target_labels_used_in_tuning = FALSE`), alongside search spaces, 5-seed ARI stability, and fit times.

![Clustering 3-Algorithm Comparison and Search Spaces Tab](docs/screenshots/gui_clustering_tab.png)

#### 6. Discovered Guest Personas & Actionable Hotel Strategies
Profiles all 5 segments discovered by **K-Means (`k = 5`)** with post-hoc ADR and cancellation outcomes (strictly excluded from clustering inputs) and tailored hotel recommendations.

![Discovered Customer Segments](docs/screenshots/gui_clustering_personas.png)

#### 7. Saved Artifact Manager (Zero Retraining on Startup)
Inspects all 5 preloaded `.joblib` artifacts with file sizes and provides one-click local rebuild controls.

![Saved Artifact Manager Modal](docs/screenshots/gui_artifacts_modal.png)

---

## Project Architecture

```text
City-Hotel-Booking-Demand/
├── README.md
├── requirements.txt
├── config.yaml                 # Centralized project config (Tasks A, B, C)
├── main.py                     # Unified end-to-end CLI application
├── app.py                      # Direct launcher for the FastAPI Web GUI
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
│   │   ├── common.py, data.py, features.py, features_added.py, models.py
│   │   ├── train.py, train_baseline.py, tune.py, run_test_set.py, plots.py
│   │   ├── predict.py, regression_baseline.py, lightgbm_baseline.py
│   │   └── sample_booking.json, search_spaces.json
│   ├── classification/
│   │   ├── data.py, baseline.py, train.py
│   ├── clustering/
│   │   ├── config.py, evaluation.py, algorithms.py
│   │   └── run_clustering.py, interpret.py, kmeans_baseline_m1.py
│   ├── tuning/
│   │   └── lightgbm_tuning.py
│   ├── evaluation/
│   │   └── pca_lda_comparison.py
│   ├── inference/
│   │   ├── classification_inference.py
│   │   └── clustering_inference.py
│   └── web/
│       ├── server.py           # FastAPI real-time inference & analytics API
│       └── index.html          # Self-contained interactive GUI (zero CDN)
├── artifacts/                  # Saved preprocessors & models (keep locally for demo; exclude .joblib from ZIP)
├── outputs/                    # Comparison CSVs, tuning logs, EDA & model figures
├── docs/
│   ├── classification_findings.md
│   └── screenshots/            # Live GUI screenshots embedded in this README
└── tests/
    ├── test_regression.py      # 15 regression, leakage & artifact unit tests
    └── test_web_api.py         # 6 FastAPI real-time GUI & overview tests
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

### 1. Launch Interactive Web GUI
```bash
python main.py gui                              # Launch on http://127.0.0.1:8000 and open browser
python main.py gui --port 8000 --no-browser     # Launch headless / custom port
python app.py                                   # Equivalent standalone launcher
```

### 2. Dataset Analysis & EDA
```bash
python main.py analyze
```

### 3. Model Comparison & PCA / LDA Evaluation (Instant, Saved Outputs)
```bash
python main.py evaluate --task all                      # Regression, Classification, PCA/LDA, and Clustering tables
python main.py evaluate --task regression
python main.py evaluate --task classification
python main.py evaluate --task clustering
python main.py evaluate --task pca_lda                  # View Original vs. PCA vs. LDA comparisons
python main.py evaluate --task pca_lda --run-pca-lda    # Re-run Classification PCA/LDA experiment
```

### 4. Hyperparameter Tuning Inspection / Execution (Sections 11 & 12)
```bash
python main.py tune --task all                          # Inspect search spaces, fit times & best configs (no retraining)
python main.py tune --task regression --run             # Re-run Regression RandomizedSearchCV tuning
python main.py tune --task regression --model lightgbm --run   # Re-run LightGBM Optuna tuning
python main.py tune --task classification --run
python main.py tune --task clustering --run
```

### 5. Live Predictions Using Saved Artifacts (Zero Retraining)
```bash
# All 3 tasks together on one booking (ADR + Cancellation Risk + Customer Segment)
python main.py predict --task all --input src/regression/sample_booking.json
python main.py predict --task all --interactive

# Individual task predictions
python main.py predict --task regression --input src/regression/sample_booking.json
python main.py predict --task classification --input src/regression/sample_booking.json
python main.py predict --task clustering --input src/regression/sample_booking.json
```

### 6. Task C — Clustering Commands
```bash
python main.py cluster --prepare              # Build clustering data, PCA scree plot & preprocessor artifact
python main.py cluster --algorithm all        # Run all 3 algorithms (K-Means, Agglomerative, GMM), plots & interpretation
python main.py cluster --algorithm kmeans     # Run a single algorithm (kmeans | agglomerative | gmm)
python main.py cluster --view                 # View saved comparison, configs & segment profiles
python main.py cluster --assign               # Interactive segment assignment using saved artifacts
```

### 7. Fast-Rebuild Local Inference Artifacts & Run Tests
```bash
python main.py train --task regression --fast       # Rebuild artifacts/regression_best.joblib from saved best params
python main.py train --task classification --fast   # Rebuild artifacts/classification_preprocessor.joblib
python -m unittest discover -s tests -p "test_*.py" -v   # Run all 21 regression, leakage & GUI API unit tests
```

---

## Summary of Selected Models

| Task | Models Evaluated (Baseline vs. Tuned) | Selected Deployed Model | Key Test / Evaluation Results |
|---|---|---|---|
| **Task A — Regression (`ADR`)** | LinearRegression, KNN, RandomForest, XGBoost, LightGBM (Optuna) + PCA comparison (23 PCs = 95.2% var) | **XGBoost (Tuned)** | Test **MAE = 7.87**, **RMSE = 14.18**, **R² = 0.8706** (Fit: `4.37s`) |
| **Task B — Classification (`IsCanceled`)** | LogisticRegression, RandomForest, HistGradientBoosting (+ Country sensitivity + Original vs. PCA vs. LDA) | **Random Forest (Tuned, threshold = 0.435)** | Test **Accuracy = 79.46%**, **F1 = 0.7095**, **ROC-AUC = 0.8902**, **PR-AUC = 0.7883** (Fit: `92.98s`) |
| **Task C — Clustering (Unsupervised)** | K-Means (full), Agglomerative (10k + dendrogram), GMM (full + BIC) — all passing guardrails | **K-Means (Tuned, k = 5)** | **Silhouette = 0.2408**, **DB = 1.3172**, **CH = 2370.0**, **5-Seed ARI = 0.9940** (Fit: `0.586s`); 5 segments separating unseen ADR (€97–€154) & cancel rate (20%–43%) |

---

## Submission Note (CSE382 Section 17)
## Part 1: PCA, LDA and the Application

Part 1 was developed by Yassin Bassem (`YassinBassem2006`). Some of its original commits appear under another account because that work was done on a teammate's laptop.

It answers two questions: does reducing the number of columns help the models, and how does a user reach the models without opening the code?

**PCA / LDA experiment** (`src/evaluation/pca_lda_comparison.py`)
- 2 classifiers (Logistic Regression and HistGradientBoosting) x 3 representations: Original, PCA (90% variance) and LDA (1 component).
- PCA and LDA are fitted on training data only, inside scikit-learn Pipelines and CV folds, so there is no leakage.
- Regression has its own comparison: Original vs. PCA (95% variance, 23 PCs).
- Results: `outputs/classification_pca_lda_comparison.csv` and `outputs/regression_pca_comparison.csv`.

**Application layer**
- CLI: `main.py` (`evaluate`, `predict`, `gui` and the other commands).
- Inference: `src/inference/classification_inference.py` and `src/inference/clustering_inference.py` (saved artifacts, zero retraining).
- Web app: `src/web/server.py` (FastAPI) and `src/web/index.html`; tests in `tests/test_web_api.py`.
- Full guide: [docs/part1_pca_lda_and_application.md](docs/part1_pca_lda_and_application.md)

```bash
python main.py evaluate --task pca_lda                  # show saved PCA/LDA tables
python main.py evaluate --task pca_lda --run-pca-lda    # re-run the experiment
python main.py gui                                      # start the web app
```

---
- Keep all generated `artifacts/*.joblib` files locally for the live discussion/demonstration.
- Exclude `artifacts/*.joblib` binary files from the submitted ZIP archive; regenerate them cleanly anytime using the commands above.
