# City Hotel Booking Demand - End-to-End Machine Learning System

Predicts what a hotel booking is worth, how likely it is to be cancelled, and which kind of guest
made it, from the booking details alone. Built on the City Hotel dataset (`H2.csv`, 79,330 bookings,
31 columns) for CSE382 Machine Learning at Ain Shams University.

Three trained models sit behind one FastAPI web app. Move a slider, get the nightly rate, a
cancellation probability and the guest segment in roughly 35-75 ms. The saved `.joblib` artifacts
load once at startup, so nothing is retrained at prediction time.

![ML Studio demo](docs/demo/mlstudio-demo.gif)

[Full 58-second walkthrough (MP4, 1280x800)](docs/demo/mlstudio-demo.mp4)

## What it does

| | Task | Question it answers | Model shipped |
|---|---|---|---|
| **A** | ADR regression | What nightly rate will this booking get? | XGBoost, tuned |
| **B** | Cancellation classification | Will this booking be cancelled? | Random Forest, tuned, threshold 0.435 |
| **C** | Guest segmentation | Which guest segment does it belong to? | K-Means, k = 5 |

All three predict at booking creation, before arrival and before any status change. Every
post-booking column is excluded from the inputs: `ReservationStatus`, `ReservationStatusDate`,
`BookingChanges`, `DaysInWaitingList`, `AssignedRoomType`, and anything derived from `ADR`
(`EstTotalPrice`). The excluded list is written out in `artifacts/regression_meta.json`.

A separate experiment (`src/evaluation/pca_lda_comparison.py`) checks whether compression helps:
original features beat both PCA (90% variance) and LDA (1 component) for the tree models, while a
single LDA component keeps about 99.6% of logistic regression's F1. Results in
`outputs/classification_pca_lda_comparison.csv` and `outputs/regression_pca_comparison.csv`.

## Results

| Task | Model | Test metrics | Source file |
|---|---|---|---|
| ADR regression | XGBoost (tuned, 800 trees, depth 10) | **MAE €7.87** · RMSE €14.18 · R² 0.8706 | `artifacts/regression_meta.json` |
| Cancellation | Random Forest (tuned, threshold 0.435) | **F1 0.7095** · ROC-AUC 0.8902 · PR-AUC 0.7883 · accuracy 79.46% | `outputs/classification_results.csv` |
| Segmentation | K-Means (k = 5, n_init 30) | **Silhouette 0.2408** · Davies-Bouldin 1.3172 · Calinski-Harabasz 2370 · 5-seed ARI 0.994 | `outputs/clustering/clustering_comparison.csv` |

Two files disagree slightly on the regression numbers: `artifacts/regression_meta.json` records MAE
7.8674, RMSE 14.1758, R² 0.8706 for the model saved in `artifacts/`, while
`outputs/regression_results.csv` records MAE 7.8566, RMSE 14.1632, R² 0.8708 from a separate
evaluation pass of the same tuned configuration. This README quotes the meta file, because that is
the artifact the app loads.

For context, the tuned XGBoost beats the linear reference (MAE €18.36) and tuned Random Forest
(MAE €8.31) on the same test split; the full comparison, including KNN, PCA variants and a LightGBM
Optuna run, is in `outputs/regression_results.csv` and `outputs/regression_lgbm_comparison.csv`.

### Guest segments found by K-Means

Post-hoc profiling only: `ADR`, `IsCanceled` and `PreviousCancellations` are never used as clustering
inputs. Source: `outputs/clustering/cluster_profiles.csv`.

| # | Segment | Share | Median lead / nights | Median ADR | Cancel rate |
|---|---|---|---|---|---|
| 0 | Family & Large-Party Stays | 11.9% | 76 d / 3 n | €154 | 43.3% |
| 1 | High-Engagement Custom Planners | 13.9% | 69 d / 3 n | €118 | 21.6% |
| 2 | Advance Standard Leisure Stays | 41.2% | 89 d / 4 n | €97 | 36.7% |
| 3 | Last-Minute Weekday & Business Stays | 21.5% | 8 d / 1 n | €98 | 20.3% |
| 4 | Short-Notice Weekend Getaways | 11.6% | 16 d / 2 n | €99 | 22.4% |

## The app

`python main.py gui` starts a self-contained FastAPI server (`src/web/server.py`) that serves the
interface in `src/web/index.html` and the JSON API behind it. No CDN, no build step.

**Real-time predictor.** Every slider and preset re-runs all three models. The what-if log keeps the
scenarios you tried so you can compare them.

![Real-time multi-task predictor](docs/screenshots/gui_realtime_predictor.png)

**High-risk scenario.** A group booking with 195 days of lead time and a non-refundable deposit
lands at 99.3% cancellation probability, above the tuned 43.5% threshold.

![High-risk scenario](docs/screenshots/gui_whatif_high_risk.png)

**Regression tab.** Baseline vs tuned comparison, the LightGBM side experiment, and the actual search
spaces and winning configurations.

![Regression tab](docs/screenshots/gui_regression_tab.png)

**Classification tab.** Validation and test metrics, the threshold sweep, and the error analysis that
separates false positives from false negatives.

![Classification tab](docs/screenshots/gui_classification_tab.png)

**Clustering tab.** All three algorithms against the unsupervised guardrails (no target labels in
tuning, minimum cluster share, maximum noise, 5-seed stability).

![Clustering tab](docs/screenshots/gui_clustering_tab.png)

**Discovered segments**, each with the hotel action it implies.

![Guest segments](docs/screenshots/gui_clustering_personas.png)

**PCA and LDA (Section 9).** Original vs PCA vs LDA for both classifiers, and original vs PCA for
regression.

![PCA and LDA tab](docs/screenshots/gui_pca_lda.png)

**Dataset and EDA.** Profile of `H2.csv` plus the saved EDA figures.

![Dataset and EDA tab](docs/screenshots/gui_eda.png)

**Artifact manager.** The five `.joblib` files the app loads at startup, with sizes and rebuild
buttons.

![Artifact manager](docs/screenshots/gui_artifacts_modal.png)

## Pipeline

1. **Clean.** 79,330 raw bookings, 25,902 exact duplicates removed, missing values imputed, `ADR`
   outliers at or above €1,000 dropped, leakage columns dropped. 53,042 rows remain.
2. **Engineer.** Arrival date becomes days since the first arrival; lead time and previous-booking
   counts are `log1p`; guest, night and parking counts are derived. Categorical levels below 1% of
   rows collapse into an `infrequent` bucket, which turns 378 raw levels into 53 columns and 67
   encoded features for regression.
3. **Split.** 70 / 15 / 15 train / validation / test (36,624 / 7,848 / 7,848 rows). Scaling and
   one-hot encoding are fitted inside the training split only.
4. **Tune.** RandomizedSearchCV over 5-fold CV on the training split; classification also tunes its
   decision threshold on validation; clustering is tuned on unsupervised criteria only (silhouette,
   Davies-Bouldin, Calinski-Harabasz) with stability across five seeds.
5. **Serve.** The winning pipelines are saved to `artifacts/` and loaded by the API, the CLI and the
   GUI. The test split is scored once, in `src/regression/run_test_set.py`.

## Project structure

```text
├── main.py                    unified CLI (gui, analyze, evaluate, tune, predict, cluster, train)
├── app.py                     launcher for the web GUI
├── config.yaml                paths, split ratios, search spaces, selected models
├── src/
│   ├── preprocessing/         three preprocessing scripts + EDA notebook
│   ├── regression/            training, tuning, test-set scoring, inference
│   ├── classification/        training, tuning, baseline
│   ├── clustering/            algorithms, evaluation, interpretation
│   ├── evaluation/            PCA / LDA comparison
│   ├── inference/             artifact-backed prediction for classification and clustering
│   └── web/                   FastAPI server + single-page interface
├── artifacts/                 saved preprocessors and models (not needed in the ZIP)
├── outputs/                   comparison CSVs, tuning logs, EDA and model figures
├── docs/
│   ├── demo/                  demo.mp4 and demo.gif
│   ├── screenshots/           the images above
│   └── classification_findings.md
└── tests/                     regression, leakage and web API tests
```

## Run it

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python main.py gui            # http://127.0.0.1:8000
```

The artifacts were built with scikit-learn 1.8. Loading them under another scikit-learn version
prints a version warning but predictions still work. To rebuild them from the saved best
parameters:

```bash
python main.py train --task regression --fast
python main.py train --task classification --fast
python -m unittest discover -s tests -p "test_*.py" -v
```

Without the GUI:

```bash
python main.py predict --task all --input src/regression/sample_booking.json
python main.py evaluate --task all
python main.py cluster --view
```

## Team

CSE382 Machine Learning, Ain Shams University, Faculty of Engineering. Submitted to Prof. Mahmoud
Khalil.

| Name | GitHub |
|---|---|
| Yahia Hash | [Yahia-F21](https://github.com/Yahia-F21) |
| Ahmed Hossam Khalil | [AhmedHossam-exe](https://github.com/AhmedHossam-exe) |
| Youssef Ahmed | [YoussefAhmed-cmd](https://github.com/YoussefAhmed-cmd) |
| Ahmed Hashem | [ahmedhashem165](https://github.com/ahmedhashem165) |
| Yassin Bassam | [YassinBassem2006](https://github.com/YassinBassem2006) |
