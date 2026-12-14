# City Hotel Booking Demand

This project builds a complete machine learning workflow for the City Hotel booking dataset (`H2.csv`). The goal is to analyze hotel booking behavior, compare multiple modeling approaches, and prepare a reusable ML project structure for milestone-based development.

## Project goals

- Explore the dataset and understand booking patterns
- Build regression and classification baselines
- Run unsupervised clustering to find booking segments
- Apply dimensionality reduction for visualization and analysis
- Compare model performance across approaches
- Tune hyperparameters where appropriate
- Save outputs, trained artifacts, and evaluation reports
- Provide a simple project entry point for running workflows

## Repository structure

```text
City-Hotel-Booking-Demand/
├── README.md
├── main.py
├── config.yaml
├── requirements.txt
├── .gitignore
├── src/
│   ├── __init__.py
│   ├── data/
│   │   ├── H2.csv
│   │   └── __init__.py
│   ├── preprocessing/
│   │   └── __init__.py
│   ├── features/
│   │   └── __init__.py
│   ├── regression/
│   │   └── __init__.py
│   ├── classification/
│   │   └── __init__.py
│   ├── clustering/
│   │   └── __init__.py
│   ├── tuning/
│   │   └── __init__.py
│   ├── evaluation/
│   │   └── __init__.py
│   └── inference/
│       └── __init__.py
├── artifacts/
├── outputs/
├── tests/
├── docs/
│   └── README.md
└── .gitignore
```

## Setup

1. Create and activate a virtual environment.
2. Install dependencies:

```bash
pip install -r requirements.txt
```

3. Place the hotel dataset in the `src/data/` folder as:

```text
src/data/H2.csv
```

## Running the project

From the project root:

```bash
python main.py
```

This entry file is the main project launcher and can later be extended to call the data loading, preprocessing, modeling, and evaluation modules.

## Planned workflow

### 1. Data loading
- Load the dataset from `src/data/H2.csv`
- Check column names and data types
- Validate the schema before modeling

### 2. Preprocessing
- Handle missing values
- Convert columns to numeric where needed
- Scale/normalize features for algorithms that require it

### 3. Regression
- Train regression models to predict numerical booking outcomes
- Compare model performance using appropriate metrics

### 4. Classification
- Build classification models for booking-related target variables
- Evaluate using accuracy, precision, recall, F1, and confusion matrix

### 5. Clustering (Task C — Complete)
- Leakage-free booking-behaviour feature set (`LeadTime`, `TotalNights`, `WeekendShare`, `TotalGuests`, `HasKids`, `IsRepeatedGuest`, `HasParking`, `TotalOfSpecialRequests`, `MarketSegment`, `CustomerType`), strictly excluding `IsCanceled`, `ReservationStatus`, `ReservationStatusDate`, `AssignedRoomType`, `BookingChanges`, `DaysInWaitingList`, `PreviousCancellations`, and `ADR`.
- Balanced mixed-type preprocessing + PCA retaining >= 90% variance, saved to `artifacts/clustering_preprocessor.joblib`.
- Baseline vs. tuned comparison across **4 clustering algorithms** (`K-Means`, `Agglomerative`, `GMM`, `DBSCAN`) scored on the same fixed 10,000-row evaluation sample using Silhouette, Davies-Bouldin, Calinski-Harabasz, and multi-seed ARI stability.
- Includes PCA scree plot, K-Means elbow/silhouette curves, truncated hierarchical dendrogram, GMM BIC plot, DBSCAN k-distance plot, 2D PCA comparison, and post-hoc business segment profiling.

Run Task C via the CLI:

```bash
python main.py cluster --prepare            # Build clustering data, PCA scree plot & saved preprocessor
python main.py cluster --algorithm all      # Run all 4 algorithms (baseline + tuning), plots & interpretation
python main.py cluster --algorithm kmeans   # Run a single algorithm (kmeans | agglomerative | gmm | dbscan)
python main.py cluster --view               # View saved comparison, configs & segment profiles (no retraining)
python main.py cluster --assign             # Assign a new booking to a segment using saved artifacts
```

### 6. Model comparison and tuning
- Compare baseline models
- Tune hyperparameters using validation strategies
- Save the best-performing settings

### 7. Outputs and artifacts
- Save model metrics as CSV files
- Save visualizations in `outputs/`
- Save trained model artifacts in `artifacts/`

### 8. Documentation
- Keep milestone notes and summaries in `docs/`
- Record assumptions, key findings, and limitations

## Tools and libraries

- Python
- pandas
- NumPy
- scikit-learn
- matplotlib
- seaborn
- joblib

## Notes

This repository is structured as a scalable ML project template, but the actual modeling code can be added progressively as the project milestones advance.

## Future improvements

- Add separate scripts for each major task
- Add unit tests for data validation and preprocessing
- Implement a CLI for training and evaluation
- Save inference-ready model files
- Add a web or desktop interface if required by the project specification
