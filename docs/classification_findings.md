# Classification: Booking Cancellation

## Setup

The target is `IsCanceled`, with the intended prediction point at booking
creation. The available prepared feature matrix includes `ADR`,
`EstTotalPrice`, and one-hot encoded `Country` features. The source
preprocessing feature list omits `ReservationStatus`, `ReservationStatusDate`,
`AssignedRoomType`, `RoomChanged`, `BookingChanges`, and `DaysInWaitingList`.
The price features are treated as the quoted price and estimated booking total
at booking creation.

The classification-local `get_split()` reads the raw source CSV and returns the
fixed 70/15/15 split. It mirrors the existing classification preprocessing,
fits scaling and encoding on training rows only, and keeps validation/test
rows separate. It is a temporary Member 4 adapter, not Member 2's shared
pipeline.

## Baseline and tuned comparison

Selection and tuning use F1, with stratified 5-fold CV on the provisional
training portion. The threshold for each configuration is selected by
maximizing validation F1. The selected configuration is the one with the
highest mean CV F1; ties are broken by lower CV standard deviation and then
shorter CV wall time.

| Model | Configuration | CV F1 mean ± std | Validation F1 | Validation PR-AUC |
|---|---|---:|---:|---:|
| Logistic Regression | Baseline | 0.6064 ± 0.0102 | 0.6699 | 0.6968 |
| Logistic Regression | Tuned | 0.6604 ± 0.0047 | 0.6688 | 0.6826 |
| Random Forest | Baseline | 0.6737 ± 0.0027 | 0.7124 | 0.7757 |
| Random Forest | Tuned | **0.7072 ± 0.0039** | **0.7157** | **0.7893** |
| HistGradientBoosting | Baseline | 0.6746 ± 0.0075 | 0.7141 | 0.7862 |
| HistGradientBoosting | Tuned | 0.6808 ± 0.0065 | 0.7186 | 0.7916 |

The selected winner is a tuned Random Forest with `class_weight=balanced`,
`max_depth=30`, `max_features=0.5`, `min_samples_leaf=8`, and
`n_estimators=300`. Its validation threshold is 0.4350.

The one-time test evaluation produced accuracy 0.7946, precision 0.6194,
recall 0.8302, F1 0.7095, ROC-AUC 0.8902, and PR-AUC 0.7883. The test
confusion matrix (actual rows, predicted columns; not canceled then canceled)
is `[[4328, 1226], [408, 1995]]`.

The cancellation prevalence is about 30%, so an always-not-canceled classifier
would obtain about 70% accuracy while detecting no cancellations. The
validation accuracy should therefore be read alongside recall, F1, PR-AUC, and
the confusion matrix.

## Country sensitivity and leakage

The no-country Random Forest was tuned separately with the same search budget.
Removing all `Country_*` columns changed mean CV F1 from 0.7072 to 0.6559 and
validation F1 from 0.7157 to 0.6765. The separate tuning search selected the
same parameter combination as the full-country model, so it did not recover
the lost performance. Country is predictive in this experiment, but that does
not establish that it is safe at booking creation: it may be completed later
in the booking lifecycle.

The requested direct outcome leaks and post-booking fields are absent from the
prepared feature matrix. `ADR` and `EstTotalPrice` are retained on the stated
assumption that they are quoted at booking creation.

## Error analysis and pending work

The test error profile is saved in `outputs/classification_error_analysis.csv`.
The model missed 408 cancellations (false negatives) and produced 1,226 false
cancellation alerts (false positives). False negatives tend to have lower
`LeadTime`, fewer nights, and more special requests; false positives tend to
have higher `LeadTime`, higher price/estimated total, and more guests.
These are aggregate feature means, not a row-level explanation.

The saved artifact is `artifacts/classification_best.joblib`; it contains the
fitted model, threshold, feature columns, model metadata, and Country option.
Because this is a classification-local adapter, the artifact currently stores
the preprocessed model rather than a raw-booking pipeline. Member 2's shared
pipeline remains the final application integration handoff.

The Member 1 handoff is
`outputs/classification_member1_handoff.json`. It identifies the tuned
classifier artifact, threshold, parameters, and the Logistic Regression setup
for PCA/LDA comparisons.
