# Classification: Booking Cancellation

## Setup

The target is `IsCanceled`, with the intended prediction point at booking
creation. The available prepared feature matrix includes `ADR`,
`EstTotalPrice`, and one-hot encoded `Country` features. The source
preprocessing feature list omits `ReservationStatus`, `ReservationStatusDate`,
`AssignedRoomType`, `RoomChanged`, `BookingChanges`, and `DaysInWaitingList`.
The price features are treated as the quoted price and estimated booking total
at booking creation.

These are provisional experiments on the legacy, already-preprocessed training
CSV. The shared `get_split()` and raw-data pipeline are not yet available. The
current 15% validation split is carved from the legacy training CSV; the legacy
test CSV is deliberately not read or evaluated.

## Baseline and tuned comparison

Selection and tuning use F1, with stratified 5-fold CV on the provisional
training portion. The threshold for each configuration is selected by
maximizing validation F1. The selected configuration is the one with the
highest mean CV F1; ties are broken by lower CV standard deviation and then
shorter CV wall time.

| Model | Configuration | CV F1 mean ± std | Validation F1 | Validation PR-AUC |
|---|---|---:|---:|---:|
| Logistic Regression | Baseline | 0.6029 ± 0.0061 | 0.6685 | 0.7122 |
| Logistic Regression | Tuned | 0.6602 ± 0.0050 | 0.6702 | 0.6995 |
| Random Forest | Baseline | 0.6715 ± 0.0114 | 0.7090 | 0.7696 |
| Random Forest | Tuned | **0.7081 ± 0.0072** | **0.7186** | **0.7854** |
| HistGradientBoosting | Baseline | 0.6762 ± 0.0067 | 0.7085 | 0.7799 |
| HistGradientBoosting | Tuned | 0.6762 ± 0.0060 | 0.7085 | 0.7799 |

The provisional winner is a tuned Random Forest with `class_weight=balanced`,
`max_depth=30`, `max_features=sqrt`, `min_samples_leaf=2`, and
`n_estimators=100`. Its validation threshold is 0.4355. Validation accuracy,
precision, recall, F1, ROC-AUC, and PR-AUC are 0.8064, 0.6407, 0.8180,
0.7186, 0.8932, and 0.7854 respectively. Its validation confusion matrix
(actual rows, predicted columns; not canceled then canceled) is
`[[3560, 882], [350, 1573]]`.

The cancellation prevalence is about 30%, so an always-not-canceled classifier
would obtain about 70% accuracy while detecting no cancellations. The
validation accuracy should therefore be read alongside recall, F1, PR-AUC, and
the confusion matrix.

## Country sensitivity and leakage

For the provisional winning Random Forest configuration, removing all
`Country_*` columns changed mean CV F1 from 0.7081 to 0.6544 and validation F1
from 0.7186 to 0.6680. Country is predictive in this experiment, but that
does not establish that it is safe at booking creation: it may be completed
later in the booking lifecycle. Do not treat this as clearance to deploy
Country; rerun the comparison using the shared raw-data split and decide whether
Country is actually available at prediction time.

The requested direct outcome leaks and post-booking fields are absent from the
prepared feature matrix. `ADR` and `EstTotalPrice` are retained on the stated
assumption that they are quoted at booking creation. The current preprocessing
fit scaling and category encoding on the entire legacy training partition
before this script made its validation split and CV folds. Consequently these
scores are provisional and may contain preprocessing leakage. Once the shared
pipeline is available, preprocessing must be fitted within each CV fold and
within the training portion only, followed by one evaluation on the official
test partition.

## Error analysis and pending work

The current prepared CSVs do not retain raw booking rows or a reliable
booking-level mapping, so false positives and false negatives cannot yet be
described by booking characteristics. Complete that analysis against the
official validation/test records after Member 2's loader and fixed split are
available. Also pending: Member 1's classifier handoff, the official one-time
test evaluation, the full preprocessing-plus-classifier artifact with its
threshold, and final ROC/PR/confusion plots for the official split. The current
validation plots and per-configuration metrics are in `outputs/`.
