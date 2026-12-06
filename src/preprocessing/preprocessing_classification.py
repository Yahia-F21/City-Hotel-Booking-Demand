from pathlib import Path
import warnings

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler

warnings.filterwarnings("ignore", message="Found unknown categories")

<<<<<<< HEAD:src/preprocessing/preprocessing_data.py
RANDOM_STATE = 42
<<<<<<< Updated upstream:src/preprocessing/preprocessing_data.py
DROP_DUPLICATES = True   # your current choice; True removes ~1/3 of the rows (exact duplicates)
CLUSTER_PCA = True        # reduce the encoded clustering data with PCA (fitted on train only)
=======
DROP_DUPLICATES = True   # True removes ~1/3 of the rows (exact duplicates)
USE_PCA = False          # reduce the encoded data with PCA (fitted on train only)
USE_LDA = False          # reduce the encoded data with LDA (fitted on train only; 1 component for a binary target)
VAL_SIZE = 0.15
TEST_SIZE = 0.15
>>>>>>> Stashed changes:src/preprocessing/preprocessing_classification.py
=======
PROJECT_ROOT = Path(__file__).resolve().parents[2]
INPUT_CSV = PROJECT_ROOT / "src" / "data" / "H2.csv"
OUTPUT_ROOT = PROJECT_ROOT / "src" / "data" / "output data" / "Classification data"
>>>>>>> 3d065b8ee0f13a341ee413c00f5055466e2c478c:src/preprocessing/preprocessing_classification.py

RANDOM_STATE = 42
DROP_DUPLICATES = True   # True removes ~1/3 of the rows (exact duplicates)
USE_PCA = False          # reduce the encoded data with PCA (fitted on train only)
USE_LDA = True          # reduce the encoded data with LDA (fitted on train only; 1 component for a binary target)
VAL_SIZE = 0.15
TEST_SIZE = 0.15

df = pd.read_csv(INPUT_CSV)

# ----------------------------------------------------------
# Cleaning
# ----------------------------------------------------------
# strip padding from every text column (e.g. "HB      ", "       NULL")
for c in df.columns:
    if not pd.api.types.is_numeric_dtype(df[c]):
        df[c] = df[c].str.strip()

df["Company"] = df["Company"].transform(lambda x: np.nan if x == "NULL" else x)
df["Agent"] = df["Agent"].transform(lambda x: np.nan if x == "NULL" else x)

df["Children"] = df["Children"].fillna(0)
df["Country"] = df["Country"].fillna("unknown")

if DROP_DUPLICATES:
    df = df.drop_duplicates()

df = df[df["ADR"] < 1000]                                             # extreme outlier (5400)
df = df[(df["Adults"] + df["Children"] + df["Babies"]) > 0]           # zero guests
df = df[(df["StaysInWeekendNights"] + df["StaysInWeekNights"]) > 0]   # zero nights
df = df.copy().reset_index(drop=True)

# ----------------------------------------------------------
# Feature engineering
# ----------------------------------------------------------
df["TotalNights"] = df["StaysInWeekendNights"] + df["StaysInWeekNights"]
df["TotalGuests"] = df["Adults"] + df["Children"] + df["Babies"]
df["HasKids"] = ((df["Children"] + df["Babies"]) > 0).astype(int)
df["EstTotalPrice"] = df["ADR"] * df["TotalNights"]
df["HasAgent"] = df["Agent"].notna().astype(int)
df["HasCompany"] = df["Company"].notna().astype(int)
df["HasPrevCancellation"] = (df["PreviousCancellations"] > 0).astype(int)

# missing agent becomes its own category (must come AFTER HasAgent is computed)
df["Agent"] = df["Agent"].fillna("none").astype(str)

# month as a cycle, so December is next to January
MONTHS = ["January", "February", "March", "April", "May", "June", "July",
          "August", "September", "October", "November", "December"]
month_num = df["ArrivalDateMonth"].map({m: i + 1 for i, m in enumerate(MONTHS)})
df["MonthSin"] = np.sin(2 * np.pi * month_num / 12)
df["MonthCos"] = np.cos(2 * np.pi * month_num / 12)

# tame the long right tails
for c in ["LeadTime", "PreviousCancellations", "PreviousBookingsNotCanceled"]:
    df[c] = np.log1p(df[c])

# ----------------------------------------------------------
# Feature lists
# ----------------------------------------------------------
BASE_NUM = ["LeadTime", "ArrivalDateYear", "MonthSin", "MonthCos",
            "StaysInWeekendNights", "StaysInWeekNights",
            "TotalNights", "TotalGuests", "HasKids", "IsRepeatedGuest",
            "PreviousCancellations", "PreviousBookingsNotCanceled",
            "HasPrevCancellation", "RequiredCarParkingSpaces",
            "TotalOfSpecialRequests", "HasAgent", "HasCompany"]

CAT_COLS = ["Meal", "MarketSegment", "DistributionChannel", "DepositType",
            "CustomerType", "ReservedRoomType", "Country", "Agent"]


def make_preprocessor(num_cols, cat_cols=CAT_COLS):
    """Scales numeric columns and one-hot encodes categorical ones."""
    return ColumnTransformer(
        [("num", StandardScaler(), num_cols),
         ("cat", OneHotEncoder(
             handle_unknown="infrequent_if_exist",  # unseen levels -> "infrequent" bucket
             min_frequency=0.01,                    # levels under 1% of train rows -> bucket
             drop="if_binary",
             sparse_output=False), cat_cols)],
        verbose_feature_names_out=False)



def split_3way(X, y=None, stratify=False):
    """70% train / 15% validation / 15% test (optionally stratified on y)."""
    strat = y if stratify else None
    X_tr, X_tmp, y_tr, y_tmp = train_test_split(
        X, y, test_size=VAL_SIZE + TEST_SIZE, stratify=strat, random_state=RANDOM_STATE)
    strat = y_tmp if stratify else None
    X_va, X_te, y_va, y_te = train_test_split(
        X_tmp, y_tmp, test_size=TEST_SIZE / (VAL_SIZE + TEST_SIZE),
        stratify=strat, random_state=RANDOM_STATE)
    return X_tr, X_va, X_te, y_tr, y_va, y_te


def prepare(preprocessor, X_tr, X_va, X_te, y_tr=None, pca=False, lda=False):
    """Learn scaling/encoding (and PCA or LDA) from the TRAIN rows only,
    apply to train, validation and test. This only prepares the data; no model is trained."""
    assert not (pca and lda), "Enable only one of USE_PCA / USE_LDA"
    A = preprocessor.fit_transform(X_tr)
    B = preprocessor.transform(X_va)
    C = preprocessor.transform(X_te)
    cols = list(preprocessor.get_feature_names_out())
    if pca:
        p = PCA(n_components=0.90, random_state=RANDOM_STATE).fit(A)
        A, B, C = p.transform(A), p.transform(B), p.transform(C)
        cols = [f"PC{i + 1}" for i in range(A.shape[1])]
    elif lda:
        l = LinearDiscriminantAnalysis(n_components=1).fit(A, y_tr)
        A, B, C = l.transform(A), l.transform(B), l.transform(C)
        cols = [f"LD{i + 1}" for i in range(A.shape[1])]
    return (pd.DataFrame(A, columns=cols, index=X_tr.index),
            pd.DataFrame(B, columns=cols, index=X_va.index),
            pd.DataFrame(C, columns=cols, index=X_te.index))


# ----------------------------------------------------------
# Classification: IsCanceled
# ----------------------------------------------------------
# IsCanceled is the target only; it is not used in any feature.
# ADR and EstTotalPrice are known at booking time, so they are valid features here
cls_num = BASE_NUM + ["ADR", "EstTotalPrice"]
X = df[cls_num + CAT_COLS]
y = df["IsCanceled"]
X_tr, X_va, X_te, y_class_tr, y_class_va, y_class_te = split_3way(X, y, stratify=True)
X_class_tr, X_class_va, X_class_te = prepare(
    make_preprocessor(cls_num), X_tr, X_va, X_te, y_tr=y_class_tr,
    pca=USE_PCA, lda=USE_LDA)

# ----------------------------------------------------------
# Output: only the train / validation / test data
# ----------------------------------------------------------
if __name__ == "__main__":
    print("rows after cleaning:", len(df))
    print("Classification X (train/val/test):", X_class_tr.shape, X_class_va.shape, X_class_te.shape)
    print("Classification y (train/val/test):", y_class_tr.shape, y_class_va.shape, y_class_te.shape)

<<<<<<< HEAD:src/preprocessing/preprocessing_data.py
<<<<<<< Updated upstream:src/preprocessing/preprocessing_data.py
    # X_class_te.to_csv(r"output data unduplicated\Classification data\Classification test data.csv", index=False)
    # y_class_te.to_csv(r"output data unduplicated\Classification data\Classification test result.csv", index=False)
=======
    variant = "PCA" if USE_PCA else ("LDA" if USE_LDA else "original")
    output_dir = OUTPUT_ROOT / f"{variant} data"
    output_dir.mkdir(parents=True, exist_ok=True)
>>>>>>> 3d065b8ee0f13a341ee413c00f5055466e2c478c:src/preprocessing/preprocessing_classification.py

    X_class_tr.to_csv(output_dir / f"Classification train data {variant}.csv", index=False)
    y_class_tr.to_csv(output_dir / f"Classification train result {variant}.csv", index=False)

    X_class_va.to_csv(output_dir / f"Classification validation data {variant}.csv", index=False)
    y_class_va.to_csv(output_dir / f"Classification validation result {variant}.csv", index=False)

<<<<<<< HEAD:src/preprocessing/preprocessing_data.py
    # X_reg_te.to_csv(r"output data unduplicated\Regression data\Regression test data.csv", index=False)
    # y_reg_te.to_csv(r"output data unduplicated\Regression data\Regression test result.csv", index=False)
=======

    X_class_tr.to_csv(r"output data\Classification data\Classification train data.csv", index=False)
    y_class_tr.to_csv(r"output data\Classification data\Classification train result.csv", index=False)

    X_class_va.to_csv(r"output data\Classification data\Classification validation data.csv", index=False)
    y_class_va.to_csv(r"output data\Classification data\Classification validation result.csv", index=False)

    X_class_te.to_csv(r"output data\Classification data\Classification test data.csv", index=False)
    y_class_te.to_csv(r"output data\Classification data\Classification test result.csv", index=False)
>>>>>>> Stashed changes:src/preprocessing/preprocessing_classification.py
=======
    X_class_te.to_csv(output_dir / f"Classification test data {variant}.csv", index=False)
    y_class_te.to_csv(output_dir / f"Classification test result {variant}.csv", index=False)
>>>>>>> 3d065b8ee0f13a341ee413c00f5055466e2c478c:src/preprocessing/preprocessing_classification.py

