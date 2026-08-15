import pandas as pd
import joblib

from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)


# ============================================================
# PATHS
# ============================================================

BASE_DIR = Path(__file__).resolve().parent

DATA_FILE = BASE_DIR / "landmarks.csv"

MODEL_DIR = BASE_DIR / "models"

MODEL_FILE = MODEL_DIR / "isl_alphabet_model.pkl"

LABEL_FILE = MODEL_DIR / "isl_labels.pkl"


# ============================================================
# MAIN
# ============================================================

def main():

    print()
    print("=" * 60)
    print("SIGN AI - ISL ALPHABET MODEL TRAINING")
    print("=" * 60)
    print()


    # --------------------------------------------------------
    # CHECK DATASET
    # --------------------------------------------------------

    if not DATA_FILE.exists():

        print(
            "ERROR: landmarks.csv not found."
        )

        print(
            f"Expected location:\n{DATA_FILE}"
        )

        print()
        print(
            "Run extract_landmarks.py first."
        )

        return


    # --------------------------------------------------------
    # LOAD DATA
    # --------------------------------------------------------

    print(
        "Loading landmark dataset..."
    )


    df = pd.read_csv(
        DATA_FILE
    )


    print(
        f"Total samples: {len(df)}"
    )


    # --------------------------------------------------------
    # REMOVE EMPTY VALUES
    # --------------------------------------------------------

    df = df.dropna()


    print(
        f"Samples after cleaning: {len(df)}"
    )


    # --------------------------------------------------------
    # FEATURES + LABEL
    # --------------------------------------------------------

    X = df.drop(
        columns=["label"]
    )


    y = df["label"]


    print()
    print(
        "Classes:"
    )

    print(
        sorted(
            y.unique()
        )
    )


    print()
    print(
        f"Number of classes: {y.nunique()}"
    )


    # --------------------------------------------------------
    # TRAIN / TEST SPLIT
    # --------------------------------------------------------

    X_train, X_test, y_train, y_test = train_test_split(

        X,
        y,

        test_size=0.20,

        random_state=42,

        stratify=y

    )


    print()
    print(
        f"Training samples: {len(X_train)}"
    )

    print(
        f"Testing samples: {len(X_test)}"
    )


    # --------------------------------------------------------
    # RANDOM FOREST
    # --------------------------------------------------------

    print()
    print(
        "Training Random Forest..."
    )


    model = RandomForestClassifier(

        n_estimators=300,

        max_depth=None,

        random_state=42,

        n_jobs=-1,

        class_weight="balanced"

    )


    model.fit(
        X_train,
        y_train
    )


    print(
        "Training completed."
    )


    # --------------------------------------------------------
    # PREDICTION
    # --------------------------------------------------------

    y_pred = model.predict(
        X_test
    )


    # --------------------------------------------------------
    # ACCURACY
    # --------------------------------------------------------

    accuracy = accuracy_score(
        y_test,
        y_pred
    )


    print()
    print("=" * 60)
    print(
        f"MODEL ACCURACY: {accuracy * 100:.2f}%"
    )
    print("=" * 60)


    # --------------------------------------------------------
    # CLASSIFICATION REPORT
    # --------------------------------------------------------

    print()
    print(
        "CLASSIFICATION REPORT"
    )

    print(
        classification_report(
            y_test,
            y_pred
        )
    )


    # --------------------------------------------------------
    # CONFUSION MATRIX
    # --------------------------------------------------------

    print()
    print(
        "CONFUSION MATRIX"
    )

    print(
        confusion_matrix(
            y_test,
            y_pred
        )
    )


    # --------------------------------------------------------
    # CREATE MODEL DIRECTORY
    # --------------------------------------------------------

    MODEL_DIR.mkdir(
        exist_ok=True
    )


    # --------------------------------------------------------
    # SAVE MODEL
    # --------------------------------------------------------

    joblib.dump(
        model,
        MODEL_FILE
    )


    # --------------------------------------------------------
    # SAVE LABELS
    # --------------------------------------------------------

    labels = sorted(
        y.unique()
    )


    joblib.dump(
        labels,
        LABEL_FILE
    )


    print()
    print("=" * 60)
    print("MODEL SAVED")
    print("=" * 60)

    print(
        f"Model:\n{MODEL_FILE}"
    )

    print(
        f"Labels:\n{LABEL_FILE}"
    )

    print()


# ============================================================
# RUN
# ============================================================

if __name__ == "__main__":

    main()