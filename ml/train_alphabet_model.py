import os
import cv2
import joblib
import numpy as np

from pathlib import Path
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report

import mediapipe as mp


# ============================================================
# PATHS
# ============================================================

BASE_DIR = Path(__file__).resolve().parent

DATASET_DIR = (
    BASE_DIR
    / "dataset"
    / "ISL"
    / "alphabets"
)

MODEL_DIR = (
    BASE_DIR
    / "models"
)

MODEL_DIR.mkdir(
    parents=True,
    exist_ok=True
)


MODEL_FILE = (
    MODEL_DIR
    / "isl_alphabet_model.pkl"
)

LABEL_FILE = (
    MODEL_DIR
    / "isl_labels.pkl"
)


# ============================================================
# MEDIAPIPE
# ============================================================

mp_hands = mp.solutions.hands


# ============================================================
# EXTRACT 21 HAND LANDMARKS
# ============================================================

def extract_landmarks(
    image
):

    with mp_hands.Hands(

        static_image_mode=True,

        max_num_hands=1,

        model_complexity=1,

        min_detection_confidence=0.3

    ) as hands:

        rgb = cv2.cvtColor(
            image,
            cv2.COLOR_BGR2RGB
        )

        results = hands.process(
            rgb
        )


        if not results.multi_hand_landmarks:

            return None


        hand = (
            results.multi_hand_landmarks[0]
        )


        wrist = hand.landmark[0]


        features = []


        for point in hand.landmark:

            x = point.x - wrist.x
            y = point.y - wrist.y
            z = point.z - wrist.z


            features.extend([

                x,
                y,
                z

            ])


        if len(features) != 63:

            return None


        return np.asarray(
            features,
            dtype=np.float32
        )


# ============================================================
# AUGMENT LANDMARKS
# ============================================================

def augment_landmarks(
    features,
    count=80
):

    samples = []


    base = features.copy()


    # Original
    samples.append(
        base
    )


    for _ in range(
        count - 1
    ):

        sample = base.copy()


        # ----------------------------------------------------
        # Small translation / position variation
        # ----------------------------------------------------

        translation_x = np.random.normal(
            0,
            0.015
        )

        translation_y = np.random.normal(
            0,
            0.015
        )


        for i in range(
            0,
            63,
            3
        ):

            sample[i] += (
                translation_x
            )

            sample[i + 1] += (
                translation_y
            )


        # ----------------------------------------------------
        # Scale variation
        # ----------------------------------------------------

        scale = np.random.normal(
            1.0,
            0.025
        )


        for i in range(
            0,
            63,
            3
        ):

            sample[i] *= scale
            sample[i + 1] *= scale
            sample[i + 2] *= scale


        # ----------------------------------------------------
        # Landmark noise
        # ----------------------------------------------------

        noise = np.random.normal(
            0,
            0.003,
            size=63
        ).astype(
            np.float32
        )


        sample += noise


        samples.append(
            sample
        )


    return samples


# ============================================================
# LOAD DATASET
# ============================================================

def load_dataset():

    X = []
    y = []

    print()
    print("=" * 60)
    print("        LOADING ISL ALPHABET DATASET")
    print("=" * 60)


    image_files = sorted(

        DATASET_DIR.glob(
            "*.png"
        )

    )


    if not image_files:

        raise FileNotFoundError(

            f"No PNG files found in:\n"
            f"{DATASET_DIR}"

        )


    print(
        "Images found:",
        len(image_files)
    )


    for image_file in image_files:

        label = (
            image_file
            .stem
            .upper()
        )


        print(
            f"\nProcessing: {label}"
        )


        image = cv2.imread(
            str(image_file)
        )


        if image is None:

            print(
                "  ERROR: Could not read image"
            )

            continue


        features = extract_landmarks(
            image
        )


        if features is None:

            print(
                "  WARNING: No hand detected"
            )

            continue


        print(
            "  Hand landmarks detected"
        )


        augmented = augment_landmarks(
            features,
            count=80
        )


        X.extend(
            augmented
        )


        y.extend(

            [label] *
            len(augmented)

        )


        print(
            "  Samples created:",
            len(augmented)
        )


    if not X:

        raise RuntimeError(

            "No hand landmarks could be extracted "
            "from the alphabet images."

        )


    X = np.asarray(
        X,
        dtype=np.float32
    )


    y = np.asarray(
        y
    )


    return X, y


# ============================================================
# TRAIN
# ============================================================

def train():

    X, y = load_dataset()


    print()
    print("=" * 60)
    print("DATASET READY")
    print("=" * 60)


    print(
        "Total samples:",
        len(X)
    )


    print(
        "Features:",
        X.shape[1]
    )


    print(
        "Classes:",
        sorted(
            np.unique(y)
        )
    )


    # ========================================================
    # TRAIN / TEST SPLIT
    # ========================================================

    X_train, X_test, y_train, y_test = (

        train_test_split(

            X,
            y,

            test_size=0.20,

            random_state=42,

            stratify=y

        )

    )


    print()
    print(
        "Training samples:",
        len(X_train)
    )

    print(
        "Testing samples:",
        len(X_test)
    )


    # ========================================================
    # RANDOM FOREST
    # ========================================================

    print()
    print(
        "Training Random Forest..."
    )


    model = RandomForestClassifier(

        n_estimators=300,

        max_depth=None,

        min_samples_split=2,

        min_samples_leaf=1,

        random_state=42,

        n_jobs=-1

    )


    model.fit(
        X_train,
        y_train
    )


    # ========================================================
    # TEST
    # ========================================================

    predictions = model.predict(
        X_test
    )


    accuracy = accuracy_score(

        y_test,
        predictions

    )


    print()
    print("=" * 60)
    print("MODEL RESULTS")
    print("=" * 60)


    print(
        f"Accuracy: {accuracy * 100:.2f}%"
    )


    print()
    print(
        classification_report(
            y_test,
            predictions,
            zero_division=0
        )
    )


    # ========================================================
    # LABELS
    # ========================================================

    labels = sorted(

        np.unique(y)

    )


    # ========================================================
    # SAVE MODEL
    # ========================================================

    joblib.dump(

        model,

        MODEL_FILE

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
        "Model:",
        MODEL_FILE
    )


    print(
        "Labels:",
        LABEL_FILE
    )


    print()
    print(
        "ISL ALPHABET MODEL READY!"
    )


# ============================================================
# MAIN
# ============================================================

if __name__ == "__main__":

    try:

        train()

    except Exception as error:

        print()
        print(
            "TRAINING ERROR:"
        )

        print(
            error
        )

        raise