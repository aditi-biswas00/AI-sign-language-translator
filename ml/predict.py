import joblib
import numpy as np

from pathlib import Path


# ============================================================
# PATHS
# ============================================================

BASE_DIR = Path(__file__).resolve().parent

MODEL_FILE = (
    BASE_DIR
    / "models"
    / "isl_alphabet_model.pkl"
)


LABEL_FILE = (
    BASE_DIR
    / "models"
    / "isl_labels.pkl"
)


# ============================================================
# LOAD MODEL
# ============================================================

model = None
labels = None


def load_model():

    global model
    global labels


    if not MODEL_FILE.exists():

        raise FileNotFoundError(
            f"Model not found:\n{MODEL_FILE}"
        )


    if not LABEL_FILE.exists():

        raise FileNotFoundError(
            f"Labels file not found:\n{LABEL_FILE}"
        )


    model = joblib.load(
        MODEL_FILE
    )


    labels = joblib.load(
        LABEL_FILE
    )


    print(
        "ISL model loaded successfully."
    )


# ============================================================
# PREDICT FROM LANDMARKS
# ============================================================

def predict_landmarks(
    landmarks
):

    if model is None:

        load_model()


    # --------------------------------------------------------
    # Validate
    # --------------------------------------------------------

    if not landmarks:

        return {
            "success": False,
            "prediction": None,
            "confidence": 0
        }


    # --------------------------------------------------------
    # Convert MediaPipe landmarks
    # --------------------------------------------------------

    features = []


    # Wrist = landmark 0

    wrist_x = landmarks[0]["x"]
    wrist_y = landmarks[0]["y"]
    wrist_z = landmarks[0]["z"]


    for point in landmarks:

        x = point["x"] - wrist_x
        y = point["y"] - wrist_y
        z = point["z"] - wrist_z


        features.extend([
            x,
            y,
            z
        ])


    # --------------------------------------------------------
    # Validate feature size
    # --------------------------------------------------------

    if len(features) != 63:

        return {
            "success": False,
            "prediction": None,
            "confidence": 0,
            "error": "Expected 63 landmark features"
        }


    # --------------------------------------------------------
    # NumPy
    # --------------------------------------------------------

    input_data = np.array(
        features,
        dtype=np.float32
    ).reshape(
        1,
        -1
    )


    # --------------------------------------------------------
    # PREDICT
    # --------------------------------------------------------

    prediction = model.predict(
        input_data
    )[0]


    # --------------------------------------------------------
    # CONFIDENCE
    # --------------------------------------------------------

    confidence = 0.0


    if hasattr(
        model,
        "predict_proba"
    ):

        probabilities = model.predict_proba(
            input_data
        )[0]


        confidence = float(
            np.max(
                probabilities
            )
        )


    # --------------------------------------------------------
    # RESULT
    # --------------------------------------------------------

    return {

        "success": True,

        "prediction": str(
            prediction
        ),

        "confidence": round(
            confidence,
            4
        )

    }


# ============================================================
# TEST
# ============================================================

if __name__ == "__main__":

    try:

        load_model()

        print()
        print(
            "Model is ready for prediction."
        )

        print(
            f"Classes: {labels}"
        )

    except Exception as error:

        print(
            "ERROR:",
            error
        )