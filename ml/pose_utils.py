import numpy as np


def extract_195_features(results):
    """
    Current project 195-feature preprocessing.

    Current convention:
        Pose       : 33 x 3 = 99
        Left hand  : 21 x 3 = 63
        Right hand : first 33 values
        --------------------------------
        Total      : 195

    IMPORTANT:
    This is the current project convention.
    The original checkpoint's exact feature-selection
    procedure has not been independently verified.
    """

    features = []

    # ---------------------------------------------------------
    # POSE
    # 33 x 3 = 99
    # ---------------------------------------------------------

    if results.pose_landmarks:

        for lm in results.pose_landmarks.landmark:

            features.extend([
                float(lm.x),
                float(lm.y),
                float(lm.z)
            ])

    else:

        features.extend([0.0] * 99)

    # ---------------------------------------------------------
    # LEFT HAND
    # 21 x 3 = 63
    # ---------------------------------------------------------

    if results.left_hand_landmarks:

        for lm in results.left_hand_landmarks.landmark:

            features.extend([
                float(lm.x),
                float(lm.y),
                float(lm.z)
            ])

    else:

        features.extend([0.0] * 63)

    # ---------------------------------------------------------
    # RIGHT HAND
    # 21 x 3 = 63
    # ---------------------------------------------------------

    if results.right_hand_landmarks:

        for lm in results.right_hand_landmarks.landmark:

            features.extend([
                float(lm.x),
                float(lm.y),
                float(lm.z)
            ])

    else:

        features.extend([0.0] * 63)

    # ---------------------------------------------------------
    # CURRENT MODEL INPUT
    # ---------------------------------------------------------

    features = features[:195]

    if len(features) != 195:
        raise RuntimeError(
            f"Expected 195 pose features, got {len(features)}"
        )

    return np.asarray(
        features,
        dtype=np.float32
    )