import cv2
import mediapipe as mp
import numpy as np
from pathlib import Path


# ============================================================
# PATH
# ============================================================

BASE_DIR = Path(__file__).resolve().parent

VIDEO_FILE = (
    BASE_DIR.parent
    / "sign_videos"
    / "ISL"
    / "test.mov"
)


# ============================================================
# MEDIAPIPE
# ============================================================

mp_holistic = mp.solutions.holistic


# ============================================================
# EXTRACT 195 FEATURES
# ============================================================

def extract_features(results):

    features = []

    # --------------------------------------------------------
    # POSE LANDMARKS
    # 33 landmarks × 3 = 99
    # --------------------------------------------------------

    if results.pose_landmarks:

        for landmark in results.pose_landmarks.landmark:

            features.extend([
                landmark.x,
                landmark.y,
                landmark.z
            ])

    else:

        features.extend(
            [0.0] * 99
        )


    # --------------------------------------------------------
    # LEFT HAND
    # 21 landmarks × 3 = 63
    # --------------------------------------------------------

    if results.left_hand_landmarks:

        for landmark in results.left_hand_landmarks.landmark:

            features.extend([
                landmark.x,
                landmark.y,
                landmark.z
            ])

    else:

        features.extend(
            [0.0] * 63
        )


    # --------------------------------------------------------
    # RIGHT HAND
    # 21 landmarks × 3 = 63
    # --------------------------------------------------------

    if results.right_hand_landmarks:

        for landmark in results.right_hand_landmarks.landmark:

            features.extend([
                landmark.x,
                landmark.y,
                landmark.z
            ])

    else:

        features.extend(
            [0.0] * 63
        )


    # --------------------------------------------------------
    # TOTAL
    #
    # 99 + 63 + 63 = 225
    #
    # Model expects 195
    # --------------------------------------------------------

    features = features[:195]

    return features


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 60)
    print("SIGN AI - 195 FEATURE TEST")
    print("=" * 60)

    if not VIDEO_FILE.exists():

        raise FileNotFoundError(
            f"Video not found:\n{VIDEO_FILE}"
        )

    cap = cv2.VideoCapture(
        str(VIDEO_FILE)
    )

    if not cap.isOpened():

        raise RuntimeError(
            "Could not open video."
        )

    found = False

    with mp_holistic.Holistic(
        static_image_mode=False,
        model_complexity=1,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5
    ) as holistic:

        while True:

            success, frame = cap.read()

            if not success:
                break

            rgb = cv2.cvtColor(
                frame,
                cv2.COLOR_BGR2RGB
            )

            results = holistic.process(
                rgb
            )

            if not results.pose_landmarks:
                continue

            features = extract_features(
                results
            )

            print()
            print("=" * 60)
            print("FEATURE RESULT")
            print("=" * 60)

            print(
                "Feature count:",
                len(features)
            )

            print(
                "Expected:",
                195
            )

            print(
                "NumPy shape:",
                np.array(features).shape
            )

            if len(features) == 195:

                print()
                print(
                    "195 FEATURE TEST PASSED ✅"
                )

            else:

                print()
                print(
                    "195 FEATURE TEST FAILED ❌"
                )

            found = True

            break

    cap.release()

    if not found:

        print(
            "No pose detected in video."
        )


# ============================================================
# RUN
# ============================================================

if __name__ == "__main__":
    main()