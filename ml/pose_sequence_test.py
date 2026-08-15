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

NUM_FRAMES = 8


# ============================================================
# MEDIAPIPE
# ============================================================

mp_holistic = mp.solutions.holistic


# ============================================================
# EXTRACT 195 FEATURES
# ============================================================

def extract_features(results):

    features = []

    # Pose: 33 × 3 = 99
    if results.pose_landmarks:

        for landmark in results.pose_landmarks.landmark:

            features.extend([
                landmark.x,
                landmark.y,
                landmark.z
            ])

    else:

        features.extend([0.0] * 99)


    # Left hand: 21 × 3 = 63
    if results.left_hand_landmarks:

        for landmark in results.left_hand_landmarks.landmark:

            features.extend([
                landmark.x,
                landmark.y,
                landmark.z
            ])

    else:

        features.extend([0.0] * 63)


    # Right hand: 21 × 3 = 63
    if results.right_hand_landmarks:

        for landmark in results.right_hand_landmarks.landmark:

            features.extend([
                landmark.x,
                landmark.y,
                landmark.z
            ])

    else:

        features.extend([0.0] * 63)


    # 225 -> 195
    return features[:195]


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 60)
    print("SIGN AI - POSE SEQUENCE TEST")
    print("=" * 60)

    cap = cv2.VideoCapture(
        str(VIDEO_FILE)
    )

    if not cap.isOpened():

        raise RuntimeError(
            f"Could not open video:\n{VIDEO_FILE}"
        )


    total_frames = int(
        cap.get(cv2.CAP_PROP_FRAME_COUNT)
    )


    # Select 8 evenly spaced frame numbers
    frame_indices = np.linspace(
        0,
        total_frames - 1,
        NUM_FRAMES
    ).astype(int)


    print()
    print("Total video frames:", total_frames)
    print("Selected frames:", frame_indices.tolist())


    sequence = []


    with mp_holistic.Holistic(
        static_image_mode=False,
        model_complexity=1,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5
    ) as holistic:

        for index in frame_indices:

            cap.set(
                cv2.CAP_PROP_POS_FRAMES,
                int(index)
            )

            success, frame = cap.read()

            if not success:

                print(
                    f"Could not read frame {index}"
                )

                sequence.append(
                    [0.0] * 195
                )

                continue


            rgb = cv2.cvtColor(
                frame,
                cv2.COLOR_BGR2RGB
            )


            results = holistic.process(
                rgb
            )


            features = extract_features(
                results
            )


            sequence.append(
                features
            )


    cap.release()


    # ========================================================
    # NUMPY
    # ========================================================

    pose_sequence = np.array(
        sequence,
        dtype=np.float32
    )


    print()
    print("=" * 60)
    print("POSE SEQUENCE RESULT")
    print("=" * 60)

    print(
        "Shape:",
        pose_sequence.shape
    )

    print(
        "Expected:",
        (8, 195)
    )


    if pose_sequence.shape == (8, 195):

        print()
        print(
            "POSE SEQUENCE TEST PASSED ✅"
        )

    else:

        print()
        print(
            "POSE SEQUENCE TEST FAILED ❌"
        )


# ============================================================
# RUN
# ============================================================

if __name__ == "__main__":

    main()