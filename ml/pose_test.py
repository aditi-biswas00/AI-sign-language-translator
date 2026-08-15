import cv2
import mediapipe as mp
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
# MEDIAPIPE HOLISTIC
# ============================================================

mp_holistic = mp.solutions.holistic


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 60)
    print("SIGN AI - POSE EXTRACTION TEST")
    print("=" * 60)

    print()
    print("Video:")
    print(VIDEO_FILE)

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

    total_frames = int(
        cap.get(cv2.CAP_PROP_FRAME_COUNT)
    )

    print()
    print("Total frames:", total_frames)

    frame_number = 0
    detected_frames = 0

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

            frame_number += 1

            # Every 5th frame
            if frame_number % 5 != 0:
                continue

            # BGR -> RGB
            rgb = cv2.cvtColor(
                frame,
                cv2.COLOR_BGR2RGB
            )

            results = holistic.process(
                rgb
            )

            if results.pose_landmarks:
                detected_frames += 1

    cap.release()

    print()
    print("=" * 60)
    print("POSE TEST RESULT")
    print("=" * 60)

    print(
        "Frames processed:",
        frame_number
    )

    print(
        "Frames with pose detected:",
        detected_frames
    )

    if detected_frames > 0:

        print()
        print("MEDIAPIPE HOLISTIC TEST PASSED ✅")

    else:

        print()
        print("NO POSE DETECTED ❌")


# ============================================================
# RUN
# ============================================================

if __name__ == "__main__":
    main()