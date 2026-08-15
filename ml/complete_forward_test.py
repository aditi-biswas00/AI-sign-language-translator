import sys
from pathlib import Path

import cv2
import numpy as np
import torch
import mediapipe as mp


# ============================================================
# PATHS
# ============================================================

BASE_DIR = Path(__file__).resolve().parent

CHECKPOINT = (
    BASE_DIR
    / "pretrained"
    / "model_best.pth"
)

VIDEO_FILE = (
    BASE_DIR.parent
    / "sign_videos"
    / "ISL"
    / "test.mov"
)


DEVICE = torch.device("cpu")

NUM_FRAMES = 8
IMAGE_SIZE = 224


# ============================================================
# IMPORT MODEL
# ============================================================

sys.path.insert(
    0,
    str(BASE_DIR)
)

from sentence_model import SentenceModel


# ============================================================
# LOAD VIDEO
# ============================================================

def load_video():

    cap = cv2.VideoCapture(
        str(VIDEO_FILE)
    )

    if not cap.isOpened():

        raise RuntimeError(
            f"Could not open:\n{VIDEO_FILE}"
        )

    total_frames = int(
        cap.get(
            cv2.CAP_PROP_FRAME_COUNT
        )
    )

    indices = np.linspace(
        0,
        total_frames - 1,
        NUM_FRAMES
    ).astype(int)

    frames = []

    for index in indices:

        cap.set(
            cv2.CAP_PROP_POS_FRAMES,
            int(index)
        )

        success, frame = cap.read()

        if not success:

            raise RuntimeError(
                f"Could not read frame {index}"
            )

        frame = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2RGB
        )

        frame = cv2.resize(
            frame,
            (
                IMAGE_SIZE,
                IMAGE_SIZE
            )
        )

        frame = frame.transpose(
            2,
            0,
            1
        )

        frames.append(
            frame
        )

    cap.release()

    video = np.stack(
        frames
    ).astype(
        np.float32
    )

    video /= 255.0

    video = torch.from_numpy(
        video
    )

    # (8,3,224,224)
    video = video.unsqueeze(0)

    # (1,8,3,224,224)
    return video


# ============================================================
# POSE
# ============================================================

def extract_pose():

    cap = cv2.VideoCapture(
        str(VIDEO_FILE)
    )

    if not cap.isOpened():

        raise RuntimeError(
            "Could not open video."
        )

    total_frames = int(
        cap.get(
            cv2.CAP_PROP_FRAME_COUNT
        )
    )

    indices = np.linspace(
        0,
        total_frames - 1,
        NUM_FRAMES
    ).astype(int)

    pose_sequence = []

    mp_holistic = mp.solutions.holistic

    with mp_holistic.Holistic(
        static_image_mode=False,
        model_complexity=1,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5
    ) as holistic:

        for index in indices:

            cap.set(
                cv2.CAP_PROP_POS_FRAMES,
                int(index)
            )

            success, frame = cap.read()

            if not success:

                raise RuntimeError(
                    f"Could not read frame {index}"
                )

            rgb = cv2.cvtColor(
                frame,
                cv2.COLOR_BGR2RGB
            )

            results = holistic.process(
                rgb
            )

            features = []

            # 33 pose = 99
            if results.pose_landmarks:

                for lm in results.pose_landmarks.landmark:

                    features.extend([
                        lm.x,
                        lm.y,
                        lm.z
                    ])

            else:

                features.extend(
                    [0.0] * 99
                )

            # 21 left hand = 63
            if results.left_hand_landmarks:

                for lm in results.left_hand_landmarks.landmark:

                    features.extend([
                        lm.x,
                        lm.y,
                        lm.z
                    ])

            else:

                features.extend(
                    [0.0] * 63
                )

            # 21 right hand = 63
            if results.right_hand_landmarks:

                for lm in results.right_hand_landmarks.landmark:

                    features.extend([
                        lm.x,
                        lm.y,
                        lm.z
                    ])

            else:

                features.extend(
                    [0.0] * 63
                )

            # 225 -> model's required 195
            features = features[:195]

            pose_sequence.append(
                features
            )

    cap.release()

    pose = np.array(
        pose_sequence,
        dtype=np.float32
    )

    # (8,195)
    pose = torch.from_numpy(
        pose
    )

    # (1,8,195)
    pose = pose.unsqueeze(0)

    return pose


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 60)
    print("SIGN AI - COMPLETE FORWARD TEST")
    print("=" * 60)

    # --------------------------------------------------------
    # MODEL
    # --------------------------------------------------------

    print()
    print("Loading model...")

    model = SentenceModel()

    checkpoint = torch.load(
        CHECKPOINT,
        map_location=DEVICE
    )

    missing, unexpected = (
        model.load_state_dict(
            checkpoint,
            strict=False
        )
    )

    print(
        "Missing keys:",
        len(missing)
    )

    print(
        "Unexpected keys:",
        len(unexpected)
    )

    if missing or unexpected:

        raise RuntimeError(
            "Checkpoint mismatch."
        )

    model.to(
        DEVICE
    )

    model.eval()

    print(
        "Model ready."
    )

    # --------------------------------------------------------
    # INPUTS
    # --------------------------------------------------------

    print()
    print("Preparing video...")

    video = load_video()

    print(
        "Video:",
        tuple(video.shape)
    )

    print()
    print("Preparing pose...")

    pose = extract_pose()

    print(
        "Pose:",
        tuple(pose.shape)
    )

    # --------------------------------------------------------
    # FORWARD
    # --------------------------------------------------------

    print()
    print("Running complete multimodal forward pass...")

    with torch.no_grad():

        output = model(
            video,
            pose
        )

    # --------------------------------------------------------
    # RESULT
    # --------------------------------------------------------

    print()
    print("=" * 60)
    print("FORWARD RESULT")
    print("=" * 60)

    print(
        "Encoder output:",
        tuple(
            output.last_hidden_state.shape
        )
    )

    print()
    print(
        "COMPLETE MULTIMODAL FORWARD PASS PASSED ✅"
    )


# ============================================================
# RUN
# ============================================================

if __name__ == "__main__":
    main()