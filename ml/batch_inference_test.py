import sys
from pathlib import Path

import cv2
import numpy as np
import torch
import mediapipe as mp
from transformers import T5Tokenizer


# ============================================================
# PATHS
# ============================================================

BASE_DIR = Path(__file__).resolve().parent

sys.path.insert(0, str(BASE_DIR))

from sentence_model import SentenceModel
from pose_utils import extract_195_features


CHECKPOINT = (
    BASE_DIR
    / "pretrained"
    / "model_best.pth"
)

VIDEO_DIR = (
    BASE_DIR.parent
    / "sign_videos"
    / "ISL"
    / "dataset_test"
)


# ============================================================
# CONFIG
# ============================================================

DEVICE = torch.device("cpu")

NUM_FRAMES = 8
IMAGE_SIZE = 224
MAX_NEW_TOKENS = 40


# ============================================================
# LOAD VIDEO
# ============================================================

def load_video(video_file):

    cap = cv2.VideoCapture(
        str(video_file)
    )

    if not cap.isOpened():
        raise RuntimeError(
            f"Could not open video:\n{video_file}"
        )

    total_frames = int(
        cap.get(cv2.CAP_PROP_FRAME_COUNT)
    )

    if total_frames <= 0:
        cap.release()
        raise RuntimeError(
            "Video contains no frames."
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
            cap.release()
            raise RuntimeError(
                f"Could not read frame {index}"
            )

        frame = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2RGB
        )

        frame = cv2.resize(
            frame,
            (IMAGE_SIZE, IMAGE_SIZE)
        )

        frame = frame.transpose(
            2,
            0,
            1
        )

        frames.append(frame)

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

    # (1, 8, 3, 224, 224)
    return video.unsqueeze(0)


# ============================================================
# EXTRACT POSE
# ============================================================

def extract_pose(video_file):

    cap = cv2.VideoCapture(
        str(video_file)
    )

    if not cap.isOpened():
        raise RuntimeError(
            f"Could not open video:\n{video_file}"
        )

    total_frames = int(
        cap.get(cv2.CAP_PROP_FRAME_COUNT)
    )

    if total_frames <= 0:
        cap.release()
        raise RuntimeError(
            "Video contains no frames."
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
                cap.release()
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

            features = extract_195_features(
                results
            )

            if len(features) != 195:
                cap.release()
                raise RuntimeError(
                    f"Expected 195 features, "
                    f"got {len(features)}"
                )

            pose_sequence.append(
                features
            )

    cap.release()

    pose = np.array(
        pose_sequence,
        dtype=np.float32
    )

    if pose.shape != (8, 195):
        raise RuntimeError(
            f"Unexpected pose shape: {pose.shape}"
        )

    pose = torch.from_numpy(
        pose
    )

    # (1, 8, 195)
    return pose.unsqueeze(0)


# ============================================================
# LOAD MODEL
# ============================================================

def load_model():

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
            "Checkpoint/model mismatch."
        )

    model.to(
        DEVICE
    )

    model.eval()

    print("MODEL READY")

    return model


# ============================================================
# PREDICT
# ============================================================

def predict(
    model,
    tokenizer,
    video_file
):

    video = load_video(
        video_file
    ).to(
        DEVICE
    )

    pose = extract_pose(
        video_file
    ).to(
        DEVICE
    )

    with torch.no_grad():

        encoder_outputs = model(
            video,
            pose
        )

        generated_ids = (
            model.text_decoder.generate(
                encoder_outputs=encoder_outputs,
                max_new_tokens=MAX_NEW_TOKENS,
                num_beams=4,
                early_stopping=True
            )
        )

    sentence = tokenizer.decode(
        generated_ids[0],
        skip_special_tokens=True
    )

    return sentence.strip()


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 70)
    print("SIGN AI - BATCH INFERENCE TEST")
    print("=" * 70)

    if not VIDEO_DIR.exists():

        raise FileNotFoundError(
            f"Dataset folder not found:\n{VIDEO_DIR}"
        )

    videos = sorted(
        VIDEO_DIR.glob("*.mp4")
    )

    if not videos:

        raise RuntimeError(
            f"No .mp4 videos found in:\n{VIDEO_DIR}"
        )

    print()
    print(
        "Videos found:",
        len(videos)
    )

    # --------------------------------------------------------
    # TOKENIZER
    # --------------------------------------------------------

    print()
    print("Loading T5 tokenizer...")

    tokenizer = T5Tokenizer.from_pretrained(
        "t5-base"
    )

    print("TOKENIZER READY")

    # --------------------------------------------------------
    # MODEL
    # --------------------------------------------------------

    model = load_model()

    # --------------------------------------------------------
    # RESULTS
    # --------------------------------------------------------

    results = []

    print()
    print("=" * 70)
    print("STARTING BATCH INFERENCE")
    print("=" * 70)

    for number, video_file in enumerate(
        videos,
        start=1
    ):

        # Filename without extension
        actual = video_file.stem

        print()
        print(
            f"[{number}/{len(videos)}] "
            f"{video_file.name}"
        )

        try:

            predicted = predict(
                model,
                tokenizer,
                video_file
            )

            # Simple filename comparison
            match = (
                actual.lower().strip()
                ==
                predicted.lower().strip()
            )

            results.append(
                (
                    actual,
                    predicted,
                    match
                )
            )

            print(
                "Actual:",
                actual
            )

            print(
                "Predicted:",
                predicted
            )

            print(
                "Match:",
                "YES" if match else "NO"
            )

        except Exception as e:

            print(
                "ERROR:",
                e
            )

            results.append(
                (
                    actual,
                    "ERROR",
                    False
                )
            )

    # --------------------------------------------------------
    # SUMMARY
    # --------------------------------------------------------

    total = len(results)

    correct = sum(
        1
        for _, _, match in results
        if match
    )

    accuracy = (
        correct / total * 100
        if total > 0
        else 0
    )

    print()
    print("=" * 70)
    print("BATCH INFERENCE RESULTS")
    print("=" * 70)

    print()

    for actual, predicted, match in results:

        print(
            f"{actual:35} -> "
            f"{predicted:35} "
            f"{'✅' if match else '❌'}"
        )

    print()
    print("-" * 70)

    print(
        f"Total videos : {total}"
    )

    print(
        f"Correct      : {correct}"
    )

    print(
        f"Accuracy     : {accuracy:.2f}%"
    )

    print("-" * 70)

    print()
    print(
        "BATCH INFERENCE COMPLETE"
    )


# ============================================================
# RUN
# ============================================================

if __name__ == "__main__":

    main()