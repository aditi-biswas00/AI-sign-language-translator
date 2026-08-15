import sys
from pathlib import Path

import cv2
import numpy as np
import torch
import mediapipe as mp
from transformers import T5Tokenizer


# ============================================================
# BASE DIRECTORY
# ============================================================

BASE_DIR = Path(__file__).resolve().parent

sys.path.insert(
    0,
    str(BASE_DIR)
)


# ============================================================
# PROJECT IMPORTS
# ============================================================

from pose_utils import extract_195_features
from sentence_model import SentenceModel


# ============================================================
# PATHS
# ============================================================

BASE_CHECKPOINT = (
    BASE_DIR
    / "pretrained"
    / "model_best.pth"
)

# ============================================================
# IMPORTANT:
# USE NEW FINE-TUNED CHECKPOINT
# ============================================================

TRAINED_CHECKPOINT = (
    BASE_DIR
    / "trained"
    / "sentence_model_finetuned_best.pth"
)

VIDEO_FILE = (
    Path.home()
    / "Downloads"
    / "isl_dataset"
    / "1378.mp4"
)


# ============================================================
# CONFIG
# ============================================================

DEVICE = torch.device(
    "cuda"
    if torch.cuda.is_available()
    else "cpu"
)

NUM_FRAMES = 8

IMAGE_SIZE = 224

MAX_NEW_TOKENS = 40


# ============================================================
# LOAD VIDEO
# ============================================================

def load_video():

    cap = cv2.VideoCapture(
        str(VIDEO_FILE)
    )

    if not cap.isOpened():

        raise RuntimeError(
            f"Could not open video:\n{VIDEO_FILE}"
        )

    total_frames = int(
        cap.get(
            cv2.CAP_PROP_FRAME_COUNT
        )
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

        # BGR -> RGB
        frame = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2RGB
        )

        # Resize
        frame = cv2.resize(
            frame,
            (
                IMAGE_SIZE,
                IMAGE_SIZE
            )
        )

        # HWC -> CHW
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

    # Normalize pixel values
    video /= 255.0

    video = torch.from_numpy(
        video
    )

    # (8, 3, 224, 224)
    video = video.unsqueeze(0)

    # (1, 8, 3, 224, 224)
    return video


# ============================================================
# EXTRACT POSE
# ============================================================

def extract_pose():

    cap = cv2.VideoCapture(
        str(VIDEO_FILE)
    )

    if not cap.isOpened():

        raise RuntimeError(
            f"Could not open video:\n{VIDEO_FILE}"
        )

    total_frames = int(
        cap.get(
            cv2.CAP_PROP_FRAME_COUNT
        )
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
                    f"Expected 195 pose features, "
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

    if pose.shape != (
        NUM_FRAMES,
        195
    ):

        raise RuntimeError(
            f"Unexpected pose shape: {pose.shape}"
        )

    pose = torch.from_numpy(
        pose
    )

    pose = pose.unsqueeze(0)

    return pose


# ============================================================
# LOAD MODEL
# ============================================================

def load_model():

    print()
    print("=" * 60)
    print("LOADING FINE-TUNED SENTENCE MODEL")
    print("=" * 60)

    # --------------------------------------------------------
    # CHECKPOINT FILES
    # --------------------------------------------------------

    if not BASE_CHECKPOINT.exists():

        raise FileNotFoundError(
            f"Base checkpoint not found:\n"
            f"{BASE_CHECKPOINT}"
        )

    if not TRAINED_CHECKPOINT.exists():

        raise FileNotFoundError(
            f"Fine-tuned checkpoint not found:\n"
            f"{TRAINED_CHECKPOINT}"
        )

    # --------------------------------------------------------
    # CREATE MODEL
    # --------------------------------------------------------

    model = SentenceModel()

    # --------------------------------------------------------
    # LOAD ORIGINAL PRETRAINED MODEL
    # --------------------------------------------------------

    print()
    print(
        "Loading base pretrained checkpoint..."
    )

    checkpoint = torch.load(
        BASE_CHECKPOINT,
        map_location=DEVICE
    )

    missing_keys, unexpected_keys = (
        model.load_state_dict(
            checkpoint,
            strict=False
        )
    )

    print(
        "Base checkpoint missing keys:",
        len(missing_keys)
    )

    print(
        "Base checkpoint unexpected keys:",
        len(unexpected_keys)
    )

    if missing_keys or unexpected_keys:

        raise RuntimeError(
            "Base checkpoint/model mismatch."
        )

    # --------------------------------------------------------
    # LOAD FINE-TUNED TRAINABLE WEIGHTS
    # --------------------------------------------------------

    print()
    print(
        "Loading fine-tuned weights..."
    )

    print(
        "Checkpoint:"
    )

    print(
        TRAINED_CHECKPOINT
    )

    trained_checkpoint = torch.load(
        TRAINED_CHECKPOINT,
        map_location="cpu"
    )

    missing_trained, unexpected_trained = (
        model.load_state_dict(
            trained_checkpoint,
            strict=False
        )
    )

    print(
        "Fine-tuned weights missing keys:",
        len(missing_trained)
    )

    print(
        "Fine-tuned weights unexpected keys:",
        len(unexpected_trained)
    )

    if unexpected_trained:

        print()
        print(
            "WARNING: Unexpected trained keys:"
        )

        for key in unexpected_trained:

            print(
                key
            )

    # --------------------------------------------------------
    # MOVE MODEL TO DEVICE
    # --------------------------------------------------------

    model.to(
        DEVICE
    )

    model.eval()

    print()
    print(
        "FINE-TUNED MODEL READY"
    )

    print(
        "Device:",
        DEVICE
    )

    if DEVICE.type == "cuda":

        print(
            "GPU:",
            torch.cuda.get_device_name(0)
        )

    return model


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 60)
    print(
        "SIGN AI - FINE-TUNED SENTENCE GENERATION TEST"
    )
    print("=" * 60)

    # --------------------------------------------------------
    # VIDEO
    # --------------------------------------------------------

    print()
    print("Video:")

    print(
        VIDEO_FILE
    )

    if not VIDEO_FILE.exists():

        raise FileNotFoundError(
            f"Video not found:\n{VIDEO_FILE}"
        )

    # --------------------------------------------------------
    # TOKENIZER
    # --------------------------------------------------------

    print()
    print(
        "Loading T5 tokenizer..."
    )

    tokenizer = T5Tokenizer.from_pretrained(
        "t5-base"
    )

    print(
        "TOKENIZER READY"
    )

    # --------------------------------------------------------
    # MODEL
    # --------------------------------------------------------

    model = load_model()

    # --------------------------------------------------------
    # VIDEO
    # --------------------------------------------------------

    print()
    print(
        "Preparing video..."
    )

    video = load_video().to(
        DEVICE
    )

    print(
        "Video shape:",
        tuple(video.shape)
    )

    # --------------------------------------------------------
    # POSE
    # --------------------------------------------------------

    print()
    print(
        "Preparing pose..."
    )

    pose = extract_pose().to(
        DEVICE
    )

    print(
        "Pose shape:",
        tuple(pose.shape)
    )

    # --------------------------------------------------------
    # MULTIMODAL ENCODER
    # --------------------------------------------------------

    print()
    print(
        "Running fine-tuned multimodal encoder..."
    )

    with torch.no_grad():

        encoder_outputs = model(
            video,
            pose
        )

    print(
        "Encoder output:",
        tuple(
            encoder_outputs.last_hidden_state.shape
        )
    )

    # --------------------------------------------------------
    # GENERATION
    # --------------------------------------------------------

    print()
    print(
        "Generating sentence..."
    )

    with torch.no_grad():

        generated_ids = (
            model.text_decoder.generate(
                encoder_outputs=encoder_outputs,
                max_new_tokens=MAX_NEW_TOKENS,
                num_beams=4,
                early_stopping=True
            )
        )

    # --------------------------------------------------------
    # DECODE
    # --------------------------------------------------------

    sentence = tokenizer.decode(
        generated_ids[0],
        skip_special_tokens=True
    )

    # --------------------------------------------------------
    # RESULT
    # --------------------------------------------------------

    print()
    print("=" * 60)
    print(
        "FINE-TUNED MODEL PREDICTION"
    )
    print("=" * 60)

    print()

    print(
        sentence
    )

    print()

    print("=" * 60)
    print(
        "FINE-TUNED SENTENCE GENERATION COMPLETE"
    )
    print("=" * 60)


# ============================================================
# RUN
# ============================================================

if __name__ == "__main__":

    main()