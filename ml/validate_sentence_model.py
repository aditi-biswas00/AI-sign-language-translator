import sys
import json
from pathlib import Path

import cv2
import numpy as np
import torch
from transformers import T5Tokenizer

# ============================================================
# PATH
# ============================================================

BASE_DIR = Path(__file__).resolve().parent

sys.path.insert(
    0,
    str(BASE_DIR)
)

from sentence_model import SentenceModel
from pose_utils import extract_195_features


# ============================================================
# CONFIG
# ============================================================

DATASET_DIR = (
    Path.home()
    / "Downloads"
    / "isl_dataset"
)

CHECKPOINT = (
    BASE_DIR
    / "trained"
    / "sentence_model_best.pth"
)

BASE_CHECKPOINT = (
    BASE_DIR
    / "pretrained"
    / "model_best.pth"
)

MODEL_NAME = "t5-base"

DEVICE = torch.device(
    "cuda"
    if torch.cuda.is_available()
    else "cpu"
)

NUM_FRAMES = 8
IMAGE_SIZE = 224
MAX_NEW_TOKENS = 20

# Number of validation samples
NUM_TEST_SAMPLES = 10


# ============================================================
# LOAD VIDEO
# ============================================================

def load_video(video_path):

    cap = cv2.VideoCapture(
        str(video_path)
    )

    if not cap.isOpened():

        raise RuntimeError(
            f"Could not open video:\n{video_path}"
        )

    total_frames = int(
        cap.get(
            cv2.CAP_PROP_FRAME_COUNT
        )
    )

    if total_frames <= 0:

        cap.release()

        raise RuntimeError(
            f"Invalid video:\n{video_path}"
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

    return torch.from_numpy(
        video
    ).unsqueeze(0)


# ============================================================
# LOAD POSE
# ============================================================

def load_pose(pose_path):

    from pose_format import Pose

    pose = Pose.read(
        pose_path.read_bytes()
    )

    data = pose.body.data

    data = data[:, 0, :, :]

    pose_xyz = data[
        :,
        0:33,
        :
    ]

    left_start = 33 + 468

    left_xyz = data[
        :,
        left_start:left_start + 21,
        :
    ]

    right_start = (
        left_start + 21
    )

    right_xyz = data[
        :,
        right_start:right_start + 21,
        :
    ]

    features = np.concatenate(
        [
            pose_xyz,
            left_xyz,
            right_xyz
        ],
        axis=1
    )

    features = features.reshape(
        features.shape[0],
        -1
    )

    features = features[
        :,
        :195
    ]

    if features.shape[1] != 195:

        raise RuntimeError(
            f"Expected 195 features, "
            f"got {features.shape}"
        )

    total_frames = features.shape[0]

    indices = np.linspace(
        0,
        total_frames - 1,
        NUM_FRAMES
    ).astype(int)

    features = features[
        indices
    ]

    return torch.from_numpy(
        features.astype(
            np.float32
        )
    ).unsqueeze(0)


# ============================================================
# LOAD MODEL
# ============================================================

def load_model():

    print()
    print("=" * 60)
    print("LOADING SENTENCE MODEL")
    print("=" * 60)

    model = SentenceModel()

    # --------------------------------------------------------
    # Base pretrained model
    # --------------------------------------------------------

    print()
    print("Loading base pretrained checkpoint...")

    base_checkpoint = torch.load(
        BASE_CHECKPOINT,
        map_location="cpu"
    )

    missing, unexpected = (
        model.load_state_dict(
            base_checkpoint,
            strict=False
        )
    )

    print(
        "Base checkpoint missing keys:",
        len(missing)
    )

    print(
        "Base checkpoint unexpected keys:",
        len(unexpected)
    )

    # --------------------------------------------------------
    # Trained weights
    # --------------------------------------------------------

    print()
    print("Loading trained weights...")

    trained_checkpoint = torch.load(
        CHECKPOINT,
        map_location="cpu"
    )

    missing, unexpected = (
        model.load_state_dict(
            trained_checkpoint,
            strict=False
        )
    )

    print(
        "Trained weights missing keys:",
        len(missing)
    )

    print(
        "Trained weights unexpected keys:",
        len(unexpected)
    )

    model.to(
        DEVICE
    )

    model.eval()

    print()
    print("MODEL READY")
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
# LOAD TRANSCRIPT
# ============================================================

def load_transcript(json_file):

    with open(
        json_file,
        "r",
        encoding="utf-8"
    ) as f:

        data = json.load(f)

    return (
        data[
            "transcript"
        ][
            "text"
        ]
        .strip()
    )


# ============================================================
# GET VALIDATION SAMPLES
# ============================================================

def get_validation_samples():

    json_files = sorted(
        DATASET_DIR.glob("*.json")
    )

    total = len(
        json_files
    )

    train_size = int(
        0.8 * total
    )

    generator = torch.Generator().manual_seed(
        42
    )

    _, validation = torch.utils.data.random_split(
        range(total),
        [
            train_size,
            total - train_size
        ],
        generator=generator
    )

    samples = []

    for index in validation.indices[
        :NUM_TEST_SAMPLES
    ]:

        json_file = json_files[index]

        stem = json_file.stem

        video_file = (
            DATASET_DIR
            / f"{stem}.mp4"
        )

        pose_file = (
            DATASET_DIR
            / f"{stem}.pose-mediapipe.pose"
        )

        if (
            video_file.exists()
            and pose_file.exists()
        ):

            text = load_transcript(
                json_file
            )

            samples.append(
                {
                    "name": stem,
                    "video": video_file,
                    "pose": pose_file,
                    "actual": text
                }
            )

    return samples


# ============================================================
# PREDICT
# ============================================================

def predict(
    model,
    tokenizer,
    video_file,
    pose_file
):

    video = load_video(
        video_file
    ).to(
        DEVICE
    )

    pose = load_pose(
        pose_file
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

    print()
    print("=" * 70)
    print("SIGN AI - AUTOMATIC VALIDATION TEST")
    print("=" * 70)

    print()
    print(
        "Dataset:",
        DATASET_DIR
    )

    print(
        "Checkpoint:",
        CHECKPOINT
    )

    # --------------------------------------------------------
    # Tokenizer
    # --------------------------------------------------------

    print()
    print("Loading T5 tokenizer...")

    tokenizer = T5Tokenizer.from_pretrained(
        MODEL_NAME
    )

    print(
        "TOKENIZER READY"
    )

    # --------------------------------------------------------
    # Model
    # --------------------------------------------------------

    model = load_model()

    # --------------------------------------------------------
    # Validation samples
    # --------------------------------------------------------

    samples = get_validation_samples()

    print()
    print(
        "Validation samples selected:",
        len(samples)
    )

    print()
    print("=" * 70)
    print("RUNNING VALIDATION")
    print("=" * 70)

    results = []

    for number, sample in enumerate(
        samples,
        start=1
    ):

        print()
        print(
            f"[{number}/{len(samples)}]",
            sample["name"]
        )

        print(
            "Actual:",
            sample["actual"]
        )

        try:

            prediction = predict(
                model,
                tokenizer,
                sample["video"],
                sample["pose"]
            )

            print(
                "Predicted:",
                prediction
            )

            results.append(
                {
                    "actual": sample["actual"],
                    "prediction": prediction
                }
            )

        except Exception as e:

            print(
                "ERROR:",
                e
            )

    # --------------------------------------------------------
    # Summary
    # --------------------------------------------------------

    print()
    print("=" * 70)
    print("VALIDATION SUMMARY")
    print("=" * 70)

    for i, result in enumerate(
        results,
        start=1
    ):

        print(
            f"{i:02d}. "
            f"Actual: {result['actual']} "
            f"| Predicted: {result['prediction']}"
        )

    print()
    print(
        "Validation complete."
    )


# ============================================================
# RUN
# ============================================================

if __name__ == "__main__":

    main()