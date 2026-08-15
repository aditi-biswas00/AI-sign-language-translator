import sys
import json
from pathlib import Path

import numpy as np
import torch
from transformers import T5Tokenizer

# ============================================================
# PATHS
# ============================================================

BASE_DIR = Path(__file__).resolve().parent

sys.path.insert(0, str(BASE_DIR))

from sentence_model import SentenceModel
from pose_format import Pose


# ============================================================
# CONFIG
# ============================================================

DATASET_DIR = (
    Path.home()
    / "Downloads"
    / "isl_dataset"
)

BASE_CHECKPOINT = (
    BASE_DIR
    / "pretrained"
    / "model_best.pth"
)

TRAINED_CHECKPOINT = (
    BASE_DIR
    / "trained"
    / "sentence_model_best.pth"
)

MODEL_NAME = "t5-base"

DEVICE = torch.device(
    "cuda"
    if torch.cuda.is_available()
    else "cpu"
)

NUM_FRAMES = 8
MAX_NEW_TOKENS = 20


# ============================================================
# LOAD DATASET POSE
# ============================================================

def load_dataset_pose(pose_file):

    pose = Pose.read(
        pose_file.read_bytes()
    )

    data = pose.body.data

    # --------------------------------------------------------
    # Remove person dimension
    # (frames, 1, landmarks, 3)
    # ->
    # (frames, landmarks, 3)
    # --------------------------------------------------------

    data = data[:, 0, :, :]

    # --------------------------------------------------------
    # Same feature selection as dataset_loader.py
    # --------------------------------------------------------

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

    # EXACTLY same as training
    features = features[
        :,
        :195
    ]

    if features.shape[1] != 195:

        raise RuntimeError(
            f"Expected 195 features, "
            f"got {features.shape}"
        )

    # --------------------------------------------------------
    # Select 8 temporal frames
    # --------------------------------------------------------

    total_frames = features.shape[0]

    indices = np.linspace(
        0,
        total_frames - 1,
        NUM_FRAMES
    ).astype(int)

    features = features[
        indices
    ]

    pose_tensor = torch.from_numpy(
        features.astype(
            np.float32
        )
    )

    # (8,195) -> (1,8,195)
    return pose_tensor.unsqueeze(0)


# ============================================================
# LOAD MODEL
# ============================================================

def load_model():

    print()
    print("=" * 60)
    print("LOADING MODEL")
    print("=" * 60)

    model = SentenceModel()

    # --------------------------------------------------------
    # Base model
    # --------------------------------------------------------

    print()
    print("Loading base checkpoint...")

    base = torch.load(
        BASE_CHECKPOINT,
        map_location="cpu"
    )

    missing, unexpected = (
        model.load_state_dict(
            base,
            strict=False
        )
    )

    print(
        "Base missing:",
        len(missing)
    )

    print(
        "Base unexpected:",
        len(unexpected)
    )

    # --------------------------------------------------------
    # Trained weights
    # --------------------------------------------------------

    print()
    print("Loading trained weights...")

    trained = torch.load(
        TRAINED_CHECKPOINT,
        map_location="cpu"
    )

    missing, unexpected = (
        model.load_state_dict(
            trained,
            strict=False
        )
    )

    print(
        "Trained missing:",
        len(missing)
    )

    print(
        "Trained unexpected:",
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
# LOAD ACTUAL TEXT
# ============================================================

def load_text(stem):

    json_file = (
        DATASET_DIR
        / f"{stem}.json"
    )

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
# PREDICT ONE SAMPLE
# ============================================================

def predict(
    model,
    tokenizer,
    stem
):

    pose_file = (
        DATASET_DIR
        / f"{stem}.pose-mediapipe.pose"
    )

    if not pose_file.exists():

        raise FileNotFoundError(
            f"Pose file not found:\n{pose_file}"
        )

    print()
    print(
        "Loading pose:",
        pose_file
    )

    pose = load_dataset_pose(
        pose_file
    ).to(
        DEVICE
    )

    print(
        "Pose shape:",
        tuple(pose.shape)
    )

    print(
        "Pose min:",
        float(pose.min())
    )

    print(
        "Pose max:",
        float(pose.max())
    )

    print()
    print(
        "Running multimodal encoder..."
    )

    with torch.no_grad():

        encoder_outputs = model(
            # IMPORTANT:
            # This test uses only the dataset pose.
            #
            # The model still expects video + pose,
            # so we create a zero video placeholder.
            torch.zeros(
                (
                    1,
                    NUM_FRAMES,
                    3,
                    224,
                    224
                ),
                device=DEVICE
            ),
            pose
        )

    print(
        "Encoder output:",
        tuple(
            encoder_outputs.last_hidden_state.shape
        )
    )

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

    prediction = tokenizer.decode(
        generated_ids[0],
        skip_special_tokens=True
    )

    return prediction.strip()


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 60)
    print("SIGN AI - DIRECT DATASET POSE TEST")
    print("=" * 60)

    print()
    print(
        "Dataset:",
        DATASET_DIR
    )

    print(
        "Device:",
        DEVICE
    )

    # --------------------------------------------------------
    # Tokenizer
    # --------------------------------------------------------

    print()
    print("Loading tokenizer...")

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
    # Test samples
    # --------------------------------------------------------

    test_samples = [
        "1102",
        "1378"
    ]

    print()
    print("=" * 60)
    print("TESTING")
    print("=" * 60)

    for stem in test_samples:

        actual = load_text(
            stem
        )

        print()
        print("-" * 60)

        print(
            "VIDEO:",
            stem + ".mp4"
        )

        print(
            "ACTUAL:",
            actual
        )

        try:

            prediction = predict(
                model,
                tokenizer,
                stem
            )

            print()
            print(
                "PREDICTED:",
                prediction
            )

        except Exception as e:

            print()
            print(
                "ERROR:",
                repr(e)
            )

    print()
    print("=" * 60)
    print("DIRECT POSE TEST COMPLETE")
    print("=" * 60)


# ============================================================
# RUN
# ============================================================

if __name__ == "__main__":
    main()