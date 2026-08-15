import sys
from pathlib import Path

import torch
import numpy as np


# ============================================================
# PATH
# ============================================================

BASE_DIR = Path(__file__).resolve().parent

CHECKPOINT = (
    BASE_DIR
    / "pretrained"
    / "model_best.pth"
)


# ============================================================
# IMPORT MODEL
# ============================================================

sys.path.insert(
    0,
    str(BASE_DIR)
)

from sentence_model import SentenceModel


# ============================================================
# DEVICE
# ============================================================

DEVICE = torch.device("cpu")


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 60)
    print("SIGN AI - MODEL FORWARD TEST")
    print("=" * 60)


    # --------------------------------------------------------
    # LOAD MODEL
    # --------------------------------------------------------

    print()
    print("Loading model...")

    model = SentenceModel()

    checkpoint = torch.load(
        CHECKPOINT,
        map_location=DEVICE
    )

    missing_keys, unexpected_keys = (
        model.load_state_dict(
            checkpoint,
            strict=False
        )
    )

    print(
        "Missing keys:",
        len(missing_keys)
    )

    print(
        "Unexpected keys:",
        len(unexpected_keys)
    )

    if missing_keys or unexpected_keys:

        raise RuntimeError(
            "Checkpoint mismatch."
        )

    model.to(
        DEVICE
    )

    model.eval()

    print(
        "Model loaded successfully."
    )


    # --------------------------------------------------------
    # CREATE POSE INPUT
    #
    # Real shape:
    # (batch, frames, features)
    #
    # = (1, 8, 195)
    # --------------------------------------------------------

    pose = torch.randn(
        1,
        8,
        195,
        dtype=torch.float32
    ).to(
        DEVICE
    )


    print()
    print(
        "Pose input shape:",
        tuple(pose.shape)
    )


    # --------------------------------------------------------
    # POSE ENCODER
    # --------------------------------------------------------

    with torch.no_grad():

        pose_output = (
            model.pose_encoder(
                pose
            )
        )


    print()
    print(
        "Pose encoder output shape:",
        tuple(pose_output.shape)
    )


    # --------------------------------------------------------
    # EXPECTED
    # --------------------------------------------------------

    expected = (
        1,
        8,
        768
    )


    print(
        "Expected:",
        expected
    )


    if tuple(
        pose_output.shape
    ) != expected:

        raise RuntimeError(
            "Pose encoder output shape mismatch."
        )


    print()
    print(
        "POSE ENCODER FORWARD PASS PASSED ✅"
    )


# ============================================================
# RUN
# ============================================================

if __name__ == "__main__":

    main()