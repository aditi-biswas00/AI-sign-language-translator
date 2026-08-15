import sys
from pathlib import Path

import torch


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
    print("SIGN AI - FUSION FORWARD TEST")
    print("=" * 60)


    # --------------------------------------------------------
    # LOAD MODEL
    # --------------------------------------------------------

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

    print()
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
    # DUMMY VISUAL + POSE FEATURES
    #
    # Both must be:
    #
    # (batch, sequence, hidden)
    #
    # = (1, 8, 768)
    # --------------------------------------------------------

    visual = torch.randn(
        1,
        8,
        768,
        dtype=torch.float32
    ).to(
        DEVICE
    )


    pose = torch.randn(
        1,
        8,
        768,
        dtype=torch.float32
    ).to(
        DEVICE
    )


    print()
    print(
        "Visual input:",
        tuple(visual.shape)
    )

    print(
        "Pose input:",
        tuple(pose.shape)
    )


    # --------------------------------------------------------
    # FUSION
    # --------------------------------------------------------

    with torch.no_grad():

        fused = model.fusion(
            visual,
            pose
        )


    print()
    print(
        "Fused output:",
        tuple(fused.shape)
    )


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
        fused.shape
    ) != expected:

        raise RuntimeError(
            "Fusion output shape mismatch."
        )


    print()
    print(
        "FUSION FORWARD PASS PASSED ✅"
    )


# ============================================================
# RUN
# ============================================================

if __name__ == "__main__":

    main()