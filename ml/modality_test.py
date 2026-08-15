import sys
from pathlib import Path

import torch

# ------------------------------------------------------------
# ML PATH
# ------------------------------------------------------------

ML_DIR = Path(__file__).resolve().parent

sys.path.insert(0, str(ML_DIR))

# ------------------------------------------------------------
# IMPORTS FROM EXISTING TEST PIPELINE
# ------------------------------------------------------------

from generate_sentence_test import (
    VIDEO_FILE,
    DEVICE,
    MAX_NEW_TOKENS,
    load_model,
    load_video,
    extract_pose,
)

from transformers import T5Tokenizer


# ============================================================
# GENERATE
# ============================================================

def generate(model, tokenizer, video, pose):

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

    return tokenizer.decode(
        generated_ids[0],
        skip_special_tokens=True
    )


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 60)
    print("SIGN AI - MODALITY ABLATION TEST")
    print("=" * 60)

    print()
    print("Video:")
    print(VIDEO_FILE)

    # --------------------------------------------------------
    # TOKENIZER
    # --------------------------------------------------------

    print()
    print("Loading tokenizer...")

    tokenizer = T5Tokenizer.from_pretrained(
        "t5-base"
    )

    print("TOKENIZER READY")

    # --------------------------------------------------------
    # MODEL
    # --------------------------------------------------------

    model = load_model()

    # --------------------------------------------------------
    # INPUT DATA
    # --------------------------------------------------------

    print()
    print("Preparing video...")

    video = load_video().to(
        DEVICE
    )

    print(
        "Video shape:",
        tuple(video.shape)
    )

    print()
    print("Preparing pose...")

    pose = extract_pose().to(
        DEVICE
    )

    print(
        "Pose shape:",
        tuple(pose.shape)
    )

    # ========================================================
    # TEST 1
    # REAL VIDEO + REAL POSE
    # ========================================================

    print()
    print("=" * 60)
    print("TEST 1: REAL VIDEO + REAL POSE")
    print("=" * 60)

    prediction_real = generate(
        model,
        tokenizer,
        video,
        pose
    )

    print()
    print("Prediction:", prediction_real)

    # ========================================================
    # TEST 2
    # ZERO VIDEO + REAL POSE
    # ========================================================

    print()
    print("=" * 60)
    print("TEST 2: ZERO VIDEO + REAL POSE")
    print("=" * 60)

    zero_video = torch.zeros_like(
        video
    )

    prediction_pose_only = generate(
        model,
        tokenizer,
        zero_video,
        pose
    )

    print()
    print("Prediction:", prediction_pose_only)

    # ========================================================
    # TEST 3
    # REAL VIDEO + ZERO POSE
    # ========================================================

    print()
    print("=" * 60)
    print("TEST 3: REAL VIDEO + ZERO POSE")
    print("=" * 60)

    zero_pose = torch.zeros_like(
        pose
    )

    prediction_video_only = generate(
        model,
        tokenizer,
        video,
        zero_pose
    )

    print()
    print("Prediction:", prediction_video_only)

    # ========================================================
    # SUMMARY
    # ========================================================

    print()
    print("=" * 60)
    print("MODALITY TEST SUMMARY")
    print("=" * 60)

    print(
        "Real Video + Real Pose :",
        prediction_real
    )

    print(
        "Zero Video + Real Pose :",
        prediction_pose_only
    )

    print(
        "Real Video + Zero Pose :",
        prediction_video_only
    )

    print()
    print("=" * 60)
    print("MODALITY TEST COMPLETE")
    print("=" * 60)


if __name__ == "__main__":
    main()