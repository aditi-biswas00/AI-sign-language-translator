import sys
from pathlib import Path

import cv2
import numpy as np
import torch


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


# ============================================================
# CONFIG
# ============================================================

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
            f"Could not open video:\n{VIDEO_FILE}"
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
            continue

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

    if len(frames) != NUM_FRAMES:

        raise RuntimeError(
            f"Expected {NUM_FRAMES} frames, "
            f"got {len(frames)}"
        )

    video = np.stack(
        frames
    ).astype(
        np.float32
    )

    # 0-255 -> 0-1
    video = video / 255.0

    # [8, 3, 224, 224]
    video = torch.from_numpy(
        video
    )

    # [1, 8, 3, 224, 224]
    video = video.unsqueeze(0)

    return video.to(
        DEVICE
    )


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 60)
    print("SIGN AI - VIDEO ENCODER TEST")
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
            "Checkpoint/model mismatch."
        )

    model.to(
        DEVICE
    )

    model.eval()

    print(
        "Model loaded successfully."
    )


    # --------------------------------------------------------
    # VIDEO
    # --------------------------------------------------------

    video = load_video()

    print()
    print(
        "Video input shape:",
        tuple(video.shape)
    )


    # --------------------------------------------------------
    # VIDEO ENCODER
    # --------------------------------------------------------

    with torch.no_grad():

        visual_output = (
            model.video_encoder(
                video
            )
        )


    print()
    print(
        "Video encoder output shape:",
        tuple(visual_output.shape)
    )


    # --------------------------------------------------------
    # CHECK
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
        visual_output.shape
    ) != expected:

        raise RuntimeError(
            "Video encoder output shape mismatch."
        )


    print()
    print(
        "VIDEO ENCODER FORWARD PASS PASSED ✅"
    )


# ============================================================
# RUN
# ============================================================

if __name__ == "__main__":

    main()