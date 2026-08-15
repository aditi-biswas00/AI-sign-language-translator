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


# ============================================================
# DEVICE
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
# LOAD MODEL
# ============================================================

def load_model():

    print("Loading sentence model...")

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

    model.to(DEVICE)

    model.eval()

    print(
        "MODEL READY"
    )

    return model


# ============================================================
# READ VIDEO
# ============================================================

def load_video(
    video_path
):

    video_path = Path(
        video_path
    )

    if not video_path.exists():

        raise FileNotFoundError(
            f"Video not found:\n{video_path}"
        )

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

    fps = cap.get(
        cv2.CAP_PROP_FPS
    )

    print()
    print(
        "Video:",
        video_path
    )

    print(
        "Total frames:",
        total_frames
    )

    print(
        "FPS:",
        fps
    )

    if total_frames <= 0:

        cap.release()

        raise RuntimeError(
            "Video contains no readable frames."
        )

    # --------------------------------------------------------
    # Select 8 evenly-spaced frames
    # --------------------------------------------------------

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
            f"but got {len(frames)}."
        )

    # --------------------------------------------------------
    # Convert to Tensor
    # --------------------------------------------------------

    video = np.stack(
        frames
    )

    video = torch.tensor(
        video,
        dtype=torch.float32
    )

    # 0-255 -> 0-1
    video = video / 255.0

    # --------------------------------------------------------
    # Shape:
    #
    # [frames, channels, height, width]
    #
    # -> [1, frames, channels, height, width]
    # --------------------------------------------------------

    video = video.unsqueeze(
        0
    )

    return video


# ============================================================
# TEST VIDEO INPUT
# ============================================================

def test_video_input(
    video_path
):

    video = load_video(
        video_path
    )

    print()
    print(
        "========== VIDEO TENSOR =========="
    )

    print(
        "Shape:",
        tuple(video.shape)
    )

    print(
        "Dtype:",
        video.dtype
    )

    print(
        "Min:",
        float(video.min())
    )

    print(
        "Max:",
        float(video.max())
    )

    expected_shape = (
        1,
        8,
        3,
        224,
        224
    )

    if tuple(video.shape) != expected_shape:

        raise RuntimeError(
            f"Wrong video shape. "
            f"Expected {expected_shape}, "
            f"got {tuple(video.shape)}"
        )

    print()
    print(
        "VIDEO PREPROCESSING OK"
    )

    return video


# ============================================================
# MAIN
# ============================================================

if __name__ == "__main__":

    print(
        "=" * 60
    )

    print(
        "SIGN AI - VIDEO PREPROCESSING TEST"
    )

    print(
        "=" * 60
    )

    model = load_model()

    # --------------------------------------------------------
    # Temporary test video
    # --------------------------------------------------------

    test_video = (
    BASE_DIR.parent
    / "sign_videos"
    / "ISL"
    / "test.mov"
)

    if not test_video.exists():

        print()
        print(
            "MODEL TEST PASSED ✅"
        )

        print()
        print(
            "But test video was not found:"
        )

        print(
            test_video
        )

        print()
        print(
            "Put one .mp4 video here and run again:"
        )

        print(
            "python video_inference.py"
        )

        sys.exit(0)

    video = test_video_input(
        test_video
    )