import json
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from pose_format import Pose


# ============================================================
# CONFIG
# ============================================================

NUM_FRAMES = 8
IMAGE_SIZE = 224

DATASET_DIR = (
    Path.home()
    / "Downloads"
    / "isl_dataset"
)

# Dataset video resolution from Pose header
FRAME_WIDTH = 1920.0
FRAME_HEIGHT = 1080.0


# ============================================================
# VIDEO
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
        cap.get(cv2.CAP_PROP_FRAME_COUNT)
    )

    if total_frames <= 0:

        cap.release()

        raise RuntimeError(
            f"Invalid video:\n{video_path}"
        )

    # --------------------------------------------------------
    # Select 8 evenly distributed frames
    # --------------------------------------------------------

    indices = np.linspace(
        0,
        total_frames - 1,
        NUM_FRAMES
    ).astype(int)

    target_indices = set(
        indices.tolist()
    )

    frames = []

    current_index = 0

    # --------------------------------------------------------
    # Sequential video reading
    #
    # We intentionally do NOT use:
    #
    # cap.set(CAP_PROP_POS_FRAMES, ...)
    #
    # because repeated random seeking can create unnecessary
    # FFmpeg/OpenCV memory pressure.
    # --------------------------------------------------------

    while current_index < total_frames:

        success, frame = cap.read()

        if not success:

            break

        if current_index in target_indices:

            # BGR -> RGB
            frame = cv2.cvtColor(
                frame,
                cv2.COLOR_BGR2RGB
            )

            # Resize immediately
            frame = cv2.resize(
                frame,
                (
                    IMAGE_SIZE,
                    IMAGE_SIZE
                ),
                interpolation=cv2.INTER_AREA
            )

            # HWC -> CHW
            frame = frame.transpose(
                2,
                0,
                1
            )

            # Make independent compact array
            frame = np.ascontiguousarray(
                frame
            )

            frames.append(
                frame
            )

            # Stop as soon as all required frames
            # have been extracted.
            if len(frames) == NUM_FRAMES:

                break

        current_index += 1

    # Always release OpenCV resource
    cap.release()

    # --------------------------------------------------------
    # Validate extraction
    # --------------------------------------------------------

    if len(frames) != NUM_FRAMES:

        raise RuntimeError(
            f"Could not extract "
            f"{NUM_FRAMES} frames from:\n"
            f"{video_path}\n"
            f"Expected: {NUM_FRAMES}\n"
            f"Extracted: {len(frames)}"
        )

    # --------------------------------------------------------
    # Stack frames
    #
    # Shape:
    # (8, 3, 224, 224)
    # --------------------------------------------------------

    video = np.stack(
        frames,
        axis=0
    ).astype(
        np.float32
    )

    # Normalize image pixels
    video /= 255.0

    # Release Python references
    frames.clear()

    return torch.from_numpy(
        video
    )


# ============================================================
# POSE
# ============================================================

def load_pose(pose_path):

    pose = Pose.read(
        pose_path.read_bytes()
    )

    data = pose.body.data

    # --------------------------------------------------------
    # Remove person dimension
    #
    # (frames, 1, landmarks, 3)
    #
    # ->
    #
    # (frames, landmarks, 3)
    # --------------------------------------------------------

    data = data[:, 0, :, :]

    # --------------------------------------------------------
    # Original project feature selection
    #
    # Pose       = 33 landmarks
    # Left hand  = 21 landmarks
    # Right hand = 21 landmarks
    #
    # Total:
    #
    # 33 + 21 + 21 = 75 landmarks
    #
    # 75 * 3 = 225 values
    #
    # Current model uses first 195 values.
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

    # --------------------------------------------------------
    # Flatten landmarks
    #
    # (frames, landmarks, 3)
    #
    # ->
    #
    # (frames, features)
    # --------------------------------------------------------

    features = features.reshape(
        features.shape[0],
        -1
    )

    # Current model expects 195 features
    features = features[
        :,
        :195
    ]

    if features.shape[1] != 195:

        raise RuntimeError(
            f"Expected 195 features, "
            f"got {features.shape}"
        )

    # ========================================================
    # NORMALIZATION
    # ========================================================

    features = features.copy()

    # X coordinates
    features[
        :,
        0::3
    ] /= FRAME_WIDTH

    # Y coordinates
    features[
        :,
        1::3
    ] /= FRAME_HEIGHT

    # Z remains in original scale because the exact
    # original checkpoint preprocessing for Z has not
    # been independently verified.

    # --------------------------------------------------------
    # Select 8 temporal frames
    # --------------------------------------------------------

    total_frames = features.shape[0]

    if total_frames <= 0:

        raise RuntimeError(
            f"Invalid pose file:\n{pose_path}"
        )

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
    )


# ============================================================
# TRANSCRIPT
# ============================================================

def load_transcript(json_path):

    with open(
        json_path,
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
# DATASET
# ============================================================

class ISLDataset(Dataset):

    def __init__(
        self,
        dataset_dir=DATASET_DIR
    ):

        self.dataset_dir = Path(
            dataset_dir
        )

        self.samples = []

        for json_file in sorted(
            self.dataset_dir.glob("*.json")
        ):

            stem = json_file.stem

            video_file = (
                self.dataset_dir
                / f"{stem}.mp4"
            )

            pose_file = (
                self.dataset_dir
                / f"{stem}.pose-mediapipe.pose"
            )

            if (
                video_file.exists()
                and pose_file.exists()
            ):

                self.samples.append(
                    {
                        "video": video_file,
                        "pose": pose_file,
                        "json": json_file
                    }
                )

    def __len__(self):

        return len(
            self.samples
        )

    def __getitem__(
        self,
        index
    ):

        sample = self.samples[
            index
        ]

        video = load_video(
            sample["video"]
        )

        pose = load_pose(
            sample["pose"]
        )

        text = load_transcript(
            sample["json"]
        )

        return {
            "video": video,
            "pose": pose,
            "text": text
        }


# ============================================================
# TEST
# ============================================================

def main():

    print("=" * 60)
    print("SIGN AI - MEMORY SAFE DATASET LOADER TEST")
    print("=" * 60)

    dataset = ISLDataset()

    print()
    print(
        "Valid samples:",
        len(dataset)
    )

    if len(dataset) == 0:

        raise RuntimeError(
            "No valid dataset samples found."
        )

    # --------------------------------------------------------
    # Test first sample
    # --------------------------------------------------------

    sample = dataset[0]

    print()
    print("Sample 1:")

    print(
        "Video:",
        tuple(
            sample["video"].shape
        )
    )

    print(
        "Pose:",
        tuple(
            sample["pose"].shape
        )
    )

    print(
        "Text:",
        sample["text"]
    )

    # --------------------------------------------------------
    # Video statistics
    # --------------------------------------------------------

    print()
    print("VIDEO STATISTICS")

    print(
        "Min:",
        float(
            sample["video"].min()
        )
    )

    print(
        "Max:",
        float(
            sample["video"].max()
        )
    )

    print(
        "Mean:",
        float(
            sample["video"].mean()
        )
    )

    # --------------------------------------------------------
    # Pose statistics
    # --------------------------------------------------------

    print()
    print("POSE STATISTICS")

    print(
        "Min:",
        float(
            sample["pose"].min()
        )
    )

    print(
        "Max:",
        float(
            sample["pose"].max()
        )
    )

    print(
        "Mean:",
        float(
            sample["pose"].mean()
        )
    )

    print(
        "Std:",
        float(
            sample["pose"].std()
        )
    )

    # --------------------------------------------------------
    # Shape checks
    # --------------------------------------------------------

    assert sample[
        "video"
    ].shape == (
        8,
        3,
        224,
        224
    )

    assert sample[
        "pose"
    ].shape == (
        8,
        195
    )

    # --------------------------------------------------------
    # Range checks
    # --------------------------------------------------------

    assert (
        sample["video"].min() >= 0.0
    )

    assert (
        sample["video"].max() <= 1.0
    )

    print()
    print(
        "DATASET LOADER TEST PASSED"
    )

    print()
    print("=" * 60)


if __name__ == "__main__":

    main()