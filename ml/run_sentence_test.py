import sys
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
import torch
from transformers import T5Tokenizer


# ============================================================
# PATHS
# ============================================================

BASE_DIR = Path(__file__).resolve().parent
PROJECT_DIR = BASE_DIR.parent

VIDEO_FILE = (
    PROJECT_DIR
    / "sign_videos"
    / "ISL"
    / "test.MOV"
)

CHECKPOINT = (
    BASE_DIR
    / "trained"
    / "sentence_model_final.pth"
)


# ============================================================
# DEVICE / CONFIG
# ============================================================

DEVICE = torch.device("cpu")

NUM_FRAMES = 8
IMAGE_SIZE = 224
MAX_NEW_TOKENS = 30


# ============================================================
# IMPORT MODEL
# ============================================================

sys.path.insert(
    0,
    str(BASE_DIR)
)

from sentence_model import SentenceModel


# ============================================================
# VIDEO LOADING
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
    # Select 8 evenly spaced frames
    # --------------------------------------------------------

    indices = np.linspace(
        0,
        total_frames - 1,
        NUM_FRAMES
    ).astype(int)

    print(
        "Selected frames:",
        indices.tolist()
    )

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

        # ----------------------------------------------------
        # BGR -> RGB
        # ----------------------------------------------------

        frame = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2RGB
        )

        # ----------------------------------------------------
        # Resize
        # ----------------------------------------------------

        frame = cv2.resize(
            frame,
            (
                IMAGE_SIZE,
                IMAGE_SIZE
            )
        )

        # ----------------------------------------------------
        # HWC -> CHW
        # ----------------------------------------------------

        frame = frame.transpose(
            2,
            0,
            1
        )

        frames.append(
            frame
        )

    cap.release()

    # --------------------------------------------------------
    # NumPy
    # --------------------------------------------------------

    video = np.stack(
        frames
    ).astype(
        np.float32
    )

    # --------------------------------------------------------
    # 0-255 -> 0-1
    # --------------------------------------------------------

    video = (
        torch.from_numpy(
            video
        )
        / 255.0
    )

    # --------------------------------------------------------
    # [8, 3, 224, 224]
    # ->
    # [1, 8, 3, 224, 224]
    # --------------------------------------------------------

    video = video.unsqueeze(
        0
    )

    return video


# ============================================================
# POSE FEATURE EXTRACTION
# ============================================================

def extract_pose_features(results):

    features = []

    # ========================================================
    # POSE
    # 33 × 3 = 99
    # ========================================================

    if results.pose_landmarks:

        for lm in results.pose_landmarks.landmark:

            features.extend(
                [
                    float(lm.x),
                    float(lm.y),
                    float(lm.z)
                ]
            )

    else:

        features.extend(
            [0.0] * 99
        )

    # ========================================================
    # LEFT HAND
    # 21 × 3 = 63
    # ========================================================

    if results.left_hand_landmarks:

        for lm in results.left_hand_landmarks.landmark:

            features.extend(
                [
                    float(lm.x),
                    float(lm.y),
                    float(lm.z)
                ]
            )

    else:

        features.extend(
            [0.0] * 63
        )

    # ========================================================
    # RIGHT HAND
    # 21 × 3 = 63
    # ========================================================

    if results.right_hand_landmarks:

        for lm in results.right_hand_landmarks.landmark:

            features.extend(
                [
                    float(lm.x),
                    float(lm.y),
                    float(lm.z)
                ]
            )

    else:

        features.extend(
            [0.0] * 63
        )

    # ========================================================
    # CURRENT PROJECT CONVENTION
    # 225 -> 195
    # ========================================================

    features = features[:195]

    if len(features) != 195:

        raise RuntimeError(
            f"Expected 195 pose features, "
            f"got {len(features)}"
        )

    return features


# ============================================================
# POSE SEQUENCE
# ============================================================

def load_pose(video_path):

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
            "Video contains no readable frames."
        )

    # --------------------------------------------------------
    # Same 8 frames as video preprocessing
    # --------------------------------------------------------

    indices = np.linspace(
        0,
        total_frames - 1,
        NUM_FRAMES
    ).astype(int)

    sequence = []

    mp_holistic = (
        mp.solutions.holistic
    )

    print()
    print(
        "Extracting MediaPipe pose..."
    )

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

                print(
                    f"Could not read pose frame {index}"
                )

                sequence.append(
                    [0.0] * 195
                )

                continue

            # ------------------------------------------------
            # BGR -> RGB
            # ------------------------------------------------

            rgb = cv2.cvtColor(
                frame,
                cv2.COLOR_BGR2RGB
            )

            # ------------------------------------------------
            # MediaPipe
            # ------------------------------------------------

            results = holistic.process(
                rgb
            )

            # ------------------------------------------------
            # Extract 195 features
            # ------------------------------------------------

            features = extract_pose_features(
                results
            )

            sequence.append(
                features
            )

    cap.release()

    # --------------------------------------------------------
    # NumPy
    # --------------------------------------------------------

    pose = np.asarray(
        sequence,
        dtype=np.float32
    )

    print(
        "Pose sequence shape:",
        pose.shape
    )

    expected_shape = (
        8,
        195
    )

    if pose.shape != expected_shape:

        raise RuntimeError(
            f"Wrong pose shape. "
            f"Expected {expected_shape}, "
            f"got {pose.shape}"
        )

    # --------------------------------------------------------
    # [8, 195]
    # ->
    # [1, 8, 195]
    # --------------------------------------------------------

    pose = torch.from_numpy(
        pose
    ).unsqueeze(
        0
    )

    return pose


# ============================================================
# LOAD FINAL MODEL
# ============================================================

def load_model():

    print()
    print(
        "Loading final model..."
    )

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
        "Missing:",
        len(missing_keys)
    )

    print(
        "Unexpected:",
        len(unexpected_keys)
    )

    if missing_keys or unexpected_keys:

        print()
        print(
            "Missing keys:"
        )

        for key in missing_keys:
            print(key)

        print()
        print(
            "Unexpected keys:"
        )

        for key in unexpected_keys:
            print(key)

        raise RuntimeError(
            "Final checkpoint/model mismatch."
        )

    model.to(
        DEVICE
    )

    model.eval()

    print(
        "FINAL MODEL READY"
    )

    return model


# ============================================================
# GENERATE SENTENCE
# ============================================================

def generate_sentence(
    model,
    video,
    pose,
    tokenizer
):

    # --------------------------------------------------------
    # Move inputs to device
    # --------------------------------------------------------

    video = video.to(
        DEVICE
    )

    pose = pose.to(
        DEVICE
    )

    # --------------------------------------------------------
    # ENCODER
    # --------------------------------------------------------

    print()
    print(
        "Encoding video + pose..."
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
    # T5 GENERATION
    #
    # Same logic as project's
    # generate_sentence_test.py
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
    # TOKEN IDS
    # --------------------------------------------------------

    print()
    print(
        "=" * 60
    )

    print(
        "GENERATED TOKEN IDS"
    )

    print(
        "=" * 60
    )

    print(
        generated_ids.tolist()
    )

    # --------------------------------------------------------
    # DECODE
    # --------------------------------------------------------

    sentence = tokenizer.decode(
        generated_ids[0],
        skip_special_tokens=True
    )

    return sentence


# ============================================================
# MAIN
# ============================================================

def main():

    print(
        "=" * 60
    )

    print(
        "SIGN AI - FINAL TEXT INFERENCE"
    )

    print(
        "=" * 60
    )

    # ========================================================
    # CHECK VIDEO
    # ========================================================

    if not VIDEO_FILE.exists():

        raise FileNotFoundError(
            f"Video not found:\n{VIDEO_FILE}"
        )

    print()
    print(
        "Using video:"
    )

    print(
        VIDEO_FILE
    )

    # ========================================================
    # CHECK CHECKPOINT
    # ========================================================

    if not CHECKPOINT.exists():

        raise FileNotFoundError(
            f"Checkpoint not found:\n{CHECKPOINT}"
        )

    print()
    print(
        "Using checkpoint:"
    )

    print(
        CHECKPOINT
    )

    # ========================================================
    # TOKENIZER
    # ========================================================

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

    # ========================================================
    # VIDEO
    # ========================================================

    print()
    print(
        "Preparing video..."
    )

    video = load_video(
        VIDEO_FILE
    )

    print(
        "Video shape:",
        tuple(video.shape)
    )

    # ========================================================
    # POSE
    # ========================================================

    print()
    print(
        "Preparing pose..."
    )

    pose = load_pose(
        VIDEO_FILE
    )

    print(
        "Pose shape:",
        tuple(pose.shape)
    )

    # ========================================================
    # MODEL
    # ========================================================

    model = load_model()

    # ========================================================
    # GENERATE
    # ========================================================

    sentence = generate_sentence(
        model,
        video,
        pose,
        tokenizer
    )

    # ========================================================
    # FINAL RESULT
    # ========================================================

    print()
    print(
        "=" * 60
    )

    print(
        "FINAL PREDICTION"
    )

    print(
        "=" * 60
    )

    print()

    if sentence.strip():

        print(
            "Predicted sentence:"
        )

        print(
            sentence
        )

    else:

        print(
            "Predicted sentence: [EMPTY]"
        )

    print()
    print(
        "=" * 60
    )

    print(
        "INFERENCE COMPLETE"
    )

    print(
        "=" * 60
    )


# ============================================================
# RUN
# ============================================================

if __name__ == "__main__":

    main()