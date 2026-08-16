from flask import Flask, request, jsonify
from flask_cors import CORS
import os
import sys
import base64
import io
import json
from datetime import datetime

import cv2
import numpy as np
import torch
import mediapipe as mp

from PIL import Image
from transformers import T5Tokenizer


# ============================================================
# PATHS
# ============================================================

BACKEND_DIR = os.path.dirname(
    os.path.abspath(__file__)
)

PROJECT_ROOT = os.path.dirname(
    BACKEND_DIR
)


# ============================================================
# ISL ALPHABET MODEL
# ============================================================

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from ml.predict import predict_landmarks


# ============================================================
# ML DIRECTORY
# ============================================================

ML_DIR = os.path.join(
    PROJECT_ROOT,
    "ml"
)

if ML_DIR not in sys.path:
    sys.path.insert(0, ML_DIR)


try:

    from sentence_model import SentenceModel

except ImportError as e:

    raise ImportError(

        f"Could not import SentenceModel from: {ML_DIR}\n"
        f"Python path: {sys.path}\n"
        f"Original error: {e}"

    )


# ============================================================
# CHECKPOINT
# ============================================================

CHECKPOINT = os.path.join(
    ML_DIR,
    "trained",
    "sentence_model_final.pth"
)


# ============================================================
# DATASET
# ============================================================

BASE_DATASET = os.path.join(
    ML_DIR,
    "dataset"
)


# ============================================================
# CONFIG
# ============================================================

DEVICE = torch.device(
    "cpu"
)

NUM_FRAMES = 8

IMAGE_SIZE = 224

POSE_FEATURES = 195

MAX_NEW_TOKENS = 30


# ============================================================
# FLASK
# ============================================================

app = Flask(
    __name__
)

CORS(
    app
)


# ============================================================
# CREATE DATASET FOLDERS
# ============================================================

os.makedirs(
    os.path.join(
        BASE_DATASET,
        "ISL"
    ),
    exist_ok=True
)

os.makedirs(
    os.path.join(
        BASE_DATASET,
        "ASL"
    ),
    exist_ok=True
)


# ============================================================
# LOAD SENTENCE MODEL
# ============================================================

print()
print("=" * 60)
print("SIGN AI - ML BACKEND")
print("=" * 60)

print()
print("Loading SentenceModel...")


model = SentenceModel()


checkpoint = torch.load(
    CHECKPOINT,
    map_location=DEVICE
)


missing, unexpected = model.load_state_dict(
    checkpoint,
    strict=False
)


print(
    "Missing:",
    len(missing)
)

print(
    "Unexpected:",
    len(unexpected)
)


if missing or unexpected:

    raise RuntimeError(
        "Checkpoint does not exactly match SentenceModel."
    )


model.to(
    DEVICE
)

model.eval()


print()
print("FINAL MODEL READY")


# ============================================================
# TOKENIZER
# ============================================================

print()
print("Loading T5 tokenizer...")


tokenizer = T5Tokenizer.from_pretrained(
    "t5-base"
)


print(
    "TOKENIZER READY"
)


# ============================================================
# MEDIAPIPE
# ============================================================

mp_holistic = mp.solutions.holistic


# ============================================================
# HOME
# ============================================================

@app.route(
    "/",
    methods=["GET"]
)
def home():

    return jsonify({

        "status":
            "running",

        "message":
            "Sign AI ML Backend is running",

        "model":
            "sentence_model_final.pth",

        "endpoint":
            "/api/predict"

    })


# ============================================================
# ISL ALPHABET PREDICTION API
# ============================================================

@app.route(
    "/api/predict-alphabet",
    methods=["POST", "OPTIONS"]
)
def predict_alphabet():

    # --------------------------------------------------------
    # CORS PREFLIGHT
    # --------------------------------------------------------

    if request.method == "OPTIONS":

        return jsonify({

            "success":
                True

        }), 200


    try:

        # ----------------------------------------------------
        # READ JSON
        # ----------------------------------------------------

        data = request.get_json(
            silent=True
        )


        if not data:

            return jsonify({

                "success":
                    False,

                "prediction":
                    None,

                "confidence":
                    0,

                "message":
                    "No JSON data received"

            }), 400


        # ----------------------------------------------------
        # GET LANDMARKS
        # ----------------------------------------------------

        landmarks = data.get(
            "landmarks",
            []
        )


        # ----------------------------------------------------
        # VALIDATE TYPE
        # ----------------------------------------------------

        if not isinstance(
            landmarks,
            list
        ):

            return jsonify({

                "success":
                    False,

                "prediction":
                    None,

                "confidence":
                    0,

                "message":
                    "Landmarks must be an array"

            }), 400


        # ----------------------------------------------------
        # MEDIAPIPE HAND = 21 LANDMARKS
        # ----------------------------------------------------

        if len(landmarks) != 21:

            return jsonify({

                "success":
                    False,

                "prediction":
                    None,

                "confidence":
                    0,

                "message":
                    (
                        "Expected 21 landmarks, "
                        f"received {len(landmarks)}"
                    )

            }), 400


        print()
        print("=" * 60)
        print(
            "        ISL ALPHABET ML PREDICTION"
        )
        print("=" * 60)


        print(
            "Landmarks received:",
            len(landmarks)
        )


        print(
            "Target:",
            data.get(
                "target",
                ""
            )
        )


        # ----------------------------------------------------
        # ACTUAL TRAINED ISL MODEL
        # ----------------------------------------------------

        result = predict_landmarks(
            landmarks
        )


        # ----------------------------------------------------
        # PRINT RESULT
        # ----------------------------------------------------

        print(
            "Prediction:",
            result.get(
                "prediction"
            )
        )


        print(
            "Confidence:",
            result.get(
                "confidence"
            )
        )


        print("=" * 60)


        # ----------------------------------------------------
        # RETURN MODEL RESULT
        # ----------------------------------------------------

        return jsonify(
            result
        ), 200


    except Exception as error:

        print()
        print(
            "Alphabet ML Prediction Error:"
        )

        print(
            error
        )


        import traceback

        traceback.print_exc()


        return jsonify({

            "success":
                False,

            "prediction":
                None,

            "confidence":
                0,

            "message":
                str(error)

        }), 500


# ============================================================
# DECODE BASE64 FRAME
# ============================================================

def decode_frame(
    frame_data
):

    if not frame_data:

        return None


    try:

        # ----------------------------------------------------
        # REMOVE DATA URL PREFIX
        # ----------------------------------------------------

        if "," in frame_data:

            frame_data = (
                frame_data
                .split(
                    ",",
                    1
                )[1]
            )


        image_bytes = base64.b64decode(
            frame_data
        )


        image = Image.open(
            io.BytesIO(
                image_bytes
            )
        ).convert(
            "RGB"
        )


        frame = np.array(
            image
        )


        return frame


    except Exception as error:

        print(
            "Frame decode error:",
            error
        )


        return None


# ============================================================
# PREPARE VIDEO
# ============================================================

def prepare_video(
    frames
):

    if len(frames) != NUM_FRAMES:

        raise ValueError(

            f"Expected {NUM_FRAMES} frames, "
            f"received {len(frames)}"

        )


    processed = []


    for frame in frames:

        if frame is None:

            raise ValueError(
                "Invalid video frame."
            )


        frame = cv2.resize(

            frame,

            (
                IMAGE_SIZE,
                IMAGE_SIZE
            )

        )


        frame = frame.astype(
            np.float32
        )


        frame = frame / 255.0


        frame = frame.transpose(
            2,
            0,
            1
        )


        processed.append(
            frame
        )


    video = np.stack(
        processed
    )


    video = torch.from_numpy(
        video
    )


    video = video.unsqueeze(
        0
    )


    return video.to(
        DEVICE
    )


# ============================================================
# POSE FEATURES
# EXACTLY MATCH TRAINING PREPROCESSING
# ============================================================

def extract_pose_features(
    results
):

    features = []


    # ========================================================
    # 1. POSE LANDMARKS
    # 33 x 3 = 99
    # ========================================================

    if results.pose_landmarks:

        for landmark in (
            results.pose_landmarks.landmark
        ):

            x = float(
                landmark.x
            ) * 1920.0

            y = float(
                landmark.y
            ) * 1080.0

            z = float(
                landmark.z
            )


            features.extend([

                x,
                y,
                z

            ])


    else:

        features.extend(
            [0.0] * 99
        )


    # ========================================================
    # 2. LEFT HAND
    # 21 x 3 = 63
    # ========================================================

    if results.left_hand_landmarks:

        for landmark in (
            results.left_hand_landmarks.landmark
        ):

            x = float(
                landmark.x
            ) * 1920.0

            y = float(
                landmark.y
            ) * 1080.0

            z = float(
                landmark.z
            )


            features.extend([

                x,
                y,
                z

            ])


    else:

        features.extend(
            [0.0] * 63
        )


    # ========================================================
    # 3. RIGHT HAND
    # 21 x 3 = 63
    # ========================================================

    if results.right_hand_landmarks:

        for landmark in (
            results.right_hand_landmarks.landmark
        ):

            x = float(
                landmark.x
            ) * 1920.0

            y = float(
                landmark.y
            ) * 1080.0

            z = float(
                landmark.z
            )


            features.extend([

                x,
                y,
                z

            ])


    else:

        features.extend(
            [0.0] * 63
        )


    # ========================================================
    # TOTAL
    #
    # 99 + 63 + 63 = 225
    #
    # TRAINING:
    # features[:, :195]
    # ========================================================

    features = features[:195]


    if len(features) != 195:

        raise RuntimeError(

            f"Expected 195 pose features, "
            f"got {len(features)}"

        )


    # ========================================================
    # NORMALIZATION
    # ========================================================

    for i in range(
        0,
        195,
        3
    ):

        # X
        features[i] /= 1920.0

        # Y
        features[i + 1] /= 1080.0

        # Z unchanged


    return features


# ============================================================
# PREPARE POSE
# ============================================================

def prepare_pose(
    frames
):

    if len(frames) != NUM_FRAMES:

        raise ValueError(

            f"Expected {NUM_FRAMES} frames, "
            f"received {len(frames)}"

        )


    sequence = []


    with mp_holistic.Holistic(

        static_image_mode=False,

        model_complexity=1,

        min_detection_confidence=0.5,

        min_tracking_confidence=0.5

    ) as holistic:


        for frame in frames:

            if frame is None:

                sequence.append(
                    [0.0] * POSE_FEATURES
                )

                continue


            results = holistic.process(
                frame
            )


            features = (
                extract_pose_features(
                    results
                )
            )


            sequence.append(
                features
            )


    pose = np.asarray(

        sequence,

        dtype=np.float32

    )


    if pose.shape != (

        NUM_FRAMES,
        POSE_FEATURES

    ):

        raise RuntimeError(

            f"Wrong pose shape: "
            f"{pose.shape}"

        )


    pose = torch.from_numpy(
        pose
    )


    pose = pose.unsqueeze(
        0
    )


    return pose.to(
        DEVICE
    )


# ============================================================
# GENERATE SENTENCE
# ============================================================

def generate_sentence(
    encoder_outputs
):

    with torch.no_grad():

        generated_ids = (

            model.text_decoder.generate(

                encoder_outputs=
                    encoder_outputs,

                max_new_tokens=
                    MAX_NEW_TOKENS,

                num_beams=4,

                early_stopping=True

            )

        )


    sentence = tokenizer.decode(

        generated_ids[0],

        skip_special_tokens=True

    ).strip()


    return sentence


# ============================================================
# SENTENCE PREDICT API
# ============================================================

@app.route(
    "/api/predict",
    methods=["POST"]
)
def predict():

    try:

        data = request.get_json()


        if not data:

            return jsonify({

                "success":
                    False,

                "message":
                    "No JSON data received"

            }), 400


        frames_data = data.get(
            "frames",
            []
        )


        if not isinstance(
            frames_data,
            list
        ):

            return jsonify({

                "success":
                    False,

                "message":
                    "frames must be an array"

            }), 400


        if len(frames_data) != NUM_FRAMES:

            return jsonify({

                "success":
                    False,

                "message":
                    (
                        f"Exactly {NUM_FRAMES} "
                        "frames are required."
                    )

            }), 400


        # ----------------------------------------------------
        # DECODE FRAMES
        # ----------------------------------------------------

        print()

        print(
            "Received frames:",
            len(frames_data)
        )


        frames = []


        for item in frames_data:

            frame = decode_frame(
                item
            )


            if frame is None:

                return jsonify({

                    "success":
                        False,

                    "message":
                        (
                            "Could not decode one "
                            "of the frames."
                        )

                }), 400


            frames.append(
                frame
            )


        # ----------------------------------------------------
        # VIDEO
        # ----------------------------------------------------

        video = prepare_video(
            frames
        )


        print(
            "Video:",
            tuple(
                video.shape
            )
        )


        # ----------------------------------------------------
        # POSE
        # ----------------------------------------------------

        pose = prepare_pose(
            frames
        )


        print(
            "Pose:",
            tuple(
                pose.shape
            )
        )


        # ----------------------------------------------------
        # MODEL
        # ----------------------------------------------------

        print(
            "Running multimodal model..."
        )


        with torch.no_grad():

            encoder_outputs = model(

                video,

                pose

            )


        print(

            "Encoder output:",

            tuple(

                encoder_outputs
                .last_hidden_state
                .shape

            )

        )


        # ----------------------------------------------------
        # GENERATION
        # ----------------------------------------------------

        sentence = generate_sentence(
            encoder_outputs
        )


        print(
            "Prediction:",
            sentence
        )


        # ----------------------------------------------------
        # RESPONSE
        # ----------------------------------------------------

        return jsonify({

            "success":
                True,

            "prediction":
                sentence,

            "confidence":
                None,

            "frames":
                NUM_FRAMES

        })


    except Exception as error:

        print()

        print(
            "Prediction Error:",
            error
        )


        import traceback

        traceback.print_exc()


        return jsonify({

            "success":
                False,

            "message":
                str(error)

        }), 500


# ============================================================
# DATASET SAVE API
# ============================================================

@app.route(
    "/api/dataset/save",
    methods=["POST"]
)
def save_dataset():

    try:

        data = request.get_json()


        if not data:

            return jsonify({

                "success":
                    False,

                "message":
                    "No JSON data received"

            }), 400


        language = str(

            data.get(
                "language",
                "ISL"
            )

        ).upper().strip()


        category = str(

            data.get(
                "category",
                "alphabet"
            )

        ).strip()


        label = str(

            data.get(
                "label",
                ""
            )

        ).strip()


        landmarks = data.get(
            "landmarks",
            []
        )


        if language not in [

            "ISL",
            "ASL"

        ]:

            return jsonify({

                "success":
                    False,

                "message":
                    "Invalid language."

            }), 400


        if not label:

            return jsonify({

                "success":
                    False,

                "message":
                    "Gesture label is required"

            }), 400


        if not landmarks:

            return jsonify({

                "success":
                    False,

                "message":
                    "No hand landmarks received"

            }), 400


        if len(landmarks) != 21:

            return jsonify({

                "success":
                    False,

                "message":
                    (
                        "Expected 21 landmarks, "
                        f"received {len(landmarks)}"
                    )

            }), 400


        # ----------------------------------------------------
        # SAFE LABEL
        # ----------------------------------------------------

        safe_label = "".join(

            character

            for character in label.upper()

            if character.isalnum()
            or character == "_"

        )


        if not safe_label:

            safe_label = "UNKNOWN"


        # ----------------------------------------------------
        # SAVE FOLDER
        # ----------------------------------------------------

        save_folder = os.path.join(

            BASE_DATASET,

            language,

            safe_label

        )


        os.makedirs(

            save_folder,

            exist_ok=True

        )


        # ----------------------------------------------------
        # FILE NAME
        # ----------------------------------------------------

        timestamp = datetime.now().strftime(

            "%Y%m%d_%H%M%S_%f"

        )


        filename = (

            f"{safe_label}_"
            f"{timestamp}.json"

        )


        file_path = os.path.join(

            save_folder,

            filename

        )


        # ----------------------------------------------------
        # SAMPLE
        # ----------------------------------------------------

        sample = {

            "language":
                language,

            "category":
                category,

            "label":
                safe_label,

            "landmarks":
                landmarks,

            "created_at":
                datetime.now().isoformat()

        }


        # ----------------------------------------------------
        # SAVE JSON
        # ----------------------------------------------------

        with open(

            file_path,

            "w",

            encoding="utf-8"

        ) as file:

            json.dump(

                sample,

                file,

                indent=2

            )


        # ----------------------------------------------------
        # RESPONSE
        # ----------------------------------------------------

        return jsonify({

            "success":
                True,

            "message":
                "Dataset sample saved successfully",

            "language":
                language,

            "category":
                category,

            "label":
                safe_label,

            "file":
                filename,

            "path":
                os.path.relpath(

                    file_path,

                    PROJECT_ROOT

                )

        })


    except Exception as error:

        print(
            "Dataset Save Error:",
            error
        )


        return jsonify({

            "success":
                False,

            "message":
                str(error)

        }), 500


# ============================================================
# DATASET COUNT API
# ============================================================

@app.route(
    "/api/dataset/count",
    methods=["GET"]
)
def dataset_count():

    try:

        result = {

            "ISL": {},

            "ASL": {}

        }


        for language in [

            "ISL",
            "ASL"

        ]:

            language_folder = os.path.join(

                BASE_DATASET,

                language

            )


            if not os.path.exists(
                language_folder
            ):

                continue


            for label in os.listdir(
                language_folder
            ):

                label_folder = os.path.join(

                    language_folder,

                    label

                )


                if os.path.isdir(
                    label_folder
                ):

                    files = [

                        file

                        for file in os.listdir(
                            label_folder
                        )

                        if file.endswith(
                            ".json"
                        )

                    ]


                    result[

                        language

                    ][

                        label

                    ] = len(files)


        return jsonify({

            "success":
                True,

            "counts":
                result

        })


    except Exception as error:

        print(
            "Dataset Count Error:",
            error
        )


        return jsonify({

            "success":
                False,

            "message":
                str(error)

        }), 500


# ============================================================
# SERVER START
# ============================================================

if __name__ == "__main__":

    print()

    print("=" * 60)

    print(
        "        SIGN AI - ML BACKEND"
    )

    print("=" * 60)


    print()

    print(
        "Server: "
        "http://127.0.0.1:5000"
    )


    print(

        "Sentence Prediction: "
        "http://127.0.0.1:5000/api/predict"

    )


    print(

        "ISL Alphabet Prediction: "
        "http://127.0.0.1:5000/api/predict-alphabet"

    )


    print(

        "Dataset: ",
        BASE_DATASET

    )


    print("=" * 60)

    print()


    app.run(

        host="127.0.0.1",

        port=5000,

        debug=True

    )