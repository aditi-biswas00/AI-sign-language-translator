import csv
import cv2
import mediapipe as mp
from pathlib import Path


# ============================================================
# PATH CONFIGURATION
# ============================================================

# extract_landmarks.py is inside:
# ml/models/

BASE_DIR = Path(__file__).resolve().parent.parent

DATASET_DIR = BASE_DIR / "dataset"
OUTPUT_FILE = BASE_DIR / "landmarks.csv"


# ============================================================
# SUPPORTED VIDEO FORMATS
# ============================================================

VIDEO_EXTENSIONS = {
    ".mp4",
    ".avi",
    ".mov",
    ".mkv",
    ".webm"
}


# ============================================================
# MEDIAPIPE
# ============================================================

mp_hands = mp.solutions.hands

hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    model_complexity=1,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)


# ============================================================
# LANDMARK NORMALIZATION
# ============================================================

def normalize_landmarks(landmarks):

    wrist = landmarks[0]

    features = []

    for landmark in landmarks:

        x = landmark.x - wrist.x
        y = landmark.y - wrist.y
        z = landmark.z - wrist.z

        features.extend([
            x,
            y,
            z
        ])

    return features


# ============================================================
# PROCESS ONE VIDEO
# ============================================================

def process_video(video_path, label, writer):

    print(f"Processing: {video_path}")

    cap = cv2.VideoCapture(str(video_path))

    if not cap.isOpened():

        print(f"ERROR: Could not open {video_path}")

        return 0


    frame_number = 0
    saved_samples = 0


    while True:

        success, frame = cap.read()

        if not success:
            break


        frame_number += 1


        # ----------------------------------------------------
        # Take every 5th frame
        # ----------------------------------------------------

        if frame_number % 5 != 0:
            continue


        # ----------------------------------------------------
        # BGR -> RGB
        # ----------------------------------------------------

        rgb_frame = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2RGB
        )


        # ----------------------------------------------------
        # MediaPipe Hand Detection
        # ----------------------------------------------------

        results = hands.process(rgb_frame)


        if not results.multi_hand_landmarks:
            continue


        # ----------------------------------------------------
        # First detected hand
        # ----------------------------------------------------

        hand_landmarks = (
            results.multi_hand_landmarks[0]
        )


        # ----------------------------------------------------
        # 21 landmarks -> 63 features
        # ----------------------------------------------------

        features = normalize_landmarks(
            hand_landmarks.landmark
        )


        if len(features) != 63:
            continue


        # ----------------------------------------------------
        # Save:
        #
        # LABEL + 63 FEATURES
        # ----------------------------------------------------

        writer.writerow(
            [label] + features
        )

        saved_samples += 1


    cap.release()

    print(
        f"  Samples saved: {saved_samples}"
    )

    return saved_samples


# ============================================================
# FIND LABEL FOLDERS
# ============================================================

def find_label_folders():

    folders = []

    if not DATASET_DIR.exists():

        print(
            f"Dataset folder not found:\n{DATASET_DIR}"
        )

        return folders


    for item in DATASET_DIR.iterdir():

        if item.is_dir():

            label = item.name.strip()

            # Only alphabet folders A-Z
            if (
                len(label) == 1
                and label.upper().isalpha()
            ):

                folders.append(
                    item
                )


    folders.sort(
        key=lambda x: x.name.upper()
    )

    return folders


# ============================================================
# FIND VIDEOS RECURSIVELY
# ============================================================

def find_videos(folder):

    videos = []

    for file in folder.rglob("*"):

        if (
            file.is_file()
            and file.suffix.lower()
            in VIDEO_EXTENSIONS
        ):

            videos.append(file)


    return sorted(videos)


# ============================================================
# MAIN
# ============================================================

def main():

    print()
    print("=" * 60)
    print("SIGN AI - ISL LANDMARK EXTRACTION")
    print("=" * 60)
    print()


    print(
        f"Dataset directory:\n{DATASET_DIR}"
    )

    print(
        f"Output file:\n{OUTPUT_FILE}"
    )

    print()


    # --------------------------------------------------------
    # FIND A-Z FOLDERS
    # --------------------------------------------------------

    label_folders = find_label_folders()


    if not label_folders:

        print("No A-Z folders found.")
        print()
        print(
            "Expected structure:"
        )

        print(
            """
ml/
├── dataset/
│   ├── A/
│   ├── B/
│   ├── C/
│   └── ...
└── models/
    └── extract_landmarks.py
"""
        )

        return


    print(
        "Labels found:"
    )

    print(
        [
            folder.name
            for folder in label_folders
        ]
    )

    print()


    # --------------------------------------------------------
    # CREATE CSV
    # --------------------------------------------------------

    with open(
        OUTPUT_FILE,
        "w",
        newline="",
        encoding="utf-8"
    ) as csv_file:

        writer = csv.writer(csv_file)


        # ----------------------------------------------------
        # HEADER
        # ----------------------------------------------------

        header = ["label"]


        for i in range(21):

            header.extend([
                f"x{i}",
                f"y{i}",
                f"z{i}"
            ])


        writer.writerow(header)


        total_samples = 0


        # ----------------------------------------------------
        # PROCESS EACH LETTER
        # ----------------------------------------------------

        for folder in label_folders:

            label = folder.name.upper()

            print()
            print("-" * 50)
            print(f"LETTER: {label}")
            print("-" * 50)


            videos = find_videos(folder)


            print(
                f"Videos found: {len(videos)}"
            )


            if not videos:

                print(
                    f"No videos found for {label}"
                )

                continue


            letter_samples = 0


            for video in videos:

                samples = process_video(
                    video,
                    label,
                    writer
                )

                letter_samples += samples


            print(
                f"Total {label} samples: "
                f"{letter_samples}"
            )


            total_samples += letter_samples


    hands.close()


    # --------------------------------------------------------
    # COMPLETED
    # --------------------------------------------------------

    print()
    print("=" * 60)
    print("LANDMARK EXTRACTION COMPLETED")
    print("=" * 60)

    print(
        f"Total samples: {total_samples}"
    )

    print(
        f"CSV saved at:\n{OUTPUT_FILE}"
    )

    print()


# ============================================================
# RUN
# ============================================================

if __name__ == "__main__":

    main()