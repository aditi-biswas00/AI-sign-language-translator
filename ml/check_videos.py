import cv2
from pathlib import Path

DATASET = Path.home() / "Downloads" / "isl_dataset"

files = sorted(DATASET.glob("*.mp4"))

vals = []

for f in files:
    cap = cv2.VideoCapture(str(f))

    frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = float(cap.get(cv2.CAP_PROP_FPS))

    if fps <= 0:
        fps = 1.0

    duration = frames / fps

    vals.append(
        (
            f.stem,
            frames,
            round(fps, 2),
            round(duration, 2)
        )
    )

    cap.release()

print("=" * 60)
print("VIDEO DATASET ANALYSIS")
print("=" * 60)

print("VIDEOS:", len(vals))
print("MIN FRAMES:", min(x[1] for x in vals))
print("MAX FRAMES:", max(x[1] for x in vals))

print(
    "AVG FRAMES:",
    round(sum(x[1] for x in vals) / len(vals), 2)
)

print("MIN FPS:", min(x[2] for x in vals))
print("MAX FPS:", max(x[2] for x in vals))

print("MIN DURATION:", min(x[3] for x in vals), "sec")
print("MAX DURATION:", max(x[3] for x in vals), "sec")

print()
print("FIRST 20 VIDEOS")
print("-" * 60)

for x in vals[:20]:
    print(
        "ID:", x[0],
        "| Frames:", x[1],
        "| FPS:", x[2],
        "| Duration:", x[3], "sec"
    )