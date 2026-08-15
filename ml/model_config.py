import torch
from pathlib import Path

MODEL_PATH = Path("../ml/pretrained/model_best.pth")

checkpoint = torch.load(
    MODEL_PATH,
    map_location="cpu"
)

print("\n========== VIDEO CONFIG ==========\n")

for key, value in checkpoint.items():

    if key.startswith("video_encoder.embeddings"):

        print(
            f"{key:75} -> {tuple(value.shape)}"
        )


print("\n========== T5 CONFIG ==========\n")

for key, value in checkpoint.items():

    if key.startswith("text_decoder"):

        print(
            f"{key:75} -> {tuple(value.shape)}"
        )


print("\n========== FINAL VIDEO LAYER ==========\n")

for key, value in checkpoint.items():

    if key.startswith("video_encoder.layernorm"):

        print(
            f"{key:75} -> {tuple(value.shape)}"
        )


print("\n========== DONE ==========")