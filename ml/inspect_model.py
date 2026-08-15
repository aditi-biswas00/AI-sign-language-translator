import torch
from pathlib import Path

MODEL_PATH = Path("../ml/pretrained/model_best.pth")

checkpoint = torch.load(
    MODEL_PATH,
    map_location="cpu"
)

print("\n========== ALL IMPORTANT SHAPES ==========\n")

for key in checkpoint.keys():

    if any(x in key for x in [
        "cls_token",
        "position_embeddings",
        "time_embeddings",
        "patch_embeddings.projection.weight",
        "pose_encoder.fc_in.weight",
        "pose_encoder.fc_in.bias",
        "fusion.",
        "dim_mapper.",
        "text_decoder.shared.weight",
        "text_decoder.lm_head.weight"
    ]):

        print(
            f"{key:75} "
            f"{tuple(checkpoint[key].shape)}"
        )

print("\n========== VIDEO LAYERS ==========")

video_layers = set()

for key in checkpoint.keys():

    if key.startswith("video_encoder.encoder.layer."):

        parts = key.split(".")

        if len(parts) > 3:
            video_layers.add(parts[3])

print(
    "Video Transformer layers:",
    len(video_layers)
)

print(
    "Layer numbers:",
    sorted(video_layers, key=int)
)


print("\n========== POSE LAYERS ==========")

pose_layers = set()

for key in checkpoint.keys():

    if "pose_encoder.transformer.layers." in key:

        parts = key.split(".")

        if len(parts) > 3:
            pose_layers.add(parts[3])

print(
    "Pose Transformer layers:",
    len(pose_layers)
)

print(
    "Layer numbers:",
    sorted(pose_layers, key=int)
)

print("\n========== DONE ==========")