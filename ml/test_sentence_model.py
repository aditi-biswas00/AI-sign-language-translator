from pathlib import Path

from sentence_model import load_sentence_model


MODEL_PATH = (
    Path(__file__).resolve().parent
    / "pretrained"
    / "model_best.pth"
)


model = load_sentence_model(
    MODEL_PATH
)

print("\nMODEL READY ✅")