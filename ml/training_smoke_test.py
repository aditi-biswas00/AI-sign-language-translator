import sys
from pathlib import Path

import torch
from transformers import T5Tokenizer

# ============================================================
# PATHS
# ============================================================

BASE_DIR = Path(__file__).resolve().parent

CHECKPOINT = (
    BASE_DIR
    / "pretrained"
    / "model_best.pth"
)

sys.path.insert(
    0,
    str(BASE_DIR)
)

from dataset_loader import ISLDataset
from sentence_model import SentenceModel


# ============================================================
# CONFIG
# ============================================================

DEVICE = torch.device("cpu")

MODEL_NAME = "t5-base"

LEARNING_RATE = 1e-5


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 60)
    print("SIGN AI - TRAINING SMOKE TEST")
    print("=" * 60)

    # --------------------------------------------------------
    # DATASET
    # --------------------------------------------------------

    print()
    print("Loading dataset...")

    dataset = ISLDataset()

    print(
        "Dataset samples:",
        len(dataset)
    )

    if len(dataset) == 0:

        raise RuntimeError(
            "Dataset is empty."
        )

    # --------------------------------------------------------
    # ONE SAMPLE
    # --------------------------------------------------------

    sample = dataset[0]

    video = sample["video"].unsqueeze(0)
    pose = sample["pose"].unsqueeze(0)
    text = sample["text"]

    print()
    print("Sample:")
    print(
        "Video:",
        tuple(video.shape)
    )

    print(
        "Pose:",
        tuple(pose.shape)
    )

    print(
        "Text:",
        text
    )

    # --------------------------------------------------------
    # TOKENIZER
    # --------------------------------------------------------

    print()
    print("Loading tokenizer...")

    tokenizer = T5Tokenizer.from_pretrained(
        MODEL_NAME
    )

    print(
        "Tokenizer ready."
    )

    # --------------------------------------------------------
    # TOKENIZE TARGET
    # --------------------------------------------------------

    target = tokenizer(
        text,
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=32
    )

    labels = target.input_ids

    labels[
        labels == tokenizer.pad_token_id
    ] = -100

    print()
    print(
        "Labels:",
        tuple(labels.shape)
    )

    # --------------------------------------------------------
    # MODEL
    # --------------------------------------------------------

    print()
    print("Loading model...")

    model = SentenceModel()

    checkpoint = torch.load(
        CHECKPOINT,
        map_location=DEVICE
    )

    missing, unexpected = (
        model.load_state_dict(
            checkpoint,
            strict=False
        )
    )

    print(
        "Missing keys:",
        len(missing)
    )

    print(
        "Unexpected keys:",
        len(unexpected)
    )

    if missing or unexpected:

        raise RuntimeError(
            "Checkpoint mismatch."
        )

    model.to(
        DEVICE
    )

    model.train()

    print(
        "Model ready."
    )

    # --------------------------------------------------------
    # OPTIMIZER
    # --------------------------------------------------------

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE
    )

    print()
    print(
        "Optimizer ready."
    )

    # --------------------------------------------------------
    # MOVE INPUTS
    # --------------------------------------------------------

    video = video.to(
        DEVICE
    )

    pose = pose.to(
        DEVICE
    )

    labels = labels.to(
        DEVICE
    )

    # --------------------------------------------------------
    # FORWARD
    # --------------------------------------------------------

    print()
    print(
        "Running multimodal encoder..."
    )

    optimizer.zero_grad()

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
    # T5 DECODER + LOSS
    # --------------------------------------------------------

    print()
    print(
        "Running T5 decoder + loss..."
    )

    decoder_output = model.text_decoder(
        encoder_outputs=encoder_outputs,
        labels=labels
    )

    loss = decoder_output.loss

    print()
    print(
        "Loss:",
        float(loss.item())
    )

    if not torch.isfinite(loss):

        raise RuntimeError(
            "Loss is NaN or infinite."
        )

    # --------------------------------------------------------
    # BACKWARD
    # --------------------------------------------------------

    print()
    print(
        "Running backward..."
    )

    loss.backward()

    # --------------------------------------------------------
    # CHECK GRADIENTS
    # --------------------------------------------------------

    gradient_count = 0

    for parameter in model.parameters():

        if parameter.grad is not None:

            if torch.isfinite(
                parameter.grad
            ).all():

                gradient_count += 1

    print(
        "Parameters with valid gradients:",
        gradient_count
    )

    if gradient_count == 0:

        raise RuntimeError(
            "No valid gradients found."
        )

    # --------------------------------------------------------
    # OPTIMIZER STEP
    # --------------------------------------------------------

    print()
    print(
        "Running optimizer step..."
    )

    optimizer.step()

    # --------------------------------------------------------
    # RESULT
    # --------------------------------------------------------

    print()
    print("=" * 60)
    print(
        "TRAINING SMOKE TEST PASSED ✅"
    )
    print("=" * 60)

    print()
    print(
        "Dataset"
        " → Multimodal Encoder"
        " → T5 Decoder"
        " → Loss"
        " → Backward"
        " → Optimizer"
    )

    print(
        "training pipeline is working."
    )


# ============================================================
# RUN
# ============================================================

if __name__ == "__main__":
    main()