import sys
from pathlib import Path

import torch
from torch.utils.data import random_split
from transformers import T5Tokenizer

BASE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE_DIR))

from dataset_loader import ISLDataset
from sentence_model import SentenceModel


# ============================================================
# CONFIG
# ============================================================

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

BASE_CHECKPOINT = (
    BASE_DIR / "pretrained" / "model_best.pth"
)

FINETUNED_CHECKPOINT = (
    BASE_DIR / "trained" / "sentence_model_finetuned_best.pth"
)

MODEL_NAME = "t5-base"

NUM_TEST_SAMPLES = 10
MAX_NEW_TOKENS = 20


# ============================================================
# LOAD MODEL
# ============================================================

print("=" * 70)
print("SIGN AI - TRAINING SANITY TEST")
print("=" * 70)

model = SentenceModel()

print()
print("Loading base checkpoint...")

base = torch.load(
    BASE_CHECKPOINT,
    map_location="cpu"
)

missing, unexpected = model.load_state_dict(
    base,
    strict=False
)

print("Base missing:", len(missing))
print("Base unexpected:", len(unexpected))


print()
print("Loading fine-tuned weights...")

trained = torch.load(
    FINETUNED_CHECKPOINT,
    map_location="cpu"
)

missing, unexpected = model.load_state_dict(
    trained,
    strict=False
)

print(
    "Fine-tuned missing:",
    len(missing)
)

print(
    "Fine-tuned unexpected:",
    len(unexpected)
)

model.to(DEVICE)
model.eval()


# ============================================================
# TOKENIZER
# ============================================================

print()
print("Loading tokenizer...")

tokenizer = T5Tokenizer.from_pretrained(
    MODEL_NAME
)

print("TOKENIZER READY")


# ============================================================
# DATASET
# ============================================================

print()
print("Loading dataset...")

dataset = ISLDataset()

total = len(dataset)

train_size = int(total * 0.80)
val_size = total - train_size

generator = torch.Generator().manual_seed(42)

train_dataset, val_dataset = random_split(
    dataset,
    [train_size, val_size],
    generator=generator
)

print("Total:", total)
print("Train:", len(train_dataset))
print("Validation:", len(val_dataset))


# ============================================================
# TEST TRAINING SAMPLES
# ============================================================

print()
print("=" * 70)
print("TESTING TRAINING SAMPLES")
print("=" * 70)

correct = 0

for i in range(
    min(NUM_TEST_SAMPLES, len(train_dataset))
):

    item = train_dataset[i]

    video = item["video"].unsqueeze(0).to(
        DEVICE
    )

    pose = item["pose"].unsqueeze(0).to(
        DEVICE
    )

    actual = item["text"].strip()

    with torch.no_grad():

        encoder_outputs = model(
            video,
            pose
        )

        generated_ids = (
            model.text_decoder.generate(
                encoder_outputs=encoder_outputs,
                max_new_tokens=MAX_NEW_TOKENS,
                num_beams=4,
                early_stopping=True
            )
        )

    predicted = tokenizer.decode(
        generated_ids[0],
        skip_special_tokens=True
    ).strip()

    match = (
        predicted.lower()
        == actual.lower()
    )

    if match:
        correct += 1

    print()
    print(
        f"{i + 1:02d}. "
        f"{'✓' if match else '✗'}"
    )

    print(
        "Actual:   ",
        actual
    )

    print(
        "Predicted:",
        predicted
    )


# ============================================================
# RESULT
# ============================================================

tested = min(
    NUM_TEST_SAMPLES,
    len(train_dataset)
)

accuracy = (
    correct / tested
) * 100

print()
print("=" * 70)
print("SANITY TEST RESULT")
print("=" * 70)

print(
    f"Training samples tested: {tested}"
)

print(
    f"Correct: {correct}/{tested}"
)

print(
    f"Training-sample Exact Match: "
    f"{accuracy:.2f}%"
)

print("=" * 70)


if accuracy == 0:

    print()
    print(
        "RESULT: MODEL IS NOT MEMORIZING"
    )

    print(
        "Next: training configuration/pipeline needs fixing."
    )

elif accuracy < 50:

    print()
    print(
        "RESULT: WEAK LEARNING"
    )

    print(
        "Model has started learning but is not fitting "
        "even the training samples."
    )

else:

    print()
    print(
        "RESULT: TRAINING PIPELINE CAN LEARN"
    )

    print(
        "Validation problem is likely due to "
        "dataset size/generalization."
    )