import sys
from pathlib import Path

import torch
from torch.utils.data import DataLoader, random_split
from transformers import T5Tokenizer


# ============================================================
# PATHS
# ============================================================

BASE_DIR = Path(__file__).resolve().parent

# Original pretrained model
BASE_CHECKPOINT = (
    BASE_DIR
    / "pretrained"
    / "model_best.pth"
)

# NEW fine-tuned weights
FINETUNED_CHECKPOINT = (
    BASE_DIR
    / "trained"
    / "sentence_model_finetuned_best.pth"
)


# ============================================================
# IMPORTS
# ============================================================

sys.path.insert(
    0,
    str(BASE_DIR)
)

from dataset_loader import ISLDataset
from sentence_model import SentenceModel


# ============================================================
# CONFIG
# ============================================================

DEVICE = torch.device(
    "cuda"
    if torch.cuda.is_available()
    else "cpu"
)

MODEL_NAME = "t5-base"

TRAIN_RATIO = 0.80

BATCH_SIZE = 1

MAX_LENGTH = 32

NUM_WORKERS = 0

MAX_NEW_TOKENS = 40

# Start with complete validation set
# Your dataset has 488 samples
# 80% train = 390
# 20% validation = 98
MAX_EVALUATION_SAMPLES = 98


# ============================================================
# COLLATE
# ============================================================

def collate_fn(batch):

    videos = torch.stack(
        [
            item["video"]
            for item in batch
        ]
    )

    poses = torch.stack(
        [
            item["pose"]
            for item in batch
        ]
    )

    texts = [
        item["text"]
        for item in batch
    ]

    return (
        videos,
        poses,
        texts
    )


# ============================================================
# LOAD MODEL
# ============================================================

def load_model():

    print()
    print("=" * 70)
    print("LOADING FINE-TUNED MODEL")
    print("=" * 70)


    # --------------------------------------------------------
    # CHECK FILES
    # --------------------------------------------------------

    if not BASE_CHECKPOINT.exists():

        raise FileNotFoundError(
            f"Base checkpoint not found:\n"
            f"{BASE_CHECKPOINT}"
        )


    if not FINETUNED_CHECKPOINT.exists():

        raise FileNotFoundError(
            f"Fine-tuned checkpoint not found:\n"
            f"{FINETUNED_CHECKPOINT}"
        )


    # --------------------------------------------------------
    # CREATE MODEL
    # --------------------------------------------------------

    model = SentenceModel()


    # --------------------------------------------------------
    # LOAD BASE PRETRAINED CHECKPOINT
    # --------------------------------------------------------

    print()
    print(
        "Loading base pretrained checkpoint..."
    )

    base_checkpoint = torch.load(
        BASE_CHECKPOINT,
        map_location="cpu"
    )

    missing_base, unexpected_base = (
        model.load_state_dict(
            base_checkpoint,
            strict=False
        )
    )

    print(
        "Base missing keys:",
        len(missing_base)
    )

    print(
        "Base unexpected keys:",
        len(unexpected_base)
    )

    if missing_base or unexpected_base:

        raise RuntimeError(
            "Base checkpoint/model mismatch."
        )


    # --------------------------------------------------------
    # LOAD FINE-TUNED WEIGHTS
    # --------------------------------------------------------

    print()
    print(
        "Loading fine-tuned weights..."
    )

    print(
        "Checkpoint:"
    )

    print(
        FINETUNED_CHECKPOINT
    )

    finetuned_checkpoint = torch.load(
        FINETUNED_CHECKPOINT,
        map_location="cpu"
    )

    missing_finetuned, unexpected_finetuned = (
        model.load_state_dict(
            finetuned_checkpoint,
            strict=False
        )
    )

    print()
    print(
        "Fine-tuned weights loaded:"
    )

    print(
        "Fine-tuned missing keys:",
        len(missing_finetuned)
    )

    print(
        "Fine-tuned unexpected keys:",
        len(unexpected_finetuned)
    )

    # --------------------------------------------------------
    # IMPORTANT
    # --------------------------------------------------------

    print()
    print(
        "IMPORTANT:"
    )

    print(
        "Missing fine-tuned keys are expected because"
    )

    print(
        "only trainable parameters were saved."
    )


    # --------------------------------------------------------
    # MOVE TO DEVICE
    # --------------------------------------------------------

    model.to(
        DEVICE
    )

    model.eval()


    print()
    print(
        "MODEL READY"
    )

    print(
        "Device:",
        DEVICE
    )

    if DEVICE.type == "cuda":

        print(
            "GPU:",
            torch.cuda.get_device_name(0)
        )

    return model


# ============================================================
# MAIN
# ============================================================

def main():

    print()
    print("=" * 70)
    print(
        "SIGN AI - FINE-TUNED MODEL EVALUATION"
    )
    print("=" * 70)


    # ========================================================
    # TOKENIZER
    # ========================================================

    print()
    print(
        "Loading tokenizer..."
    )

    tokenizer = T5Tokenizer.from_pretrained(
        MODEL_NAME
    )

    print(
        "TOKENIZER READY"
    )


    # ========================================================
    # DATASET
    # ========================================================

    print()
    print(
        "=" * 70
    )

    print(
        "LOADING DATASET"
    )

    print(
        "=" * 70
    )

    dataset = ISLDataset()

    total_samples = len(
        dataset
    )

    print(
        "Total samples:",
        total_samples
    )


    # ========================================================
    # TRAIN / VALIDATION SPLIT
    # ========================================================

    train_size = int(
        total_samples
        * TRAIN_RATIO
    )

    val_size = (
        total_samples
        - train_size
    )

    generator = torch.Generator().manual_seed(
        42
    )

    train_dataset, val_dataset = (
        random_split(
            dataset,
            [
                train_size,
                val_size
            ],
            generator=generator
        )
    )

    print(
        "Training samples:",
        len(train_dataset)
    )

    print(
        "Validation samples:",
        len(val_dataset)
    )


    # ========================================================
    # VALIDATION LOADER
    # ========================================================

    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        collate_fn=collate_fn
    )


    # ========================================================
    # LOAD MODEL
    # ========================================================

    model = load_model()


    # ========================================================
    # VALIDATION LOSS
    # ========================================================

    print()
    print("=" * 70)

    print(
        "CALCULATING VALIDATION LOSS"
    )

    print("=" * 70)


    total_loss = 0.0

    loss_batches = 0


    with torch.no_grad():

        for index, (
            videos,
            poses,
            texts
        ) in enumerate(
            val_loader
        ):

            videos = videos.to(
                DEVICE
            )

            poses = poses.to(
                DEVICE
            )


            # ------------------------------------------------
            # TOKENIZE TARGET
            # ------------------------------------------------

            encoded = tokenizer(
                texts,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=MAX_LENGTH
            )

            labels = encoded.input_ids

            labels[
                labels == tokenizer.pad_token_id
            ] = -100

            labels = labels.to(
                DEVICE
            )


            # ------------------------------------------------
            # ENCODER
            # ------------------------------------------------

            encoder_outputs = model(
                videos,
                poses
            )


            # ------------------------------------------------
            # T5 LOSS
            # ------------------------------------------------

            decoder_output = (
                model.text_decoder(
                    encoder_outputs=encoder_outputs,
                    labels=labels
                )
            )

            loss = decoder_output.loss

            total_loss += loss.item()

            loss_batches += 1


            if (
                loss_batches % 20 == 0
            ):

                print(
                    f"Loss processed: "
                    f"{loss_batches}/"
                    f"{len(val_loader)}"
                )


    average_loss = (
        total_loss
        / loss_batches
    )


    # ========================================================
    # GENERATE PREDICTIONS
    # ========================================================

    print()
    print("=" * 70)

    print(
        "GENERATING VALIDATION PREDICTIONS"
    )

    print("=" * 70)


    correct = 0

    total = 0

    predictions = []


    with torch.no_grad():

        for index, (
            videos,
            poses,
            texts
        ) in enumerate(
            val_loader
        ):

            videos = videos.to(
                DEVICE
            )

            poses = poses.to(
                DEVICE
            )


            # ------------------------------------------------
            # ENCODER
            # ------------------------------------------------

            encoder_outputs = model(
                videos,
                poses
            )


            # ------------------------------------------------
            # GENERATION
            # ------------------------------------------------

            generated_ids = (
                model.text_decoder.generate(
                    encoder_outputs=encoder_outputs,
                    max_new_tokens=MAX_NEW_TOKENS,
                    num_beams=4,
                    early_stopping=True
                )
            )


            # ------------------------------------------------
            # DECODE
            # ------------------------------------------------

            predicted = tokenizer.decode(
                generated_ids[0],
                skip_special_tokens=True
            ).strip()


            actual = (
                texts[0]
                .strip()
            )


            # ------------------------------------------------
            # EXACT MATCH
            # ------------------------------------------------

            is_correct = (
                predicted.lower()
                == actual.lower()
            )


            if is_correct:

                correct += 1


            total += 1


            predictions.append(
                {
                    "id": index + 1,
                    "actual": actual,
                    "predicted": predicted,
                    "correct": is_correct
                }
            )


            # ------------------------------------------------
            # PRINT EACH RESULT
            # ------------------------------------------------

            status = (
                "CORRECT"
                if is_correct
                else "WRONG"
            )


            print(
                f"[{index + 1:03d}/"
                f"{len(val_loader):03d}] "
                f"{status}"
            )

            print(
                f"Actual:    {actual}"
            )

            print(
                f"Predicted: {predicted}"
            )

            print()


    # ========================================================
    # ACCURACY
    # ========================================================

    accuracy = (
        correct
        / total
    ) * 100


    # ========================================================
    # RESULTS
    # ========================================================

    print()
    print("=" * 70)

    print(
        "FINAL EVALUATION RESULTS"
    )

    print("=" * 70)

    print()
    print(
        f"Validation Loss: "
        f"{average_loss:.4f}"
    )

    print(
        f"Exact Match Accuracy: "
        f"{accuracy:.2f}%"
    )

    print(
        f"Correct: "
        f"{correct}/{total}"
    )

    print(
        f"Wrong: "
        f"{total - correct}/{total}"
    )


    # ========================================================
    # FIRST 20 SUMMARY
    # ========================================================

    print()
    print("=" * 70)

    print(
        "FIRST 20 PREDICTIONS"
    )

    print("=" * 70)


    for item in predictions[:20]:

        status = (
            "✓"
            if item["correct"]
            else "✗"
        )

        print(
            f"{item['id']:02d}. "
            f"{status} "
            f"Actual: {item['actual']} "
            f"| Predicted: {item['predicted']}"
        )


    # ========================================================
    # COMPLETE
    # ========================================================

    print()
    print("=" * 70)

    print(
        "FINE-TUNED MODEL EVALUATION COMPLETE"
    )

    print("=" * 70)


# ============================================================
# RUN
# ============================================================

if __name__ == "__main__":

    main()