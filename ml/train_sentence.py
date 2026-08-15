import sys
import gc
from pathlib import Path

import torch
from torch.utils.data import DataLoader, random_split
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

OUTPUT_DIR = (
    BASE_DIR
    / "trained"
)

BEST_MODEL = (
    OUTPUT_DIR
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

EPOCHS = 10

BATCH_SIZE = 1

LEARNING_RATE = 5e-5

TRAIN_RATIO = 0.80

MAX_LENGTH = 32

NUM_WORKERS = 0

USE_AMP = DEVICE.type == "cuda"

GRADIENT_ACCUMULATION_STEPS = 4

MAX_NEW_TOKENS = 20


# ============================================================
# CUDA MEMORY SETTINGS
# ============================================================

if DEVICE.type == "cuda":

    torch.backends.cuda.matmul.allow_tf32 = True

    torch.backends.cudnn.allow_tf32 = True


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
# TOKENIZE
# ============================================================

def tokenize_texts(
    tokenizer,
    texts
):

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

    return labels


# ============================================================
# FREEZE / UNFREEZE
# ============================================================

def configure_trainable_parameters(model):

    # --------------------------------------------------------
    # FREEZE EVERYTHING
    # --------------------------------------------------------

    for parameter in model.parameters():

        parameter.requires_grad = False


    # --------------------------------------------------------
    # TRAIN POSE ENCODER
    # --------------------------------------------------------

    for parameter in model.pose_encoder.parameters():

        parameter.requires_grad = True


    # --------------------------------------------------------
    # TRAIN FUSION
    # --------------------------------------------------------

    for parameter in model.fusion.parameters():

        parameter.requires_grad = True


    # --------------------------------------------------------
    # TRAIN DIMENSION MAPPER
    # --------------------------------------------------------

    for parameter in model.dim_mapper.parameters():

        parameter.requires_grad = True


    # --------------------------------------------------------
    # KEEP VIDEO ENCODER FROZEN
    # --------------------------------------------------------

    for parameter in model.video_encoder.parameters():

        parameter.requires_grad = False


    # --------------------------------------------------------
    # KEEP T5 FROZEN
    # --------------------------------------------------------

    for parameter in model.text_decoder.parameters():

        parameter.requires_grad = False


    # --------------------------------------------------------
    # COUNT PARAMETERS
    # --------------------------------------------------------

    total_parameters = 0

    trainable_parameters = 0

    for parameter in model.parameters():

        count = parameter.numel()

        total_parameters += count

        if parameter.requires_grad:

            trainable_parameters += count


    print()
    print("=" * 70)
    print("TRAINABLE PARAMETERS")
    print("=" * 70)

    print(
        f"Total parameters:     "
        f"{total_parameters:,}"
    )

    print(
        f"Trainable parameters: "
        f"{trainable_parameters:,}"
    )

    print(
        f"Frozen parameters:    "
        f"{total_parameters - trainable_parameters:,}"
    )

    print("=" * 70)


# ============================================================
# LOAD MODEL
# ============================================================

def load_model():

    print()
    print("=" * 70)
    print("LOADING SENTENCE MODEL")
    print("=" * 70)

    if not CHECKPOINT.exists():

        raise FileNotFoundError(
            f"Pretrained checkpoint not found:\n"
            f"{CHECKPOINT}"
        )

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    # --------------------------------------------------------
    # CREATE MODEL
    # --------------------------------------------------------

    model = SentenceModel()

    # --------------------------------------------------------
    # LOAD ORIGINAL CHECKPOINT
    # --------------------------------------------------------

    print()
    print(
        "Loading pretrained checkpoint..."
    )

    checkpoint = torch.load(
        CHECKPOINT,
        map_location="cpu"
    )

    missing, unexpected = (
        model.load_state_dict(
            checkpoint,
            strict=False
        )
    )

    print(
        "Checkpoint missing keys:",
        len(missing)
    )

    print(
        "Checkpoint unexpected keys:",
        len(unexpected)
    )

    if missing or unexpected:

        raise RuntimeError(
            "Checkpoint/model mismatch."
        )

    # --------------------------------------------------------
    # MOVE MODEL TO GPU
    # --------------------------------------------------------

    model.to(
        DEVICE
    )

    # --------------------------------------------------------
    # MEMORY OPTIMIZATION
    # --------------------------------------------------------

    model.text_decoder.config.use_cache = False

    # Gradient checkpointing saves activation memory.
    # It is useful because the RTX 2050 has only 4 GB VRAM.

    try:

        model.text_decoder.gradient_checkpointing_enable()

        print(
            "T5 gradient checkpointing: ENABLED"
        )

    except Exception as e:

        print(
            "T5 gradient checkpointing could not be enabled:"
        )

        print(e)

    # --------------------------------------------------------
    # TRAINABLE CONFIGURATION
    # --------------------------------------------------------

    configure_trainable_parameters(
        model
    )

    return model


# ============================================================
# TRAINING SANITY TEST
# ============================================================

def sanity_test(
    model,
    tokenizer,
    dataset,
    train_dataset
):

    print()
    print("=" * 70)
    print("TRAINING SAMPLE SANITY CHECK")
    print("=" * 70)

    model.eval()

    correct = 0

    total = min(
        5,
        len(train_dataset)
    )

    with torch.no_grad():

        for i in range(total):

            item = train_dataset[i]

            video = item["video"].unsqueeze(
                0
            ).to(
                DEVICE
            )

            pose = item["pose"].unsqueeze(
                0
            ).to(
                DEVICE
            )

            encoder_outputs = model(
                video,
                pose
            )

            generated_ids = (
                model.text_decoder.generate(
                    encoder_outputs=encoder_outputs,
                    max_new_tokens=MAX_NEW_TOKENS,
                    num_beams=1,
                    do_sample=False
                )
            )

            predicted = tokenizer.decode(
                generated_ids[0],
                skip_special_tokens=True
            ).strip()

            actual = item["text"].strip()

            if (
                predicted.lower()
                == actual.lower()
            ):

                correct += 1

                status = "✓"

            else:

                status = "✗"

            print()
            print(
                f"{i + 1:02d}. {status}"
            )

            print(
                "Actual:   ",
                actual
            )

            print(
                "Predicted:",
                predicted
            )

            del video
            del pose
            del encoder_outputs
            del generated_ids

            if DEVICE.type == "cuda":

                torch.cuda.empty_cache()

    accuracy = (
        correct / total * 100
        if total > 0
        else 0
    )

    print()
    print(
        f"Training sample accuracy: "
        f"{accuracy:.2f}%"
    )

    print("=" * 70)

    model.train()

    if DEVICE.type == "cuda":

        torch.cuda.empty_cache()

    gc.collect()


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 70)
    print("SIGN AI - MEMORY SAFE SENTENCE TRAINING")
    print("=" * 70)

    print()

    print(
        "Device:",
        DEVICE
    )

    if DEVICE.type == "cuda":

        print(
            "GPU:",
            torch.cuda.get_device_name(0)
        )

        print(
            "GPU memory:",
            round(
                torch.cuda.get_device_properties(
                    0
                ).total_memory
                / (1024 ** 3),
                2
            ),
            "GB"
        )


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
        "Loading dataset..."
    )

    dataset = ISLDataset()

    total_samples = len(
        dataset
    )

    if total_samples == 0:

        raise RuntimeError(
            "No dataset samples found."
        )

    train_size = int(
        total_samples
        * TRAIN_RATIO
    )

    val_size = (
        total_samples
        - train_size
    )

    generator = (
        torch.Generator()
        .manual_seed(42)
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

    print()
    print(
        "Total samples:",
        total_samples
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
    # DATALOADERS
    # ========================================================

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=NUM_WORKERS,
        collate_fn=collate_fn,
        pin_memory=False
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        collate_fn=collate_fn,
        pin_memory=False
    )


    # ========================================================
    # MODEL
    # ========================================================

    model = load_model()


    # ========================================================
    # SANITY TEST
    # ========================================================

    sanity_test(
        model,
        tokenizer,
        dataset,
        train_dataset
    )


    # ========================================================
    # OPTIMIZER
    # ========================================================

    trainable_parameters = [
        parameter
        for parameter in model.parameters()
        if parameter.requires_grad
    ]

    if len(trainable_parameters) == 0:

        raise RuntimeError(
            "No trainable parameters found."
        )

    optimizer = torch.optim.AdamW(
        trainable_parameters,
        lr=LEARNING_RATE,
        weight_decay=0.01
    )


    # ========================================================
    # AMP
    # ========================================================

    scaler = torch.amp.GradScaler(
        "cuda",
        enabled=USE_AMP
    )


    # ========================================================
    # BEST LOSS
    # ========================================================

    best_val_loss = float(
        "inf"
    )


    # ========================================================
    # TRAINING
    # ========================================================

    for epoch in range(
        1,
        EPOCHS + 1
    ):

        print()
        print("=" * 70)

        print(
            f"EPOCH {epoch}/{EPOCHS}"
        )

        print("=" * 70)

        model.train()

        optimizer.zero_grad(
            set_to_none=True
        )

        train_loss = 0.0

        optimizer_steps = 0


        # ====================================================
        # TRAIN
        # ====================================================

        for step, batch in enumerate(
            train_loader,
            start=1
        ):

            videos, poses, texts = batch

            videos = videos.to(
                DEVICE,
                non_blocking=True
            )

            poses = poses.to(
                DEVICE,
                non_blocking=True
            )

            labels = tokenize_texts(
                tokenizer,
                texts
            )

            labels = labels.to(
                DEVICE,
                non_blocking=True
            )


            # ------------------------------------------------
            # FORWARD
            # ------------------------------------------------

            with torch.amp.autocast(
                device_type="cuda",
                dtype=torch.float16,
                enabled=USE_AMP
            ):

                encoder_outputs = model(
                    videos,
                    poses
                )

                decoder_output = (
                    model.text_decoder(
                        encoder_outputs=encoder_outputs,
                        labels=labels,
                        use_cache=False
                    )
                )

                loss = decoder_output.loss


                scaled_loss = (
                    loss
                    / GRADIENT_ACCUMULATION_STEPS
                )


            # ------------------------------------------------
            # CHECK LOSS
            # ------------------------------------------------

            if not torch.isfinite(loss):

                raise RuntimeError(
                    f"Invalid loss at step "
                    f"{step}: {loss.item()}"
                )


            # ------------------------------------------------
            # BACKWARD
            # ------------------------------------------------

            scaler.scale(
                scaled_loss
            ).backward()


            train_loss += loss.item()


            # ------------------------------------------------
            # OPTIMIZER STEP
            # ------------------------------------------------

            if (
                step % GRADIENT_ACCUMULATION_STEPS == 0
                or step == len(train_loader)
            ):

                scaler.unscale_(
                    optimizer
                )

                torch.nn.utils.clip_grad_norm_(
                    trainable_parameters,
                    max_norm=1.0
                )

                scaler.step(
                    optimizer
                )

                scaler.update()

                optimizer.zero_grad(
                    set_to_none=True
                )

                optimizer_steps += 1


            # ------------------------------------------------
            # DELETE BATCH REFERENCES
            # ------------------------------------------------

            del videos
            del poses
            del labels
            del encoder_outputs
            del decoder_output
            del loss
            del scaled_loss


            # ------------------------------------------------
            # PROGRESS
            # ------------------------------------------------

            if (
                step % 10 == 0
                or step == len(train_loader)
            ):

                average = (
                    train_loss
                    / step
                )

                print(
                    f"Step "
                    f"{step:03d}/"
                    f"{len(train_loader):03d} "
                    f"| Loss: "
                    f"{average:.4f}"
                )


            # ------------------------------------------------
            # MEMORY CLEANUP
            # ------------------------------------------------

            if (
                step % 25 == 0
                and DEVICE.type == "cuda"
            ):

                torch.cuda.empty_cache()


        train_loss /= len(
            train_loader
        )


        # ====================================================
        # VALIDATION
        # ====================================================

        model.eval()

        val_loss = 0.0

        print()
        print(
            "Running validation..."
        )

        with torch.no_grad():

            for step, batch in enumerate(
                val_loader,
                start=1
            ):

                videos, poses, texts = batch

                videos = videos.to(
                    DEVICE,
                    non_blocking=True
                )

                poses = poses.to(
                    DEVICE,
                    non_blocking=True
                )

                labels = tokenize_texts(
                    tokenizer,
                    texts
                ).to(
                    DEVICE,
                    non_blocking=True
                )


                with torch.amp.autocast(
                    device_type="cuda",
                    dtype=torch.float16,
                    enabled=USE_AMP
                ):

                    encoder_outputs = model(
                        videos,
                        poses
                    )

                    decoder_output = (
                        model.text_decoder(
                            encoder_outputs=encoder_outputs,
                            labels=labels,
                            use_cache=False
                        )
                    )

                    loss = decoder_output.loss


                val_loss += loss.item()


                del videos
                del poses
                del labels
                del encoder_outputs
                del decoder_output
                del loss


                if (
                    step % 20 == 0
                    or step == len(val_loader)
                ):

                    print(
                        f"Validation: "
                        f"{step:03d}/"
                        f"{len(val_loader):03d}"
                    )


        val_loss /= len(
            val_loader
        )


        # ====================================================
        # EPOCH RESULT
        # ====================================================

        print()
        print("=" * 70)

        print(
            f"EPOCH {epoch} RESULT"
        )

        print(
            f"Train Loss: {train_loss:.4f}"
        )

        print(
            f"Val Loss:   {val_loss:.4f}"
        )

        print("=" * 70)


        # ====================================================
        # SAVE BEST MODEL
        # ====================================================

        if val_loss < best_val_loss:

            best_val_loss = val_loss

            trainable_state = {
                name: parameter.detach().cpu()
                for name, parameter
                in model.named_parameters()
                if parameter.requires_grad
            }

            torch.save(
                trainable_state,
                BEST_MODEL
            )

            print()
            print(
                "NEW BEST TRAINABLE WEIGHTS SAVED"
            )

            print(
                "Path:"
            )

            print(
                BEST_MODEL
            )

            print(
                "Saved parameters:",
                len(trainable_state)
            )


        # ====================================================
        # GPU MEMORY
        # ====================================================

        if DEVICE.type == "cuda":

            allocated = (
                torch.cuda.memory_allocated()
                / (1024 ** 3)
            )

            reserved = (
                torch.cuda.memory_reserved()
                / (1024 ** 3)
            )

            print()
            print(
                f"GPU memory allocated: "
                f"{allocated:.2f} GB"
            )

            print(
                f"GPU memory reserved:   "
                f"{reserved:.2f} GB"
            )

            torch.cuda.empty_cache()

        gc.collect()


    # ========================================================
    # COMPLETE
    # ========================================================

    print()
    print("=" * 70)

    print(
        "TRAINING COMPLETE"
    )

    print("=" * 70)

    print(
        "Best validation loss:",
        f"{best_val_loss:.4f}"
    )

    print()
    print(
        "Best model:"
    )

    print(
        BEST_MODEL
    )


# ============================================================
# ENTRY POINT
# ============================================================

if __name__ == "__main__":

    main()