import torch
from pathlib import Path

# ============================================================
# PATHS
# ============================================================

BASE_DIR = Path(__file__).resolve().parent

PRETRAINED = BASE_DIR / "pretrained" / "model_best.pth"

V2 = BASE_DIR / "trained" / "sentence_model_finetuned_v2_best.pth"

OUTPUT = BASE_DIR / "trained" / "sentence_model_final.pth"


# ============================================================
# LOAD
# ============================================================

print("=" * 60)
print("SIGN AI - CHECKPOINT MERGE")
print("=" * 60)

print()
print("Loading pretrained checkpoint...")

pretrained = torch.load(
    PRETRAINED,
    map_location="cpu"
)

print(
    "Pretrained keys:",
    len(pretrained)
)


print()
print("Loading V2 fine-tuned checkpoint...")

v2 = torch.load(
    V2,
    map_location="cpu"
)

print(
    "V2 keys:",
    len(v2)
)


# ============================================================
# VERIFY
# ============================================================

pretrained_keys = set(pretrained.keys())
v2_keys = set(v2.keys())

common = pretrained_keys & v2_keys
v2_only = v2_keys - pretrained_keys


print()
print("Common keys:", len(common))
print("V2-only keys:", len(v2_only))


if len(v2_only) != 0:

    raise RuntimeError(
        "V2 contains keys that do not exist "
        "in the pretrained checkpoint."
    )


# ============================================================
# MERGE
# ============================================================

print()
print("Merging V2 weights into pretrained checkpoint...")

final_checkpoint = pretrained.copy()

for key in v2:

    final_checkpoint[key] = v2[key]


# ============================================================
# VERIFY FINAL
# ============================================================

print()
print("Final keys:", len(final_checkpoint))

if len(final_checkpoint) != len(pretrained):

    raise RuntimeError(
        "Final checkpoint key count is incorrect."
    )


# ============================================================
# SAVE
# ============================================================

print()
print("Saving final checkpoint...")

torch.save(
    final_checkpoint,
    OUTPUT
)

print()
print("=" * 60)
print("MERGE COMPLETE")
print("=" * 60)

print()
print("Saved to:")
print(OUTPUT)

print()
print("Final checkpoint keys:", len(final_checkpoint))