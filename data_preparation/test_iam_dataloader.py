
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from iam_dataset import IAMWordDataset


# --------------------------------------------------
# 1. PROJECT PATHS
# --------------------------------------------------

PROJECT_DIR = Path(__file__).resolve().parents[1]

SPLIT_DIR = PROJECT_DIR / "dataset" / "splits"


# --------------------------------------------------
# 2. CREATE DATASETS
# --------------------------------------------------

train_dataset = IAMWordDataset(
    csv_file=SPLIT_DIR / "train.csv",
    project_dir=PROJECT_DIR,
    image_size=512
)

val_dataset = IAMWordDataset(
    csv_file=SPLIT_DIR / "val.csv",
    project_dir=PROJECT_DIR,
    image_size=512
)

test_dataset = IAMWordDataset(
    csv_file=SPLIT_DIR / "test.csv",
    project_dir=PROJECT_DIR,
    image_size=512
)


# --------------------------------------------------
# 3. CREATE DATALOADERS
# --------------------------------------------------

BATCH_SIZE = 2

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=0,
    pin_memory=torch.cuda.is_available()
)

val_loader = DataLoader(
    val_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0,
    pin_memory=torch.cuda.is_available()
)

test_loader = DataLoader(
    test_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0,
    pin_memory=torch.cuda.is_available()
)


# --------------------------------------------------
# 4. VERIFY ONE TRAINING BATCH
# --------------------------------------------------

images, masks = next(iter(train_loader))

print("\n========== DATALOADER TEST ==========")

print("Image batch shape:", images.shape)
print("Mask batch shape:", masks.shape)

print("Image dtype:", images.dtype)
print("Mask dtype:", masks.dtype)

print("Image minimum:", images.min().item())
print("Image maximum:", images.max().item())

print("Mask unique values:", torch.unique(masks))

print(
    "Foreground word-region ratio:",
    masks.mean().item()
)

print("\n========== DATASET SIZES ==========")

print("Training samples:", len(train_dataset))
print("Validation samples:", len(val_dataset))
print("Testing samples:", len(test_dataset))

print("\nDataLoader test completed successfully.")
