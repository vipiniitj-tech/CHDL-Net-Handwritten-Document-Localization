

# ==================================================
# 1. IMPORT LIBRARIES
# ==================================================

from pathlib import Path

import torch
from torch.utils.data import DataLoader

from my_model_ablation_a1 import CHDLNetA1
from data_preparation.iam_dataset import IAMWordDataset


# ==================================================
# 2. CONFIGURATION
# ==================================================

PROJECT_DIR = Path(__file__).resolve().parent

TEST_CSV = PROJECT_DIR / "dataset" / "splits" / "test.csv"

CHECKPOINT_PATH = (
    PROJECT_DIR / "checkpoints" / "ablation_a1" / "best_ablation_a1.pth"
)

RESULTS_DIR = PROJECT_DIR / "evaluation_results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

IMAGE_SIZE = 512
BATCH_SIZE = 1

THRESHOLD = 0.5


# ==================================================
# 3. DEVICE CONFIGURATION
# ==================================================

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Using device:", device)

if device.type == "cuda":
    print("GPU:", torch.cuda.get_device_name(0))


# ==================================================
# 4. LOAD TEST DATASET
# ==================================================

test_dataset = IAMWordDataset(
    csv_file=TEST_CSV,
    project_dir=PROJECT_DIR,
    image_size=IMAGE_SIZE
)

test_loader = DataLoader(
    test_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0,
    pin_memory=(device.type == "cuda")
)

print("\nTest samples:", len(test_dataset))


# ==================================================
# 5. LOAD TRAINED CHDL-NET
# ==================================================

model = CHDLNetA1().to(device)

checkpoint = torch.load(
    CHECKPOINT_PATH,
    map_location=device
)

model.load_state_dict(
    checkpoint["model_state_dict"],
    strict=True
)

model.eval()

print("\nCHDL-Net checkpoint loaded successfully.")

print("Checkpoint epoch:", checkpoint["epoch"])
print("Validation Dice:", checkpoint["val_dice"])
print("Validation IoU:", checkpoint["val_iou"])
# ==================================================
# 6. DEFINE LOSS FUNCTIONS
# ==================================================

import torch.nn as nn
import csv

bce_loss_function = nn.BCEWithLogitsLoss()


def dice_loss_function(logits, targets):

    probabilities = torch.sigmoid(logits)

    probabilities = probabilities.flatten(start_dim=1)
    targets = targets.flatten(start_dim=1)

    intersection = (probabilities * targets).sum(dim=1)

    denominator = (
        probabilities.sum(dim=1)
        + targets.sum(dim=1)
    )

    dice_score = (
        2.0 * intersection + 1.0
    ) / (denominator + 1.0)

    return 1.0 - dice_score.mean()


# ==================================================
# 7. TEST EVALUATION
# ==================================================

total_loss = 0.0

total_intersection = 0.0
total_predicted = 0.0
total_target = 0.0

print("\nStarting CHDL-Net test evaluation...")
print("=" * 55)

with torch.inference_mode():

    for batch_index, (images, masks) in enumerate(test_loader):

        # Move data to selected device
        images = images.to(device)
        masks = masks.to(device)

        # Generate model predictions
        logits = model(images)

        # Verify output and mask dimensions
        if logits.shape != masks.shape:
            raise ValueError(
                f"Shape mismatch: logits={logits.shape}, "
                f"masks={masks.shape}"
            )

        # Calculate combined BCE + Dice loss
        bce = bce_loss_function(logits, masks)
        dice = dice_loss_function(logits, masks)

        loss = 0.5 * bce + 0.5 * dice

        total_loss += loss.item()

        # Convert logits into binary predictions
        probabilities = torch.sigmoid(logits)

        predictions = (
            probabilities >= THRESHOLD
        ).float()

        # Calculate pixel-level statistics
        intersection = (predictions * masks).sum()

        predicted_pixels = predictions.sum()
        target_pixels = masks.sum()

        total_intersection += intersection.item()
        total_predicted += predicted_pixels.item()
        total_target += target_pixels.item()

        # Progress display
        if (batch_index + 1) % 20 == 0:

            print(
                f"Evaluated {batch_index + 1}/"
                f"{len(test_loader)} documents"
            )


# ==================================================
# 8. CALCULATE FINAL TEST METRICS
# ==================================================

average_test_loss = total_loss / len(test_loader)

test_dice = (
    2.0 * total_intersection + 1.0
) / (
    total_predicted + total_target + 1.0
)

union = (
    total_predicted
    + total_target
    - total_intersection
)

test_iou = (
    total_intersection + 1.0
) / (
    union + 1.0
)


# ==================================================
# 9. DISPLAY RESULTS
# ==================================================

print("\n" + "=" * 55)
print("CHDL-NET TEST EVALUATION RESULTS")
print("=" * 55)

print(f"Test documents: {len(test_dataset)}")
print(f"Test Loss:      {average_test_loss:.6f}")
print(f"Test Dice:      {test_dice:.6f}")
print(f"Test IoU:       {test_iou:.6f}")

print("=" * 55)


# ==================================================
# 10. SAVE TEST RESULTS
# ==================================================

results_file = RESULTS_DIR / "test_metrics_a1.csv"

with open(results_file, "w", newline="") as file:

    writer = csv.writer(file)

    writer.writerow([
        "checkpoint",
        "epoch",
        "test_documents",
        "threshold",
        "test_loss",
        "test_dice",
        "test_iou"
    ])

    writer.writerow([
        "best_ablation_a1.pth",
        checkpoint["epoch"],
        len(test_dataset),
        THRESHOLD,
        average_test_loss,
        test_dice,
        test_iou
    ])

print("\nTest metrics saved to:", results_file)
print("\nTEST EVALUATION COMPLETED")
