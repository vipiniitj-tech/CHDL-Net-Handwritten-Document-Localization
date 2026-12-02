
from pathlib import Path
import csv

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from my_model_ablation_a2 import CHDLNetA2
from data_preparation.iam_dataset import IAMWordDataset


# ==================================================
# 1. CONFIGURATION
# ==================================================

PROJECT_DIR = Path(__file__).resolve().parent

TRAIN_CSV = PROJECT_DIR / "dataset" / "splits" / "train.csv"
VAL_CSV = PROJECT_DIR / "dataset" / "splits" / "val.csv"

# Separate directory: original checkpoints are protected
CHECKPOINT_DIR = PROJECT_DIR / "checkpoints" / "ablation_a2"
CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)

IMAGE_SIZE = 512
BATCH_SIZE = 1
NUM_EPOCHS = 10

LEARNING_RATE = 0.0001
WEIGHT_DECAY = 0.0001


# ==================================================
# 2. DEVICE CONFIGURATION
# ==================================================

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Using device:", device)

if device.type == "cuda":
    print("GPU:", torch.cuda.get_device_name(0))


# ==================================================
# 3. LOAD DATASETS
# ==================================================

train_dataset = IAMWordDataset(
    csv_file=TRAIN_CSV,
    project_dir=PROJECT_DIR,
    image_size=IMAGE_SIZE
)

val_dataset = IAMWordDataset(
    csv_file=VAL_CSV,
    project_dir=PROJECT_DIR,
    image_size=IMAGE_SIZE
)

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=0,
    pin_memory=(device.type == "cuda")
)

val_loader = DataLoader(
    val_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0,
    pin_memory=(device.type == "cuda")
)

print("\nTraining samples:", len(train_dataset))
print("Validation samples:", len(val_dataset))


# ==================================================
# 4. INITIALIZE A2 MODEL
# ==================================================

model = CHDLNetA2().to(device)

print("\nCHDL-Net A2 initialized successfully.")

total_params = sum(
    p.numel() for p in model.parameters()
)

print("Trainable model parameters:", total_params)


# ==================================================
# 5. LOSS FUNCTIONS
# ==================================================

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
# 6. METRIC FUNCTIONS
# ==================================================

def calculate_metrics(logits, targets):

    probabilities = torch.sigmoid(logits)

    predictions = (probabilities >= 0.5).float()

    intersection = (predictions * targets).sum()

    predicted_pixels = predictions.sum()
    target_pixels = targets.sum()

    return (
        intersection.item(),
        predicted_pixels.item(),
        target_pixels.item()
    )


def calculate_dice_iou(intersection, predicted, target):

    dice = (
        2.0 * intersection + 1.0
    ) / (
        predicted + target + 1.0
    )

    union = predicted + target - intersection

    iou = (
        intersection + 1.0
    ) / (
        union + 1.0
    )

    return dice, iou


# ==================================================
# 7. OPTIMIZER
# ==================================================

optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=LEARNING_RATE,
    weight_decay=WEIGHT_DECAY
)


# ==================================================
# 8. TRAINING FUNCTION
# ==================================================

def train_one_epoch(model, loader, optimizer):

    model.train()

    total_loss = 0.0
    total_intersection = 0.0
    total_predicted = 0.0
    total_target = 0.0

    for batch_index, (images, masks) in enumerate(loader):

        images = images.to(device)
        masks = masks.to(device)

        optimizer.zero_grad()

        logits = model(images)

        bce = bce_loss_function(logits, masks)
        dice = dice_loss_function(logits, masks)

        loss = 0.5 * bce + 0.5 * dice

        loss.backward()

        optimizer.step()

        total_loss += loss.item()

        with torch.no_grad():

            intersection, predicted, target = calculate_metrics(
                logits, masks
            )

            total_intersection += intersection
            total_predicted += predicted
            total_target += target

        if (batch_index + 1) % 100 == 0:

            print(
                f"  Training batch "
                f"{batch_index + 1}/{len(loader)} "
                f"| Loss: {loss.item():.4f}"
            )

    average_loss = total_loss / len(loader)

    dice_score, iou_score = calculate_dice_iou(
        total_intersection,
        total_predicted,
        total_target
    )

    return average_loss, dice_score, iou_score


# ==================================================
# 9. VALIDATION FUNCTION
# ==================================================

def validate_one_epoch(model, loader):

    model.eval()

    total_loss = 0.0
    total_intersection = 0.0
    total_predicted = 0.0
    total_target = 0.0

    with torch.no_grad():

        for images, masks in loader:

            images = images.to(device)
            masks = masks.to(device)

            logits = model(images)

            bce = bce_loss_function(logits, masks)
            dice = dice_loss_function(logits, masks)

            loss = 0.5 * bce + 0.5 * dice

            total_loss += loss.item()

            intersection, predicted, target = calculate_metrics(
                logits, masks
            )

            total_intersection += intersection
            total_predicted += predicted
            total_target += target

    average_loss = total_loss / len(loader)

    dice_score, iou_score = calculate_dice_iou(
        total_intersection,
        total_predicted,
        total_target
    )

    return average_loss, dice_score, iou_score


# ==================================================
# 10. TRAINING LOOP
# ==================================================

best_val_dice = -1.0

history_file = CHECKPOINT_DIR / "training_history.csv"

with open(history_file, "w", newline="") as file:

    writer = csv.writer(file)

    writer.writerow([
        "epoch",
        "train_loss",
        "train_dice",
        "train_iou",
        "val_loss",
        "val_dice",
        "val_iou"
    ])


for epoch in range(NUM_EPOCHS):

    print("\n" + "=" * 55)
    print(f"A1 EPOCH {epoch + 1}/{NUM_EPOCHS}")
    print("=" * 55)

    train_loss, train_dice, train_iou = train_one_epoch(
        model,
        train_loader,
        optimizer
    )

    val_loss, val_dice, val_iou = validate_one_epoch(
        model,
        val_loader
    )

    print("\nTRAINING RESULTS")
    print("Train Loss:", round(train_loss, 4))
    print("Train Dice:", round(train_dice, 4))
    print("Train IoU:", round(train_iou, 4))

    print("\nVALIDATION RESULTS")
    print("Validation Loss:", round(val_loss, 4))
    print("Validation Dice:", round(val_dice, 4))
    print("Validation IoU:", round(val_iou, 4))

    # Save metrics
    with open(history_file, "a", newline="") as file:

        writer = csv.writer(file)

        writer.writerow([
            epoch + 1,
            train_loss,
            train_dice,
            train_iou,
            val_loss,
            val_dice,
            val_iou
        ])

    # Save latest A1 checkpoint
    checkpoint = {
        "experiment": "A1_standard_bottleneck",
        "epoch": epoch + 1,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "train_loss": train_loss,
        "val_loss": val_loss,
        "val_dice": val_dice,
        "val_iou": val_iou
    }

    torch.save(
        checkpoint,
        CHECKPOINT_DIR / "last_ablation_a2.pth"
    )

    # Save best A1 model
    if val_dice > best_val_dice:

        best_val_dice = val_dice

        torch.save(
            checkpoint,
            CHECKPOINT_DIR / "best_ablation_a2.pth"
        )

        print("\nNew best A1 model saved!")

    print(
        "\nBest A1 validation Dice so far:",
        round(best_val_dice, 4)
    )


# ==================================================
# 11. TRAINING COMPLETED
# ==================================================

print("\n" + "=" * 55)
print("CHDL-NET A2 TRAINING COMPLETED")
print("=" * 55)

print("Best validation Dice:", round(best_val_dice, 4))

print("\nSaved files:")
print("Best model:", CHECKPOINT_DIR / "best_ablation_a2.pth")
print("Latest model:", CHECKPOINT_DIR / "last_ablation_a2.pth")
print("Training history:", history_file)
