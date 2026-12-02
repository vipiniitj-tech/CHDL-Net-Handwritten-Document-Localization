
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from my_model import CHDLNet
from data_preparation.iam_dataset import IAMWordDataset


# --------------------------------------------------
# 1. PROJECT CONFIGURATION
# --------------------------------------------------

PROJECT_DIR = Path(__file__).resolve().parent

TRAIN_CSV = PROJECT_DIR / "dataset" / "splits" / "train.csv"

BATCH_SIZE = 1
LEARNING_RATE = 0.0001


# --------------------------------------------------
# 2. SELECT COMPUTING DEVICE
# --------------------------------------------------

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Using device:", device)

if device.type == "cuda":
    print("GPU:", torch.cuda.get_device_name(0))


# --------------------------------------------------
# 3. LOAD IAM TRAINING DATA
# --------------------------------------------------

train_dataset = IAMWordDataset(
    csv_file=TRAIN_CSV,
    project_dir=PROJECT_DIR,
    image_size=512
)

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=0,
    pin_memory=(device.type == "cuda")
)

# Load one batch for testing
images, masks = next(iter(train_loader))

images = images.to(device)
masks = masks.to(device)

print("\nImage shape:", images.shape)
print("Mask shape:", masks.shape)


# --------------------------------------------------
# 4. INITIALIZE CHDL-NET
# --------------------------------------------------

model = CHDLNet().to(device)

print("\nCHDL-Net initialized successfully.")


# --------------------------------------------------
# 5. DEFINE LOSS FUNCTIONS
# --------------------------------------------------

# Binary Cross Entropy loss
bce_loss_function = nn.BCEWithLogitsLoss()


# Dice loss function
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


# --------------------------------------------------
# 6. DEFINE OPTIMIZER
# --------------------------------------------------

optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=LEARNING_RATE,
    weight_decay=0.0001
)


# --------------------------------------------------
# 7. FORWARD PASS
# --------------------------------------------------

model.train()

optimizer.zero_grad()

logits = model(images)

print("\nModel output shape:", logits.shape)

# Check whether model output matches ground truth
assert logits.shape == masks.shape, (
    "Model output and ground-truth mask shapes do not match!"
)


# --------------------------------------------------
# 8. CALCULATE COMBINED LOSS
# --------------------------------------------------

bce = bce_loss_function(logits, masks)

dice = dice_loss_function(logits, masks)

total_loss = 0.5 * bce + 0.5 * dice

print("\nBCE Loss:", bce.item())
print("Dice Loss:", dice.item())
print("Combined Loss:", total_loss.item())


# --------------------------------------------------
# 9. BACKPROPAGATION
# --------------------------------------------------

total_loss.backward()

gradient_found = any(
    parameter.grad is not None
    for parameter in model.parameters()
    if parameter.requires_grad
)

print("\nGradient calculated:", gradient_found)

assert gradient_found, "No gradients were calculated!"


# --------------------------------------------------
# 10. OPTIMIZER UPDATE
# --------------------------------------------------

optimizer.step()

print("Optimizer update completed.")


# --------------------------------------------------
# 11. FINAL TEST RESULT
# --------------------------------------------------

print("\n================================")
print("CHDL-NET TRAINING PIPELINE TEST PASSED")
print("================================")
