
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from torch.utils.data import DataLoader

from iam_dataset import IAMWordDataset


# --------------------------------------------------
# 1. PROJECT PATHS
# --------------------------------------------------

PROJECT_DIR = Path(__file__).resolve().parents[1]

TRAIN_CSV = PROJECT_DIR / "dataset" / "splits" / "train.csv"


# --------------------------------------------------
# 2. LOAD DATASET
# --------------------------------------------------

dataset = IAMWordDataset(
    csv_file=TRAIN_CSV,
    project_dir=PROJECT_DIR,
    image_size=512
)

loader = DataLoader(
    dataset,
    batch_size=4,
    shuffle=False,
    num_workers=0
)


# --------------------------------------------------
# 3. GET ONE BATCH
# --------------------------------------------------

images, masks = next(iter(loader))


# --------------------------------------------------
# 4. CONVERT TENSORS TO NUMPY
# --------------------------------------------------

images = images.squeeze(1).numpy()
masks = masks.squeeze(1).numpy()


# --------------------------------------------------
# 5. VISUALIZE IMAGE, MASK AND OVERLAY
# --------------------------------------------------

number_of_samples = len(images)

fig, axes = plt.subplots(
    number_of_samples,
    3,
    figsize=(15, 5 * number_of_samples)
)

if number_of_samples == 1:
    axes = np.expand_dims(axes, axis=0)

for i in range(number_of_samples):

    image = images[i]
    mask = masks[i]

    # Hide background pixels in the overlay.
    overlay_mask = np.ma.masked_where(
        mask == 0,
        mask
    )

    # Original document.
    axes[i, 0].imshow(
        image,
        cmap="gray",
        vmin=0,
        vmax=1
    )

    axes[i, 0].set_title(
        f"Document Image {i + 1}"
    )

    # Ground-truth word mask.
    axes[i, 1].imshow(
        mask,
        cmap="gray",
        vmin=0,
        vmax=1
    )

    axes[i, 1].set_title(
        f"Ground-truth Mask {i + 1}"
    )

    # Overlay.
    axes[i, 2].imshow(
        image,
        cmap="gray",
        vmin=0,
        vmax=1
    )

    axes[i, 2].imshow(
        overlay_mask,
        cmap="Reds",
        alpha=0.45,
        vmin=0,
        vmax=1
    )

    axes[i, 2].set_title(
        f"Word Mask Overlay {i + 1}"
    )

    for j in range(3):
        axes[i, j].axis("off")


plt.tight_layout()

# Save the visualization.
OUTPUT_DIR = PROJECT_DIR / "dataset" / "visualizations"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_PATH = OUTPUT_DIR / "dataloader_visualization.png"

plt.savefig(
    OUTPUT_PATH,
    dpi=150,
    bbox_inches="tight"
)

print("Visualization saved to:")
print(OUTPUT_PATH)

plt.show()
