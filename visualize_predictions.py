# ==========================================
# 1. IMPORTS
# ==========================================

from pathlib import Path

import torch
import matplotlib.pyplot as plt

from my_model import CHDLNet
from data_preparation.iam_dataset import IAMWordDataset


# ==========================================
# 2. PROJECT CONFIGURATION
# ==========================================

PROJECT_DIR = Path(__file__).resolve().parent

TEST_CSV = PROJECT_DIR / "dataset" / "splits" / "test.csv"

CHECKPOINT_PATH = PROJECT_DIR / "checkpoints" / "best_chdlnet.pth"

OUTPUT_DIR = PROJECT_DIR / "evaluation_results" / "visualizations"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

IMAGE_SIZE = 512
THRESHOLD = 0.5


# ==========================================
# 3. DEVICE CONFIGURATION
# ==========================================

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print("Using device:", device)

if device.type == "cuda":
    print("GPU:", torch.cuda.get_device_name(0))


# ==========================================
# 4. LOAD TEST DATASET
# ==========================================

test_dataset = IAMWordDataset(
    csv_file=TEST_CSV,
    project_dir=PROJECT_DIR,
    image_size=IMAGE_SIZE
)

print("Test documents:", len(test_dataset))


# ==========================================
# 5. LOAD TRAINED CHDL-NET
# ==========================================

model = CHDLNet().to(device)

checkpoint = torch.load(
    CHECKPOINT_PATH,
    map_location=device
)

model.load_state_dict(
    checkpoint["model_state_dict"],
    strict=True
)

model.eval()

print("CHDL-Net checkpoint loaded successfully.")
print("Checkpoint epoch:", checkpoint["epoch"])
# ==========================================
# 6. GENERATE VISUALIZATIONS FOR 10 DOCUMENTS
# ==========================================

num_samples = min(10, len(test_dataset))

print(f"\nGenerating visualizations for {num_samples} documents...")

for index in range(num_samples):

    # Load one test document
    image, ground_truth = test_dataset[index]

    # Add batch dimension and move to GPU/CPU
    image_batch = image.unsqueeze(0).to(device)

    # Generate prediction
    with torch.inference_mode():
        logits = model(image_batch)
        probabilities = torch.sigmoid(logits)
        prediction = (probabilities >= THRESHOLD).float()

    # Convert tensors into NumPy arrays
    original_image = image[0].cpu().numpy()
    ground_truth_mask = ground_truth[0].cpu().numpy()
    predicted_mask = prediction[0, 0].cpu().numpy()

    # Create four-panel comparison
    fig, axes = plt.subplots(1, 4, figsize=(20, 6))

    axes[0].imshow(original_image, cmap="gray")
    axes[0].set_title("Original Document")

    axes[1].imshow(ground_truth_mask, cmap="gray")
    axes[1].set_title("Ground Truth")

    axes[2].imshow(predicted_mask, cmap="gray")
    axes[2].set_title("CHDL-Net Prediction")

    axes[3].imshow(ground_truth_mask, cmap="Blues", alpha=0.5)
    axes[3].imshow(predicted_mask, cmap="Reds", alpha=0.5)
    axes[3].set_title("Ground Truth vs Prediction")

    for ax in axes:
        ax.axis("off")

    plt.tight_layout()

    # Save each document separately
    output_path = OUTPUT_DIR / f"prediction_{index + 1:03d}.png"

    plt.savefig(
        output_path,
        dpi=200,
        bbox_inches="tight"
    )

    plt.close()

    print(f"Saved {index + 1}/{num_samples}: {output_path.name}")


print("\nAll visualizations generated successfully.")
