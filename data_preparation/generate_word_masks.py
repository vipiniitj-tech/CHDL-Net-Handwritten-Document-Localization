import xml.etree.ElementTree as ET
from pathlib import Path
from PIL import Image, ImageDraw
# --------------------------------
#  LOAD IAM IMAGE AND XML
# --------------------------------

XML_PATH = Path("dataset/xml/a01-000u.xml")
IMAGE_PATH = Path("dataset/forms/a01-000u.png")

# Load XML annotation
tree = ET.parse(XML_PATH)
root = tree.getroot()

# Load original handwritten image
image = Image.open(IMAGE_PATH).convert("L")

# Get image dimensions
W, H = image.size

print("Document ID:", root.attrib["id"])
print("Image width:", W)
print("Image height:", H)
print("XML width:", root.attrib["width"])
print("XML height:", root.attrib["height"])
# --------------------------------
#  EXTRACT WORD BOXES
# --------------------------------

word_boxes = []

# Find all handwritten lines
for line in root.findall(".//line"):

    # Find all words inside the current line
    for word in line.findall("word"):

        # Store component bounding boxes
        components = []

        for cmp in word.findall("cmp"):

            x = int(cmp.attrib["x"])
            y = int(cmp.attrib["y"])
            width = int(cmp.attrib["width"])
            height = int(cmp.attrib["height"])

            components.append((x, y, width, height))

        # Skip words without component annotations
        if len(components) == 0:
            continue

        # Calculate complete word bounding box
        x_min = min(c[0] for c in components)
        y_min = min(c[1] for c in components)

        x_max = max(c[0] + c[2] for c in components)
        y_max = max(c[1] + c[3] for c in components)

        # Extract word transcription
        word_text = word.attrib.get("text", "")

        # Store word and its bounding box
        word_boxes.append({
            "text": word_text,
            "bbox": (x_min, y_min, x_max, y_max)
        })

print("\nTotal extracted words:", len(word_boxes))

print("\nFirst 10 word bounding boxes:")

for item in word_boxes[:10]:
    print(item)
# --------------------------------
#  GENERATE WORD MASK
# --------------------------------

# Create folder to store generated masks
MASK_DIR = Path("dataset/word_masks")
MASK_DIR.mkdir(parents=True, exist_ok=True)

# Create an empty black mask
mask = Image.new("L", image.size, 0)

# Prepare drawing object
draw = ImageDraw.Draw(mask)

# Draw every word bounding box in white
for item in word_boxes:

    x_min, y_min, x_max, y_max = item["bbox"]

    draw.rectangle(
        (x_min, y_min, x_max, y_max),
        fill=255
    )

# Generate output filename
document_id = root.attrib["id"]
mask_path = MASK_DIR / f"{document_id}_word_mask.png"

# Save the generated mask
mask.save(mask_path)

# Verify the generated mask
print("\n--- MASK GENERATION RESULTS ---")
print("Document ID:", document_id)
print("Total word boxes:", len(word_boxes))
print("Mask dimensions:", mask.size)
print("Mask pixel range:", mask.getextrema())
print("Mask saved at:", mask_path)
# --------------------------------
#  VISUALIZE AND VALIDATE
# --------------------------------

import matplotlib.pyplot as plt

# Create a copy of the original image
overlay = image.convert("RGB")

# Prepare drawing object for overlay
overlay_draw = ImageDraw.Draw(overlay)

# Draw bounding boxes on original image
for item in word_boxes:

    x_min, y_min, x_max, y_max = item["bbox"]

    overlay_draw.rectangle(
        (x_min, y_min, x_max, y_max),
        outline="red",
        width=3
    )

# Create a figure with three subplots
fig, axes = plt.subplots(1, 3, figsize=(18, 12))

# Display original document
axes[0].imshow(image, cmap="gray")
axes[0].set_title("Original Document")

# Display ground-truth mask
axes[1].imshow(mask, cmap="gray")
axes[1].set_title("Word Ground-Truth Mask")

# Display bounding-box overlay
axes[2].imshow(overlay)
axes[2].set_title("Word Bounding-Box Overlay")

# Remove axis markings
for ax in axes:
    ax.axis("off")

plt.tight_layout()

# Save visualization
VISUAL_DIR = Path("dataset/visualizations")
VISUAL_DIR.mkdir(parents=True, exist_ok=True)

visual_path = VISUAL_DIR / f"{document_id}_visualization.png"

plt.savefig(visual_path, dpi=200, bbox_inches="tight")

print("\nVisualization saved at:", visual_path)

plt.show()
