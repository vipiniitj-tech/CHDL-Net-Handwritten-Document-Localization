import xml.etree.ElementTree as ET
from pathlib import Path
from PIL import Image, ImageDraw

# Dataset folders
XML_DIR = Path("dataset/xml")
IMAGE_DIR = Path("dataset/forms")
MASK_DIR = Path("dataset/word_masks")

MASK_DIR.mkdir(parents=True, exist_ok=True)

# Select five documents for validation
xml_files = sorted(XML_DIR.glob("*.xml"))[:5]

print("Documents selected:", len(xml_files))

# Store validation results
results = []

# Process each document
for xml_path in xml_files:

    document_id = xml_path.stem
    image_path = IMAGE_DIR / f"{document_id}.png"

    print("\nProcessing:", document_id)

    # Check whether image exists
    if not image_path.exists():
        print("ERROR: Image not found")
        continue

    # Load XML and image
    root = ET.parse(xml_path).getroot()
    image = Image.open(image_path).convert("L")

    image_width, image_height = image.size

    # Read XML dimensions
    xml_width = int(root.attrib["width"])
    xml_height = int(root.attrib["height"])

    # Check dimensions
    dimensions_match = (
        image_width == xml_width
        and image_height == xml_height
    )

    word_boxes = []
    invalid_boxes = 0

    # Extract word boxes
    for word in root.findall(".//word"):

        components = []

        for cmp in word.findall("cmp"):

            x = int(cmp.attrib["x"])
            y = int(cmp.attrib["y"])
            w = int(cmp.attrib["width"])
            h = int(cmp.attrib["height"])

            components.append((x, y, w, h))

        if not components:
            continue

        x_min = min(c[0] for c in components)
        y_min = min(c[1] for c in components)

        x_max = max(c[0] + c[2] for c in components)
        y_max = max(c[1] + c[3] for c in components)

        # Validate bounding box
        valid = (
            0 <= x_min < x_max <= image_width
            and 0 <= y_min < y_max <= image_height
        )

        if valid:
            word_boxes.append(
                (x_min, y_min, x_max, y_max)
            )
        else:
            invalid_boxes += 1

    # Generate mask
    mask = Image.new("L", image.size, 0)
    draw = ImageDraw.Draw(mask)

    for box in word_boxes:
        draw.rectangle(box, fill=255)

    # Save mask
    mask_path = MASK_DIR / f"{document_id}_word_mask.png"
    mask.save(mask_path)

    # Save document results
    results.append({
        "document": document_id,
        "dimensions_match": dimensions_match,
        "words": len(word_boxes),
        "invalid_boxes": invalid_boxes,
        "mask_saved": mask_path.exists()
    })

    print("Image dimensions:", image.size)
    print("XML dimensions:", (xml_width, xml_height))
    print("Dimensions match:", dimensions_match)
    print("Valid words:", len(word_boxes))
    print("Invalid boxes:", invalid_boxes)
    print("Mask saved:", mask_path.exists())


# Final summary
print("\n========== VALIDATION SUMMARY ==========")

for result in results:
    print(result)

print("\nSuccessfully processed:", len(results))