
# ============================================
# GENERATE MASKS FOR COMPLETE IAM
# ============================================

import xml.etree.ElementTree as ET
from pathlib import Path
from PIL import Image, ImageDraw
import csv


# 1. Define dataset directories
XML_DIR = Path("dataset/xml")
IMAGE_DIR = Path("dataset/forms")
MASK_DIR = Path("dataset/word_masks")

MASK_DIR.mkdir(parents=True, exist_ok=True)


# 2. Find all XML files
xml_files = sorted(XML_DIR.glob("*.xml"))

print("Total XML files found:", len(xml_files))


# 3. Initialize statistics
total_documents = 0
successful_documents = 0
missing_images = 0
dimension_mismatches = 0
failed_documents = 0

total_valid_words = 0
total_invalid_boxes = 0

report = []


# 4. Process each XML file
for xml_path in xml_files:

    total_documents += 1

    document_id = xml_path.stem
    image_path = IMAGE_DIR / f"{document_id}.png"

    print(f"\nProcessing: {document_id}")

    if not image_path.exists():

        missing_images += 1

        report.append({
            "document": document_id,
            "status": "missing_image",
            "valid_words": 0,
            "invalid_boxes": 0
        })

        print("Image not found. Skipping.")
        continue

    try:

        # 5. Load XML and image
        root = ET.parse(xml_path).getroot()

        with Image.open(image_path) as img:
            image = img.convert("L")

        image_width, image_height = image.size

        # 6. Check image and XML dimensions
        xml_width = int(root.attrib["width"])
        xml_height = int(root.attrib["height"])

        if (
            image_width != xml_width
            or image_height != xml_height
        ):

            dimension_mismatches += 1

            report.append({
                "document": document_id,
                "status": "dimension_mismatch",
                "valid_words": 0,
                "invalid_boxes": 0
            })

            print("Dimension mismatch. Skipping.")
            continue

        # 7. Extract word bounding boxes
        word_boxes = []
        invalid_boxes = 0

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

        # 8. Skip documents without valid word boxes
        if len(word_boxes) == 0:

            total_invalid_boxes += invalid_boxes

            report.append({
                "document": document_id,
                "status": "no_valid_words",
                "valid_words": 0,
                "invalid_boxes": invalid_boxes
            })

            print("No valid word boxes. Skipping.")
            continue

        # 9. Create black mask
        mask = Image.new("L", image.size, 0)

        draw = ImageDraw.Draw(mask)

        # Draw all word boxes in white
        for box in word_boxes:
            draw.rectangle(box, fill=255)

        # 10. Save mask
        mask_path = MASK_DIR / f"{document_id}_word_mask.png"
        mask.save(mask_path)

        # 11. Update statistics
        successful_documents += 1
        total_valid_words += len(word_boxes)
        total_invalid_boxes += invalid_boxes

        report.append({
            "document": document_id,
            "status": "success",
            "valid_words": len(word_boxes),
            "invalid_boxes": invalid_boxes
        })

        print("Valid words:", len(word_boxes))
        print("Invalid boxes:", invalid_boxes)
        print("Mask saved:", mask_path.name)

    except Exception as error:

        failed_documents += 1

        report.append({
            "document": document_id,
            "status": f"error: {error}",
            "valid_words": 0,
            "invalid_boxes": 0
        })

        print("Processing error:", error)


# 12. Save CSV processing report
report_path = MASK_DIR / "iam_mask_generation_report.csv"

with open(report_path, "w", newline="", encoding="utf-8") as file:

    fieldnames = [
        "document",
        "status",
        "valid_words",
        "invalid_boxes"
    ]

    writer = csv.DictWriter(
        file,
        fieldnames=fieldnames
    )

    writer.writeheader()
    writer.writerows(report)


# 13. Print final summary
print("\n===================================")
print("       IAM MASK GENERATION REPORT")
print("===================================")

print("Total XML documents:", total_documents)
print("Successfully processed:", successful_documents)
print("Missing images:", missing_images)
print("Dimension mismatches:", dimension_mismatches)
print("Failed documents:", failed_documents)

print("Total valid word boxes:", total_valid_words)
print("Total invalid boxes:", total_invalid_boxes)

print("\nMasks directory:", MASK_DIR)
print("Processing report:", report_path)

print("\nLesson 7 processing completed.")
