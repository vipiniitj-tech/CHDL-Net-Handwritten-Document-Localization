
import csv
import random
import xml.etree.ElementTree as ET
from pathlib import Path

# --------------------------------------------------
# 1. PROJECT PATHS
# --------------------------------------------------

PROJECT_DIR = Path(__file__).resolve().parents[1]

XML_DIR = PROJECT_DIR / "dataset" / "xml"
IMAGE_DIR = PROJECT_DIR / "dataset" / "forms"
MASK_DIR = PROJECT_DIR / "dataset" / "word_masks"

REPORT_PATH = MASK_DIR / "iam_mask_generation_report.csv"

SPLIT_DIR = PROJECT_DIR / "dataset" / "splits"
SPLIT_DIR.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------
# 2. SPLIT CONFIGURATION
# --------------------------------------------------

SEED = 42

TRAIN_RATIO = 0.80
VAL_RATIO = 0.10
TEST_RATIO = 0.10

random_generator = random.Random(SEED)


# --------------------------------------------------
# 3. LOAD SUCCESSFULLY PROCESSED DOCUMENTS
# --------------------------------------------------

records = []

with open(REPORT_PATH, "r", newline="", encoding="utf-8") as file:

    reader = csv.DictReader(file)

    for row in reader:

        if row["status"] != "success":
            continue

        document_id = row["document"]

        xml_path = XML_DIR / f"{document_id}.xml"
        image_path = IMAGE_DIR / f"{document_id}.png"
        mask_path = MASK_DIR / f"{document_id}_word_mask.png"

        # Verify all three files exist.
        if not xml_path.exists():
            raise FileNotFoundError(xml_path)

        if not image_path.exists():
            raise FileNotFoundError(image_path)

        if not mask_path.exists():
            raise FileNotFoundError(mask_path)

        # Read writer ID from IAM XML.
        root = ET.parse(xml_path).getroot()

        writer_id = root.attrib.get("writer-id")

        if not writer_id:
            raise ValueError(
                f"Writer ID missing in {document_id}"
            )

        records.append({
            "document": document_id,
            "writer_id": writer_id,
            "image_path": image_path.relative_to(
                PROJECT_DIR
            ).as_posix(),
            "mask_path": mask_path.relative_to(
                PROJECT_DIR
            ).as_posix(),
            "valid_words": int(row["valid_words"])
        })


# --------------------------------------------------
# 4. GROUP DOCUMENTS BY WRITER
# --------------------------------------------------

writer_ids = sorted({
    record["writer_id"] for record in records
})

print("Total documents:", len(records))
print("Total unique writers:", len(writer_ids))

if len(writer_ids) < 3:
    raise ValueError("Not enough writers for three splits.")

# Shuffle writers, not individual documents.
random_generator.shuffle(writer_ids)


# --------------------------------------------------
# 5. ASSIGN WRITERS TO TRAIN / VAL / TEST
# --------------------------------------------------

number_of_writers = len(writer_ids)

train_end = int(number_of_writers * TRAIN_RATIO)
val_end = train_end + int(number_of_writers * VAL_RATIO)

train_writers = set(writer_ids[:train_end])
val_writers = set(writer_ids[train_end:val_end])
test_writers = set(writer_ids[val_end:])

print("\nWriter allocation:")
print("Training writers:", len(train_writers))
print("Validation writers:", len(val_writers))
print("Testing writers:", len(test_writers))


# --------------------------------------------------
# 6. ASSIGN EACH DOCUMENT TO ITS WRITER'S SPLIT
# --------------------------------------------------

for record in records:

    writer_id = record["writer_id"]

    if writer_id in train_writers:
        record["split"] = "train"

    elif writer_id in val_writers:
        record["split"] = "val"

    else:
        record["split"] = "test"


# --------------------------------------------------
# 7. SAVE CSV FILES
# --------------------------------------------------

fieldnames = [
    "document",
    "writer_id",
    "image_path",
    "mask_path",
    "valid_words"
]

# Save individual split files.
for split_name in ["train", "val", "test"]:

    split_records = [
        record for record in records
        if record["split"] == split_name
    ]

    output_path = SPLIT_DIR / f"{split_name}.csv"

    with open(
        output_path, "w", newline="", encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file, fieldnames=fieldnames
        )

        writer.writeheader()

        for record in split_records:
            writer.writerow({
                key: record[key] for key in fieldnames
            })


# Save a complete manifest containing split assignments.
all_path = SPLIT_DIR / "all_documents.csv"

with open(
    all_path, "w", newline="", encoding="utf-8"
) as file:

    all_fields = fieldnames + ["split"]

    writer = csv.DictWriter(file, fieldnames=all_fields)
    writer.writeheader()

    for record in records:
        writer.writerow(record)


# --------------------------------------------------
# 8. VERIFY WRITER INDEPENDENCE
# --------------------------------------------------

train_set = {
    r["writer_id"] for r in records
    if r["split"] == "train"
}

val_set = {
    r["writer_id"] for r in records
    if r["split"] == "val"
}

test_set = {
    r["writer_id"] for r in records
    if r["split"] == "test"
}

assert train_set.isdisjoint(val_set)
assert train_set.isdisjoint(test_set)
assert val_set.isdisjoint(test_set)

assert len(records) == (
    sum(1 for r in records if r["split"] == "train")
    + sum(1 for r in records if r["split"] == "val")
    + sum(1 for r in records if r["split"] == "test")
)


# --------------------------------------------------
# 9. FINAL REPORT
# --------------------------------------------------

print("\n====================================")
print(" WRITER-INDEPENDENT SPLIT REPORT")
print("====================================")

for split_name in ["train", "val", "test"]:

    selected = [
        r for r in records
        if r["split"] == split_name
    ]

    unique_writers = {
        r["writer_id"] for r in selected
    }

    print(f"\n{split_name.upper()}")
    print("Documents:", len(selected))
    print("Writers:", len(unique_writers))

print("\nWriter overlap:")
print("Train vs Validation:", len(train_set & val_set))
print("Train vs Test:", len(train_set & test_set))
print("Validation vs Test:", len(val_set & test_set))

print("\nOutput directory:", SPLIT_DIR)
print("Files created:")
print("train.csv")
print("val.csv")
print("test.csv")
print("all_documents.csv")

print("\nDataset splitting completed successfully.")
