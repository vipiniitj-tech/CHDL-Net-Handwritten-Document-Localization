# ==========================================
# 1. IMPORTS
# ==========================================
import numpy as np
from scipy import ndimage
import csv
import xml.etree.ElementTree as ET

from pathlib import Path
import torch
from torch.utils.data import DataLoader

from my_model_ablation_a2 import CHDLNetA2
from data_preparation.iam_dataset import IAMWordDataset

# ==========================================
# 2. CONFIGURATION
# ==========================================

PROJECT_DIR = Path(__file__).resolve().parent

TEST_CSV = PROJECT_DIR / "dataset" / "splits" / "test.csv"

XML_DIR = PROJECT_DIR / "dataset" / "xml"

IMAGE_SIZE = 512
CHECKPOINT_PATH = (
    PROJECT_DIR / "checkpoints" / "ablation_a2" / "best_ablation_a2.pth"
)

BATCH_SIZE = 1
PREDICTION_THRESHOLD = 0.5
IOU_THRESHOLD = 0.5

RESULTS_DIR = PROJECT_DIR / "evaluation_results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

# ==========================================
# 3. EXTRACT GROUND-TRUTH WORD BOXES
# ==========================================

def extract_word_boxes(xml_path):

    root = ET.parse(xml_path).getroot()

    original_width = int(root.attrib["width"])
    original_height = int(root.attrib["height"])

    word_boxes = []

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

        if (
            0 <= x_min < x_max <= original_width
            and 0 <= y_min < y_max <= original_height
        ):

            word_boxes.append(
                (x_min, y_min, x_max, y_max)
            )

    return (
        word_boxes,
        original_width,
        original_height
    )


# ==========================================
# 4. TRANSFORM BOXES TO 512 x 512
# ==========================================

def transform_boxes(
    word_boxes,
    original_width,
    original_height
):

    # Calculate theoretical scale.
    scale = min(
        IMAGE_SIZE / original_width,
        IMAGE_SIZE / original_height
    )

    # Reproduce the dataset loader's rounding.
    new_width = max(
        1, round(original_width * scale)
    )

    new_height = max(
        1, round(original_height * scale)
    )

    # Calculate actual scaling factors.
    scale_x = new_width / original_width
    scale_y = new_height / original_height

    # Reproduce centered padding.
    left = (IMAGE_SIZE - new_width) // 2
    top = (IMAGE_SIZE - new_height) // 2

    transformed_boxes = []

    for x_min, y_min, x_max, y_max in word_boxes:

        new_x_min = round(x_min * scale_x) + left
        new_y_min = round(y_min * scale_y) + top

        new_x_max = round(x_max * scale_x) + left
        new_y_max = round(y_max * scale_y) + top

        transformed_boxes.append(
            (
                new_x_min,
                new_y_min,
                new_x_max,
                new_y_max
            )
        )

    return transformed_boxes




def extract_predicted_boxes(prediction_mask, threshold=0.5, min_area=5):

    # Convert PyTorch tensor to NumPy if necessary
    if hasattr(prediction_mask, "detach"):
        prediction_mask = prediction_mask.detach().cpu().numpy()

    prediction_mask = np.asarray(prediction_mask).squeeze()

    # Convert probabilities into a binary mask
    binary_mask = prediction_mask > threshold

    # Use 8-connectivity
    connectivity = np.ones((3, 3), dtype=np.uint8)

    # Label connected regions
    labeled_mask, number_of_components = ndimage.label(
        binary_mask,
        structure=connectivity
    )

    # Find bounding regions
    component_slices = ndimage.find_objects(labeled_mask)

    predicted_boxes = []

    for component_id, component_slice in enumerate(component_slices, start=1):

        if component_slice is None:
            continue

        y_slice, x_slice = component_slice

        x_min = x_slice.start
        y_min = y_slice.start
        x_max = x_slice.stop
        y_max = y_slice.stop

        # Calculate component area
        component_area = np.sum(
            labeled_mask[component_slice] == component_id
        )

        if component_area < min_area:
            continue
        predicted_boxes.append(
            (x_min, y_min, x_max, y_max)
        )

    return predicted_boxes
def calculate_iou(box1, box2):
    """
    Calculate Intersection over Union between two boxes.
    """

    # Calculate intersection coordinates
    x_left = max(box1[0], box2[0])
    y_top = max(box1[1], box2[1])
    x_right = min(box1[2], box2[2])
    y_bottom = min(box1[3], box2[3])

    # Calculate intersection area
    intersection_width = max(0, x_right - x_left)
    intersection_height = max(0, y_bottom - y_top)

    intersection_area = intersection_width * intersection_height

    # Calculate individual box areas
    area1 = (box1[2] - box1[0]) * (box1[3] - box1[1])
    area2 = (box2[2] - box2[0]) * (box2[3] - box2[1])

    # Calculate union area
    union_area = area1 + area2 - intersection_area

    if union_area == 0:
        return 0.0

    return intersection_area / union_area



def match_boxes(ground_truth_boxes, predicted_boxes, iou_threshold=0.5):
    possible_matches = []

    for gt_index, gt_box in enumerate(ground_truth_boxes):
        for pred_index, pred_box in enumerate(predicted_boxes):
            iou = calculate_iou(gt_box, pred_box)

            if iou >= iou_threshold:
                possible_matches.append((iou, gt_index, pred_index))

    possible_matches.sort(reverse=True)

    matched_gt = set()
    matched_predictions = set()
    matched_ious = []

    for iou, gt_index, pred_index in possible_matches:
        if gt_index in matched_gt:
            continue

        if pred_index in matched_predictions:
            continue

        matched_gt.add(gt_index)
        matched_predictions.add(pred_index)
        matched_ious.append(iou)

    true_positives = len(matched_gt)
    false_positives = len(predicted_boxes) - true_positives
    false_negatives = len(ground_truth_boxes) - true_positives

    return true_positives, false_positives, false_negatives, matched_ious


# ==========================================
# 6. FULL CHDL-NET WORD-LEVEL EVALUATION
# ==========================================

if __name__ == "__main__":

    # A. Select computation device
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("Device:", device)

    # B. Load test dataset
    test_dataset = IAMWordDataset(
        csv_file=TEST_CSV,
        project_dir=PROJECT_DIR,
        image_size=IMAGE_SIZE
    )

    print("Test documents:", len(test_dataset))

    # C. Read document IDs in dataset order
    with open(TEST_CSV, "r", encoding="utf-8", newline="") as file:
        reader = csv.DictReader(file)
        test_records = list(reader)

    # D. Load trained CHDL-Net
    model = CHDLNetA2().to(device)

    checkpoint = torch.load(
        CHECKPOINT_PATH,
        map_location=device
    )

    model.load_state_dict(
        checkpoint["model_state_dict"],
        strict=True
    )

    model.eval()

    print("Checkpoint epoch:", checkpoint["epoch"])
    print("CHDL-Net loaded successfully.")

    # E. Initialize overall counters
    total_tp = 0
    total_fp = 0
    total_fn = 0
    all_matched_ious = []

    document_results = []

    # F. Evaluate every test document
    for index, record in enumerate(test_records):

        document_id = record["document"]

        print(
            f"\nProcessing {index + 1}/{len(test_records)}: "
            f"{document_id}"
        )

        # Load image
        image, ground_truth_mask = test_dataset[index]

        image = image.unsqueeze(0).to(device)

        # Model prediction
        with torch.inference_mode():
            logits = model(image)
            probabilities = torch.sigmoid(logits)

        prediction_mask = probabilities[0, 0].cpu().numpy()

        # Extract predicted boxes
        predicted_boxes = extract_predicted_boxes(
            prediction_mask,
            threshold=PREDICTION_THRESHOLD
        )

        # Extract original ground-truth boxes
        xml_path = XML_DIR / f"{document_id}.xml"

        ground_truth_boxes, original_width, original_height = (
            extract_word_boxes(xml_path)
        )

        # Transform ground-truth boxes to 512x512
        transformed_gt_boxes = transform_boxes(
            ground_truth_boxes,
            original_width,
            original_height
        )

        # Match boxes
        tp, fp, fn, matched_ious = match_boxes(
            transformed_gt_boxes,
            predicted_boxes,
            iou_threshold=IOU_THRESHOLD
        )

        # Document-level metrics
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0

        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0

        f1 = (
            2 * precision * recall / (precision + recall)
            if (precision + recall) > 0 else 0.0
        )

        mean_iou = (
            float(np.mean(matched_ious))
            if matched_ious else 0.0
        )

        # Store document-level results
        document_results.append({
            "document": document_id,
            "ground_truth_words": len(transformed_gt_boxes),
            "predicted_words": len(predicted_boxes),
            "TP": tp,
            "FP": fp,
            "FN": fn,
            "precision": precision,
            "recall": recall,
            "f1_score": f1,
            "mean_matched_iou": mean_iou
        })

        # Update overall counters
        total_tp += tp
        total_fp += fp
        total_fn += fn

        all_matched_ious.extend(matched_ious)

    # G. Calculate overall metrics
    overall_precision = (
        total_tp / (total_tp + total_fp)
        if (total_tp + total_fp) > 0 else 0.0
    )

    overall_recall = (
        total_tp / (total_tp + total_fn)
        if (total_tp + total_fn) > 0 else 0.0
    )

    overall_f1 = (
        2 * overall_precision * overall_recall
        / (overall_precision + overall_recall)
        if (overall_precision + overall_recall) > 0 else 0.0
    )

    overall_mean_iou = (
        float(np.mean(all_matched_ious))
        if all_matched_ious else 0.0
    )

    # H. Save document-level results
    document_csv = RESULTS_DIR / "word_detection_per_document_a2.csv"

    with open(document_csv, "w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=document_results[0].keys()
        )

        writer.writeheader()
        writer.writerows(document_results)

    # I. Save overall results
    overall_csv = RESULTS_DIR / "word_detection_overall_a2.csv"

    with open(overall_csv, "w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)

        writer.writerow(["Metric", "Value"])
        writer.writerow(["Test documents", len(test_records)])
        writer.writerow(["True positives", total_tp])
        writer.writerow(["False positives", total_fp])
        writer.writerow(["False negatives", total_fn])
        writer.writerow(["Precision", overall_precision])
        writer.writerow(["Recall", overall_recall])
        writer.writerow(["F1-score", overall_f1])
        writer.writerow(["Mean matched IoU", overall_mean_iou])

    # J. Display final results
    print("\n========== OVERALL WORD-LEVEL RESULTS ==========")

    print("Test documents:", len(test_records))
    print("True Positives:", total_tp)
    print("False Positives:", total_fp)
    print("False Negatives:", total_fn)

    print("Precision:", round(overall_precision, 4))
    print("Recall:", round(overall_recall, 4))
    print("F1-score:", round(overall_f1, 4))
    print("Mean matched IoU:", round(overall_mean_iou, 4))

    print("\nResults saved:")
    print(document_csv)
    print(overall_csv)

    print("================================================")
