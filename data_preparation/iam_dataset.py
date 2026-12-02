
import csv
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset


class IAMWordDataset(Dataset):

    def __init__(
        self,
        csv_file,
        project_dir,
        image_size=512
    ):

        self.project_dir = Path(project_dir)
        self.image_size = image_size

        # Read the CSV manifest.
        self.records = []

        with open(
            csv_file,
            "r",
            newline="",
            encoding="utf-8"
        ) as file:

            reader = csv.DictReader(file)

            for row in reader:
                self.records.append(row)

        if len(self.records) == 0:
            raise ValueError(
                f"No records found in {csv_file}"
            )

        print(
            f"Loaded {len(self.records)} records "
            f"from {csv_file}"
        )

    def __len__(self):

        return len(self.records)

    def preprocess(self, image, is_mask=False):

        # Convert the image to grayscale.
        image = image.convert("L")

        original_width, original_height = image.size

        # Calculate scale while preserving aspect ratio.
        scale = min(
            self.image_size / original_width,
            self.image_size / original_height
        )

        new_width = max(
            1, round(original_width * scale)
        )

        new_height = max(
            1, round(original_height * scale)
        )

        # Use nearest-neighbor for masks.
        # Use high-quality resizing for document images.
        if is_mask:
            resampling = Image.Resampling.NEAREST
        else:
            resampling = Image.Resampling.BILINEAR

        image = image.resize(
            (new_width, new_height),
            resampling
        )

        # Create a square canvas.
        # White padding for documents, black for masks.
        fill_value = 0 if is_mask else 255

        canvas = Image.new(
            "L",
            (self.image_size, self.image_size),
            fill_value
        )

        # Center the resized image on the canvas.
        left = (self.image_size - new_width) // 2
        top = (self.image_size - new_height) // 2

        canvas.paste(image, (left, top))

        # Convert to a NumPy array.
        array = np.array(
            canvas,
            dtype=np.float32
        )

        if is_mask:
            # Convert mask values to binary 0 or 1.
            array = (array > 0).astype(np.float32)
        else:
            # Normalize grayscale image to [0, 1].
            array = array / 255.0

        # Convert to tensor with shape [1, H, W].
        tensor = torch.from_numpy(array).unsqueeze(0)

        return tensor

    def __getitem__(self, index):

        record = self.records[index]

        image_path = (
            self.project_dir / record["image_path"]
        )

        mask_path = (
            self.project_dir / record["mask_path"]
        )

        # Load document image and ground-truth mask.
        image = Image.open(image_path)
        mask = Image.open(mask_path)

        if image.size != mask.size:
            raise ValueError(
                f"Image-mask dimension mismatch: "
                f"{record['document']}"
            )

        # Apply identical geometric preprocessing.
        image_tensor = self.preprocess(
            image,
            is_mask=False
        )

        mask_tensor = self.preprocess(
            mask,
            is_mask=True
        )

        return image_tensor, mask_tensor
