# CHDL-Net: Handwritten Document Word Localization

A PyTorch-based deep learning approach for word-level localization in handwritten document images using a multi-scale CNN encoder-decoder architecture.

## 1. Project Overview

Handwritten document images contain valuable information, but automatically extracting this information remains challenging because of variations in handwriting styles, word spacing, document layouts, and writing quality.

This project investigates **word-level localization in English handwritten documents** using a custom CNN architecture called **CHDL-Net (CNN-based Handwritten Document Localization Network)**.

The proposed architecture combines:
- A convolutional encoder for hierarchical feature extraction.
- A multi-scale bottleneck with parallel dilated convolution branches.
- Decoder blocks with encoder-decoder skip connections.
- A localization head for generating word-region probability maps.

The model is evaluated using the IAM Handwriting Database with pixel-level segmentation metrics and word-level detection metrics.

## 2. Research Objectives

The primary objectives are:

- Develop a deep learning architecture for handwritten word localization.
- Capture handwriting features at multiple spatial scales.
- Preserve fine-grained spatial information using skip connections.
- Evaluate localization performance at pixel and word levels.
- Investigate the contribution of individual architectural components through ablation studies.
- Compare the proposed approach with a Docling-based document processing baseline.

The broader research direction is to extend fine-grained document localization toward line-level, field-level, and agentic document understanding systems.

## 3. CHDL-Net Architecture

CHDL-Net follows an encoder-decoder architecture with a multi-scale feature extraction module.

### Architecture Components

**1. Encoder**

The encoder extracts hierarchical features from grayscale handwritten document images.

Feature channels:

`1 → 32 → 64 → 128 → 256`

It progressively captures low-level visual information and higher-level structural features.

**2. Multi-Scale Bottleneck**

The bottleneck receives 256-channel feature representations and processes them through parallel convolution branches:

- 3×3 convolution with dilation 1.
- 3×3 convolution with dilation 2.
- 3×3 convolution with dilation 4.
- 1×1 convolution branch.

The branch outputs are combined to produce a 512-channel representation.

The purpose is to capture handwriting structures and spatial context at different receptive-field scales.

**3. Decoder**

The decoder progressively reconstructs spatial information using upsampling, convolution blocks, and encoder-decoder skip connections.

Feature channels:

`512 → 256 → 128 → 64 → 32`

Skip connections help recover spatial details that may be lost during encoder downsampling.

**4. Localization Head**

A final 1×1 convolution maps the decoder features to a single-channel output.

A sigmoid activation produces a pixel-wise probability map indicating likely word regions.

### Architecture Summary

| Component | Function |
|---|---|
| Encoder | Hierarchical feature extraction |
| Multi-scale bottleneck | Multi-receptive-field feature learning |
| Decoder | Spatial reconstruction |
| Skip connections | Preserve fine-grained spatial details |
| Localization head | Word-region probability prediction |

## 4. Dataset

The experiments use the **IAM Handwriting Database**, which contains English handwritten text samples from multiple writers.

A writer-independent data split was used to reduce writer leakage between training, validation, and testing.

### Dataset Distribution

| Split | Documents | Writers |
|---|---:|---:|
| Training | 1,289 | 525 |
| Validation | 130 | 65 |
| Testing | 120 | 67 |
| **Total** | **1,539** | **657** |

No writers are shared across the training, validation, and testing splits.

### Preprocessing

- Convert document images to grayscale.
- Resize inputs to 512 × 512.
- Generate word-level binary localization masks using IAM XML annotations.
- Prepare PyTorch datasets and data loaders.
- Validate image-mask alignment and dataset integrity.

The IAM dataset is not included in this repository. Researchers should obtain it through the official IAM database distribution and follow its terms of use.

## 5. Training Configuration

| Parameter | Configuration |
|---|---|
| Input size | 512 × 512 |
| Input channels | 1 |
| Batch size | 1 |
| Epochs | 10 |
| Optimizer | AdamW |
| Learning rate | 0.0001 |
| Weight decay | 0.0001 |
| Loss function | 0.5 BCE + 0.5 Dice Loss |
| Framework | PyTorch |

The model was trained using a GPU-enabled environment.

## 6. Experimental Results

CHDL-Net was evaluated on 120 held-out IAM test documents.

### Pixel-Level Localization Results

| Metric | CHDL-Net |
|---|---:|
| Test Loss | 0.027589 |
| Dice Score | 0.968397 |
| IoU | 0.938731 |

### Word-Level Detection Results

| Metric | CHDL-Net |
|---|---:|
| True Positives (TP) | 7,302 |
| False Positives (FP) | 461 |
| False Negatives (FN) | 1,785 |
| Precision | 94.06% |
| Recall | 80.36% |
| F1-Score | 86.67% |
| Mean Matched IoU | 92.36% |

These results indicate strong localization precision, while recall remains an area for further improvement.

## 7. Ablation Study

Ablation experiments were conducted to investigate the contribution of the main architectural components.

Four configurations were evaluated:

- **A0 – Baseline:** Complete CHDL-Net architecture.
- **A1 – Without Multi-Scale Bottleneck:** Replaces the multi-scale module with a conventional convolution block.
- **A2 – Without Decoder Skip Connections:** Removes encoder-decoder feature concatenations.
- **A3 – Without Dilation Diversity:** Uses dilation 1 in all 3×3 branches.

### Pixel-Level Ablation Results

| Model | Test Dice | Test IoU |
|---|---:|---:|
| A0 – Baseline | **0.968397** | **0.938731** |
| A1 – Without Multi-Scale Bottleneck | 0.960789 | 0.924537 |
| A2 – Without Skip Connections | 0.945191 | 0.896078 |
| A3 – Without Dilation Diversity | 0.964410 | 0.931267 |

### Word-Level Ablation Results

| Model | Precision | Recall | F1-Score |
|---|---:|---:|---:|
| A0 – Baseline | **94.06%** | 80.36% | **86.67%** |
| A1 | 92.39% | **80.44%** | 86.01% |
| A2 | 91.59% | 71.77% | 80.48% |
| A3 | 92.40% | 80.19% | 85.87% |

### Key Observations

- The complete CHDL-Net model achieves the best overall Dice, IoU, and word-level F1 results among the evaluated configurations.
- Removing the multi-scale bottleneck reduces localization performance.
- Removing skip connections causes the largest performance degradation, particularly in recall.
- Removing dilation diversity also reduces performance, suggesting that multi-scale receptive fields contribute useful contextual information.

These findings support the importance of multi-scale feature extraction and spatial feature preservation in handwritten word localization.

## 8. Docling Baseline Comparison

A Docling-based baseline was also evaluated on the same 120 IAM test documents.

The current Docling experiment evaluates document-region localization using region-level overlap metrics.

### Docling Region-Level Results

| Metric | Result |
|---|---:|
| Documents Processed | 120 |
| Mean IoU | 0.813700 |
| Median IoU | 0.918952 |
| IoU ≥ 0.50 | 90.00% |
| IoU ≥ 0.75 | 84.17% |
| IoU ≥ 0.90 | 60.83% |

**Important evaluation note:** The Docling experiment measures region-level localization, whereas CHDL-Net is evaluated using pixel-level and word-level metrics. These results represent different evaluation granularities and should not be interpreted as a direct numerical comparison of equivalent tasks.

Further work is required to establish a fully aligned word-level comparison.

## 9. Repository Structure

```text
CHDL-Net-Handwritten-Document-Localization/
│
├── data_preparation/
│   ├── create_writer_split.py
│   ├── generate_all_iam_masks.py
│   ├── generate_word_masks.py
│   ├── iam_dataset.py
│   ├── validate_iam_dataset.py
│   ├── visualize_iam_samples.py
│   └── test_iam_dataloader.py
│
├── evaluation_results/
│   ├── ablation_comparison.csv
│   ├── ablation_report.md
│   ├── test_metrics.csv
│   ├── word_detection_overall.csv
│   ├── word_detection_per_document.csv
│   └── visualizations/
│
├── my_model.py
├── my_model_ablation_a1.py
├── my_model_ablation_a2.py
├── my_model_ablation_a3.py
│
├── train.py
├── train_ablation_a1.py
├── train_ablation_a2.py
├── train_ablation_a3.py
│
├── evaluate_chdlnet.py
├── evaluate_word_detection.py
├── evaluate_ablation_a1.py
├── evaluate_ablation_a2.py
├── evaluate_ablation_a3.py
│
├── plot_ablation_comparison.py
├── visualize_predictions.py
│
├── train_chdlnet.sh
├── evaluate_chdlnet.sh
├── evaluate_word_detection.sh
│
├── .gitignore
└── README.md
```

## 10. Installation and Reproduction

### Requirements

The experiments were developed with:

- Python 3.10
- PyTorch 2.1.2
- CUDA-enabled GPU environment
- NumPy
- Pandas
- Matplotlib
- Pillow

Install the commonly used Python dependencies:

```bash
pip install numpy pandas matplotlib pillow
```

Install the appropriate PyTorch version for your CUDA environment using the official PyTorch installation instructions.

### Dataset Preparation

Obtain the IAM dataset separately and organize the images, XML annotations, and generated masks according to the paths expected by the data preparation scripts.

Generate word masks and prepare the writer-independent dataset splits using the scripts in `data_preparation/`.

### Training

Run the baseline training script:

```bash
python train.py
```

### Evaluation

Run pixel-level evaluation:

```bash
python evaluate_chdlnet.py
```

Run word-level evaluation:

```bash
python evaluate_word_detection.py
```

The shell scripts in the repository provide additional execution workflows. Check their configuration before running them in a different environment.

**Note:** Model checkpoints and IAM dataset files are excluded from GitHub. Reproducing the experiments requires the dataset and trained model weights.

## 11. Limitations

The current work has several limitations:

- The experiments focus primarily on word-level localization.
- Recall is lower than precision, indicating that some word regions remain undetected.
- Evaluation is conducted on the IAM dataset and requires testing on additional handwriting datasets to establish broader generalization.
- The Docling baseline currently uses region-level evaluation, so a fully aligned word-level comparison remains future work.
- The current architecture is a CNN-based localization model and does not yet incorporate agentic reasoning or vision-language models.

## 12. Future Research Directions

The next stage of this research will investigate:

1. **Fine-Grained Localization:** Extend localization from words to lines, text fields, and semantic regions.
2. **Vision-Language Models:** Explore visual and textual representations for improved document understanding.
3. **Agentic AI:** Develop agent-based workflows that can plan, inspect, localize, validate, and refine document extraction.
4. **Robustness:** Investigate baseline drift, handwriting variation, document degradation, and irregular layouts.
5. **Generalization:** Evaluate performance across different handwritten document datasets.
6. **End-to-End Document Understanding:** Move beyond localization toward structured information extraction and document understanding.

## 13. Research Contribution

This project presents an implementation and experimental investigation of a multi-scale CNN encoder-decoder architecture for handwritten word localization.

The main contributions of the current work are:

- Design and implementation of the CHDL-Net architecture.
- Multi-scale dilated convolution-based feature extraction.
- Encoder-decoder skip connections for spatial information preservation.
- Writer-independent evaluation on the IAM Handwriting Database.
- Pixel-level and word-level localization evaluation.
- Ablation experiments to analyze architectural components.
- A Docling-based region-level baseline experiment.

## 14. Author

**Vipin Kumar**

Research Area: Handwritten Document Analysis, Computer Vision, Deep Learning, Document Intelligence, and Agentic AI.

GitHub: [@vipiniitj-tech](https://github.com/vipiniitj-tech)

---

## Acknowledgements

The author acknowledges the creators and maintainers of the IAM Handwriting Database for providing the handwritten document dataset used in this research.

**Research Project:** CHDL-Net – Handwritten Document Word Localization


**Institution:** Indian Institute of Technology Jodhpur

---

*This repository is intended for academic research, experimentation, and further development in handwritten document localization and intelligent document processing.*
