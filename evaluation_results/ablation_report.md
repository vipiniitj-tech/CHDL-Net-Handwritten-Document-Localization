# CHDL-Net: Ablation Study Report

## 1. Research Objective

The objective of this ablation study is to investigate the contribution of three architectural components of CHDL-Net for word-level localization in handwritten document images.

The study evaluates:
- Multi-scale bottleneck
- Decoder skip connections
- Diverse dilation rates

## 2. Experimental Configurations

| Experiment | Configuration |
|---|---|
| A0 | Complete CHDL-Net baseline |
| A1 | Multi-scale bottleneck removed |
| A2 | Decoder skip connections removed |
| A3 | Dilation diversity removed; all three 3x3 branches use dilation rate 1 |

The experiments use the same IAM dataset split and evaluation set of 120 test documents.

## 3. Pixel-Level Results

| Experiment | Test Loss | Dice | IoU |
|---|---:|---:|---:|
| A0 | 0.027589 | 0.968397 | 0.938731 |
| A1 | 0.034151 | 0.960789 | 0.924537 |
| A2 | 0.046779 | 0.945191 | 0.896078 |
| A3 | 0.030853 | 0.964410 | 0.931267 |

## 4. Word-Level Results

| Experiment | Precision | Recall | F1-score | Mean Matched IoU |
|---|---:|---:|---:|---:|
| A0 | 0.940616 | 0.803566 | 0.866706 | 0.923557 |
| A1 | 0.923913 | 0.804446 | 0.860051 | 0.917436 |
| A2 | 0.915883 | 0.717729 | 0.804788 | 0.895260 |
| A3 | 0.924043 | 0.801915 | 0.858658 | 0.915875 |

## 5. Analysis

### A1: Effect of the Multi-Scale Bottleneck

Removing the multi-scale bottleneck reduces pixel Dice from 0.968397 to 0.960789 and word F1-score from 0.866706 to 0.860051. This indicates that multi-scale feature extraction contributes positively to localization performance.

### A2: Effect of Decoder Skip Connections

Removing decoder skip connections produces the largest performance degradation. Pixel Dice decreases to 0.945191, while word recall falls to 0.717729 and word F1-score to 0.804788. This suggests that skip connections are particularly important for recovering spatial details and detecting words.

### A3: Effect of Dilation Diversity

Using equal dilation rates instead of diverse rates reduces pixel Dice from 0.968397 to 0.964410 and word F1-score from 0.866706 to 0.858658. This supports the usefulness of diverse receptive fields in the bottleneck.

## 6. Overall Findings

The complete CHDL-Net baseline (A0) achieves the strongest overall results among the four evaluated configurations.

The observed results suggest:
1. Multi-scale bottleneck improves localization performance.
2. Decoder skip connections have a substantial contribution, particularly to word recall.
3. Diverse dilation rates provide a measurable benefit over equal dilation rates.

## 7. Limitations

- Results are based on one experimental run per configuration.
- Statistical significance has not been established through multiple random seeds.
- The evaluation uses one dataset and one fixed test split.
- Further comparison with external document-analysis systems is required.

## 8. Result Visualizations

- Pixel-level comparison: `visualizations/pixel_level_comparison.png`
- Word-level comparison: `visualizations/word_level_comparison.png`

## 9. Checkpoint Preservation

Best and last checkpoints and training histories are preserved for A0, A1, A2, and A3 in the project checkpoint directories.
