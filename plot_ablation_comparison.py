import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

# Load consolidated experimental results
csv_path = Path("evaluation_results/ablation_comparison.csv")
output_dir = Path("evaluation_results/visualizations")
output_dir.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(csv_path)

# Graph 1: Pixel-level performance
pixel_metrics = ["Pixel_Dice", "Pixel_IoU"]

ax = df.set_index("Experiment")[pixel_metrics].plot(
    kind="bar", figsize=(9, 5), width=0.75
)

ax.set_title("Pixel-Level Performance: Ablation Study")
ax.set_ylabel("Score")
ax.set_xlabel("Experiment")
ax.set_ylim(0, 1.05)
ax.legend(["Dice", "IoU"])
ax.grid(axis="y", linestyle="--", alpha=0.4)
plt.xticks(rotation=0)
plt.tight_layout()
plt.savefig(output_dir / "pixel_level_comparison.png", dpi=300)
plt.close()

# Graph 2: Word-level performance
word_metrics = [
    "Word_Precision",
    "Word_Recall",
    "Word_F1",
    "Mean_Matched_IoU"
]

ax = df.set_index("Experiment")[word_metrics].plot(
    kind="bar", figsize=(11, 5), width=0.75
)

ax.set_title("Word-Level Performance: Ablation Study")
ax.set_ylabel("Score")
ax.set_xlabel("Experiment")
ax.set_ylim(0, 1.05)
ax.legend(
    ["Precision", "Recall", "F1-score", "Mean Matched IoU"],
    loc="lower right"
)
ax.grid(axis="y", linestyle="--", alpha=0.4)
plt.xticks(rotation=0)
plt.tight_layout()
plt.savefig(output_dir / "word_level_comparison.png", dpi=300)
plt.close()

print("Comparison graphs saved successfully:")
print(output_dir / "pixel_level_comparison.png")
print(output_dir / "word_level_comparison.png")
