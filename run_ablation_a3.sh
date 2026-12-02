#!/bin/bash
#SBATCH --job-name=CHDL_A3
#SBATCH --partition=mtech
#SBATCH --gres=gpu:1
#SBATCH --time=24:00:00
#SBATCH --output=logs/ablation_a3_%j.out
#SBATCH --error=logs/ablation_a3_%j.err

set -e

cd "$(dirname "${BASH_SOURCE[0]}")"

mkdir -p logs checkpoints/ablation_a3

module load python/3.10.pytorch

echo "Starting CHDL-Net A3 training..."
echo "GPU information:"
nvidia-smi

python3 train_ablation_a3.py

echo "CHDL-Net A3 training finished."
