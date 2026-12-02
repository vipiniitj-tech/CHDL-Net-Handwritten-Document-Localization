#!/bin/bash
#SBATCH --job-name=CHDL_A1
#SBATCH --partition=mtech
#SBATCH --gres=gpu:1
#SBATCH --time=24:00:00
#SBATCH --output=logs/ablation_a1_%j.out
#SBATCH --error=logs/ablation_a1_%j.err

set -e

cd "$(dirname "${BASH_SOURCE[0]}")"

mkdir -p logs checkpoints/ablation_a1

module load python/3.10.pytorch

echo "======================================"
echo "CHDL-Net A1 training started"
echo "Job ID: $SLURM_JOB_ID"
echo "Node: $SLURMD_NODENAME"
echo "Date: $(date)"
echo "======================================"

python3 -c "import torch; print('PyTorch:', torch.__version__); print('CUDA:', torch.cuda.is_available()); print('GPU:', torch.cuda.get_device_name(0))"

python3 -u train_ablation_a1.py

echo "CHDL-Net A1 training finished"
echo "Date: $(date)"