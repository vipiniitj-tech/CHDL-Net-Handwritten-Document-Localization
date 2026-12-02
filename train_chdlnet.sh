#!/bin/bash
#SBATCH --job-name=CHDLNet
#SBATCH --partition=mtech
#SBATCH --gres=gpu:1
#SBATCH --time=24:00:00
#SBATCH --output=logs/chdlnet_%j.out
#SBATCH --error=logs/chdlnet_%j.err

# Stop if any command fails
set -e

# Move to project directory
cd "$(dirname "${BASH_SOURCE[0]}")"

# Create directories for logs and checkpoints
mkdir -p logs checkpoints

# Load the PyTorch environment
module load python/3.10.pytorch

echo "======================================"
echo "CHDL-Net training started"
echo "Job ID: $SLURM_JOB_ID"
echo "Node: $SLURMD_NODENAME"
echo "Date: $(date)"
echo "======================================"

# Verify GPU and PyTorch
python3 -c "import torch; print('PyTorch:', torch.__version__); print('CUDA:', torch.cuda.is_available()); print('GPU:', torch.cuda.get_device_name(0))"

# Start training
python3 -u train.py

echo "======================================"
echo "CHDL-Net training finished"
echo "Date: $(date)"
echo "======================================"
