#!/bin/bash
#SBATCH --job-name=CHDLWordEval
#SBATCH --partition=mtech
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --output=logs/word_eval_%j.out
#SBATCH --error=logs/word_eval_%j.err

# Stop if any command fails
set -e

# Move to project directory
cd "$(dirname "${BASH_SOURCE[0]}")"

# Load PyTorch environment
module load python/3.10.pytorch

echo "=================================="
echo "CHDL-Net Word-Level Evaluation"
echo "=================================="

# Verify GPU inside the allocated compute job
python3 -c "import torch; print('CUDA available:', torch.cuda.is_available()); print('GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'Not available')"

# Run full test-set evaluation
python3 evaluate_word_detection.py

echo "Evaluation completed."
