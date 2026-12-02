#!/bin/bash
#SBATCH --job-name=CHDLVisual
#SBATCH --partition=mtech
#SBATCH --gres=gpu:1
#SBATCH --time=00:15:00
#SBATCH --output=logs/visualize_%j.out
#SBATCH --error=logs/visualize_%j.err

module load python/3.10.pytorch

cd "$(dirname "${BASH_SOURCE[0]}")"

echo "CHDL-Net visualization started"
echo "Job ID: $SLURM_JOB_ID"
echo "Node: $SLURM_NODELIST"

python3 visualize_predictions.py

echo "CHDL-Net visualization finished"