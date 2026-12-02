#!/bin/bash
#SBATCH --job-name=CHDLNetTest
#SBATCH --partition=mtech
#SBATCH --gres=gpu:1
#SBATCH --time=00:30:00
#SBATCH --output=logs/test_%j.out
#SBATCH --error=logs/test_%j.err

module load python/3.10.pytorch

cd "$(dirname "${BASH_SOURCE[0]}")"

echo "CHDL-Net test evaluation started"
echo "Job ID: $SLURM_JOB_ID"
echo "Node: $SLURM_NODELIST"

python3 evaluate_chdlnet.py

echo "CHDL-Net test evaluation finished"