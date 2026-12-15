#!/usr/bin/env bash
#SBATCH --job-name=genh-unsupervised-dft
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=48G
#SBATCH --time=06:00:00
#SBATCH --output=logs/hpc3_unsupervised_dft_%j.out
#SBATCH --error=logs/hpc3_unsupervised_dft_%j.err

set -euo pipefail

mkdir -p logs outputs/unsupervised_graphene_hpc3

# Prevent JAX from pre-allocating 75% VRAM upfront and enforce float64 Dirac-cone precision
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export JAX_ENABLE_X64=1
export PYTHONPATH="${PWD}/src:${PYTHONPATH:-}"

echo "=== GenerativeH Pure-JAX Differentiable NAO-DFT Training on HPC3 ==="
echo "Host: $(hostname) | Date: $(date)"
nvidia-smi || true

python3 -u examples/train_unsupervised_graphene_dft.py \
  --dataset-dir data/graphene_abacus_16 \
  --regime both \
  --loss-mode generalized_variational \
  --include-supercells \
  --channels-by-l "64,32,16,8,4" \
  --num-layers 4 \
  --num-heads 4 \
  --ffn-hidden 96 \
  --radial-dim 48 \
  --num-radial-basis 24 \
  --ecut-rho-ry 140.0 \
  --kmesh 12 12 1 \
  --smearing-ev 0.025 \
  --variational-weight 0.03 \
  --fock-weight 1.0 \
  --ortho-kspace-weight 0.25 \
  --lowdin-reg-eps 0.25 \
  --inner-steps 8 \
  --target-mix-beta 0.6 \
  --onsite-loss-weight 1.0 \
  --epochs 300 \
  --learning-rate 1.8e-3 \
  --pretrain-train-subset 2 \
  --pretrain-epochs 300 \
  --finetune-epochs 180 \
  --finetune-lr 3.0e-4 \
  --log-every 15 \
  --output-dir outputs/unsupervised_graphene_hpc3
