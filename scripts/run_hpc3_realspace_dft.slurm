#!/usr/bin/env bash
#SBATCH --job-name=genh-realspace-dft
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=48G
#SBATCH --time=06:00:00
#SBATCH --output=logs/hpc3_realspace_dft_%j.out
#SBATCH --error=logs/hpc3_realspace_dft_%j.err

set -euo pipefail

mkdir -p logs outputs/unsupervised_realspace_hpc3

export XLA_PYTHON_CLIENT_PREALLOCATE=false
export JAX_ENABLE_X64=1
export PYTHONPATH="${PWD}/src:${PYTHONPATH:-}"

echo "=== GenerativeH Basis-Free Real-Space Unsupervised Kohn-Sham DFT on HPC3 ==="
echo "Host: $(hostname) | Date: $(date)"
nvidia-smi || true

python3 -u examples/train_unsupervised_realspace_dft.py \
  --dataset-dir data/graphene_abacus_16 \
  --pp-dir data/pp_orb \
  --universal-basis \
  --include-supercells \
  --channels-by-l "64,32,16,8,4" \
  --num-layers 4 \
  --num-heads 4 \
  --ffn-hidden 96 \
  --radial-dim 48 \
  --lmax-den 3 \
  --n-rad-den 4 \
  --k-channels 4 \
  --ecut-grid-ry 110.0 \
  --slab-vacuum-cut-bohr 5.8 \
  --kmesh 9 9 1 \
  --smearing-ev 0.02 \
  --inner-steps 6 \
  --target-mix-beta 0.5 \
  --kerker-q0 0.6 \
  --epochs 120 \
  --learning-rate 2.0e-3 \
  --log-every 10 \
  --output-dir outputs/unsupervised_realspace_hpc3
