#!/usr/bin/env bash
#SBATCH --job-name=genh-dft-sup
#SBATCH --partition=acd_u
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=48G
#SBATCH --time=01:00:00
#SBATCH --output=supervised-%j.out
#SBATCH --error=supervised-%j.err

# From a local checkout: bash scripts/run_hpc3_supervised_dft.slurm --run [commit]
# Use --submit instead of --run to return immediately without fetching results.
# On HPC3, from the checkout root: sbatch scripts/run_hpc3_supervised_dft.slurm
set -euo pipefail

if [[ ${1:-} == --submit || ${1:-} == --run ]]; then
    cd "$(dirname "$0")/.."
    rev=$(git rev-parse --verify "${2:-HEAD}^{commit}")
    echo "Uploading committed source and graphene data from $rev"
    remote=$(git archive --format=tar.gz --add-file=scripts/run_hpc3_supervised_dft.slurm \
        --add-virtual-file="REVISION:$rev" "$rev" src/generative_h data/graphene_abacus_16 |
        ssh -T -o ConnectTimeout=10 -o ServerAliveInterval=45 -o StrictHostKeyChecking=yes hpc3 "mode=$1;"'
            set -eu
            root="/data/user/$USER/work/GenerativeH"
            test -x "$root/.venv/bin/python" || { echo "Missing $root/.venv" >&2; exit 1; }
            run=$(mktemp -d "$root/dft-supervised.XXXXXXXX")
            echo "Run directory: $run" >&2
            cd "$run"
            tar -xzf -
            if [ "$mode" = --run ]; then
                sbatch --wait run_hpc3_supervised_dft.slurm >&2
            else
                sbatch run_hpc3_supervised_dft.slurm >&2
            fi
            echo "$run"
        ')
    if [[ $1 == --run ]]; then
        remote=${remote##*$'\n'}
        [[ $remote =~ ^/data/user/[a-zA-Z0-9_.-]+/work/GenerativeH/dft-supervised\.[a-zA-Z0-9]+$ ]] ||
            { echo "Unexpected result path: $remote" >&2; exit 1; }
        dest="outputs/${remote##*/}"
        mkdir -p outputs
        mkdir "$dest"
        scp -o StrictHostKeyChecking=yes -r "hpc3:$remote/outputs" "hpc3:$remote/REVISION" \
            "hpc3:$remote/supervised-*.out" "hpc3:$remote/supervised-*.err" "$dest/"
        echo "Downloaded HPC3 results to $PWD/$dest"
    fi
    exit 0
fi

cd "${SLURM_SUBMIT_DIR:?Use sbatch on HPC3 or --submit locally}"
module purge
module load cuda/12.6
venv="/data/user/$USER/work/GenerativeH/.venv"
unset PYTHONHOME
export PYTHONPATH="$PWD/src"
export MPLBACKEND=Agg JAX_ENABLE_X64=1 JAX_PLATFORMS=cuda
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export XLA_PYTHON_CLIENT_PREALLOCATE=false
for lib in "$venv"/lib/python*/site-packages/nvidia/*/lib; do
    if [[ -d "$lib" ]]; then
        export LD_LIBRARY_PATH="$lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
    fi
done

out="outputs/supervised_${SLURM_JOB_ID}"
echo "Run: $PWD/$out"
if [[ -f REVISION ]]; then echo "Commit: $(cat REVISION)"; fi
hostname
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv

# Match the DFT example's network and supervised learning rate, using all 12 labels.
"$venv/bin/python" -u -m generative_h.cli \
    --dataset-dir data/graphene_abacus_16 --dtype float64 --activation-mode strict \
    --channels-by-l 64,32,16,8,4 --num-layers 4 --num-heads 4 --ffn-hidden 96 \
    --radial-dim 48 --num-radial-basis 24 --epochs 300 --lr 2.8e-3 \
    --batch-size 4 --log-every 10 --onsite-loss-weight 1.0 --seed 42 --output-dir "$out"
