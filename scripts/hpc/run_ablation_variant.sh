#!/bin/bash
# Run one model variant across the five preregistered random seeds.

set -euo pipefail

if [ "$#" -ne 1 ]; then
    echo "usage: $0 VARIANT" >&2
    exit 2
fi

variant="$1"
project_root="/hpcfile/users/006248/projects/constellid_experiments"
python_bin="/hpcfile/users/006248/micromamba/envs/FishIDNet_copy/bin/python"

export PYTHONPATH="${project_root}/src:${project_root}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"

for seed in 42 43 44 45 46; do
    resume_args=()
    seed_root="${project_root}/outputs/paper/ablations/${variant}/seed_${seed}"
    if [ -d "${seed_root}" ]; then
        last_checkpoint="$(
            find "${seed_root}" -path '*/version_*/last.pt' -printf '%T@ %p\n' \
                | sort -nr | head -1 | cut -d' ' -f2-
        )"
        if [ -n "${last_checkpoint}" ]; then
            resume_args=(--resume-checkpoint "${last_checkpoint}")
        fi
    fi
    "${python_bin}" -m experiments.ablations.train \
        --variant "${variant}" \
        --train-data "${project_root}/train_simulation_ex.h5" \
        --val-data "${project_root}/test_simulation_ex.h5" \
        --output "${project_root}/outputs/paper/ablations" \
        --epochs 300 \
        --early-stopping-patience 20 \
        --batch-size 256 \
        --num-workers 4 \
        --seed "${seed}" \
        "${resume_args[@]}"
done
