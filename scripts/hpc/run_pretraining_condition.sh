#!/bin/bash
# Run real-data training with or without simulated pretraining across five seeds.

set -euo pipefail

if [ "$#" -ne 1 ] || { [ "$1" != "pretrained" ] && [ "$1" != "scratch" ]; }; then
    echo "usage: $0 {pretrained|scratch}" >&2
    exit 2
fi

condition="$1"
project_root="/hpcfile/users/006248/projects/constellid_experiments"
python_bin="/hpcfile/users/006248/micromamba/envs/FishIDNet_copy/bin/python"
export PYTHONPATH="${project_root}/src:${project_root}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"

pretrained_args=()
if [ "${condition}" = "pretrained" ]; then
    pretrained_args=(
        --pretrained-backbone
        "${project_root}/pretrained_simulation.ckpt"
    )
fi

for seed in 42 43 44 45 46; do
    resume_args=()
    last_checkpoint="${project_root}/outputs/paper/pretraining/${condition}/seed_${seed}/checkpoints/last.pt"
    if [ -f "${last_checkpoint}" ]; then
        resume_args=(--resume-checkpoint "${last_checkpoint}")
        pretrained_args=()
    fi
    "${python_bin}" -m experiments.ablations.pretraining \
        --train-data "${project_root}/train_1.h5" \
        --val-data "${project_root}/test_1.h5" \
        --num-classes 649 \
        --seed "${seed}" \
        --output "${project_root}/outputs/paper/pretraining" \
        --epochs 300 \
        --early-stopping-patience 20 \
        --batch-size 256 \
        --num-workers 4 \
        "${pretrained_args[@]}" \
        "${resume_args[@]}"
done
