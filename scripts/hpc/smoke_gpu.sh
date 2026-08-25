#!/bin/bash
#JSUB -J constell_smoke
#JSUB -q gpu
#JSUB -n 1
#JSUB -gpgpu 1
#JSUB -M 8192
#JSUB -W 00:10
#JSUB -o /hpcfile/users/006248/projects/constellid_experiments/logs/smoke_%J.out
#JSUB -e /hpcfile/users/006248/projects/constellid_experiments/logs/smoke_%J.err
#JSUB -cwd /hpcfile/users/006248/projects/constellid_experiments

set -euo pipefail
root="/hpcfile/users/006248/projects/constellid_experiments"
export PYTHONPATH="${root}/src:${root}"
python_bin="/hpcfile/users/006248/micromamba/envs/FishIDNet_copy/bin/python"

"${python_bin}" -c 'import torch; from experiments.ablations.operators import build_backbone; print(torch.cuda.is_available(), torch.cuda.get_device_name(0)); model=build_backbone("edgegatv2").cuda(); print(model(torch.randn(2,16,2,device="cuda"))[0].shape)'
