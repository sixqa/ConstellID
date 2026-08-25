#!/bin/bash
# Submit one GPU job per variant; every job runs five seeds sequentially.

set -euo pipefail

project_root="/hpcfile/users/006248/projects/constellid_experiments"
runner="${project_root}/scripts/hpc/run_ablation_variant.sh"
mkdir -p "${project_root}/logs"

if [ "$#" -gt 0 ]; then
    variants=("$@")
else
    variants=(
        edgegatv2
        no_relative_key
        uniform_attention
        neighbor_value
        static_second_graph
        mean_pool
        edgeconv
        gatv2
        dgcnn
        pointnet
    )
fi

for variant in "${variants[@]}"; do
    job_file="${project_root}/jobs/${variant}.sh"
    mkdir -p "$(dirname "${job_file}")"
    {
        echo '#!/bin/bash'
        echo "#JSUB -J constell_${variant}"
        echo '#JSUB -q gpu'
        # gpu06 is the A40 host verified to support the CUDA 12.4 environment.
        echo '#JSUB -m gpu06'
        echo '#JSUB -n 4'
        echo '#JSUB -gpgpu 1'
        echo '#JSUB -M 32768'
        echo '#JSUB -W 12:00'
        echo "#JSUB -o ${project_root}/logs/${variant}_%J.out"
        echo "#JSUB -e ${project_root}/logs/${variant}_%J.err"
        echo "#JSUB -cwd ${project_root}"
        printf '%q %q\n' "${runner}" "${variant}"
    } > "${job_file}"
    jsub < "${job_file}"
done
