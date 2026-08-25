#!/bin/bash

set -euo pipefail

project_root="/hpcfile/users/006248/projects/constellid_experiments"
mkdir -p "${project_root}/logs" "${project_root}/jobs"

conditions=("$@")
if [ "${#conditions[@]}" -eq 0 ]; then
    conditions=(scratch pretrained)
fi

for condition in "${conditions[@]}"; do
    job_file="${project_root}/jobs/pretraining_${condition}.sh"
    {
        echo '#!/bin/bash'
        echo "#JSUB -J constell_pre_${condition}"
        echo '#JSUB -q gpu'
        # gpu06 is the A40 host verified to support the CUDA 12.4 environment.
        echo '#JSUB -m gpu06'
        echo '#JSUB -n 4'
        echo '#JSUB -gpgpu 1'
        echo '#JSUB -M 32768'
        echo '#JSUB -W 24:00'
        echo "#JSUB -o ${project_root}/logs/pretraining_${condition}_%J.out"
        echo "#JSUB -e ${project_root}/logs/pretraining_${condition}_%J.err"
        echo "#JSUB -cwd ${project_root}"
        printf '%q %q\n' \
            "${project_root}/scripts/hpc/run_pretraining_condition.sh" \
            "${condition}"
    } > "${job_file}"
    jsub < "${job_file}"
done
