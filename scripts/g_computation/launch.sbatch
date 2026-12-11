#!/bin/bash
#SBATCH --job-name=s4_gcomp
#SBATCH --cpus-per-task=1
#SBATCH --mem=12G
#SBATCH --time=12:00:00
set -euo pipefail

run="${1:?Supply the prepared run directory}"
task="${SLURM_ARRAY_TASK_ID:?Submit as a Slurm job array}"
runtime="$run/runtime/$task"
mkdir -p "$runtime/tmp" "$runtime/cache"
export TMPDIR="$runtime/tmp" XDG_CACHE_HOME="$runtime/cache" MPLCONFIGDIR="$runtime/cache"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 MPLBACKEND=Agg
exec "${GCOMP_PYTHON:-python}" -B -u "$run/bootstrap.py" task "$task"
