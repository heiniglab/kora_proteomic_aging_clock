#!/bin/bash
#SBATCH -J cv_KORA_years # Job name
#SBATCH -p gpu_p                   # Partition/queue names
#SBATCH --qos=gpu_normal  
#SBATCH --gres=gpu:1
#SBATCH -c 20 # cpus per task

#SBATCH --mem=128G
#SBATCH --time 1-00:00:00

#SBATCH -o 'slurm/logs/cv_KORA_years_output_%j.log' # output
#SBATCH -e 'slurm/logs/cv_KORA_years_error_%j.log' # error 
#SBATCH --mail-user=sophie.pusch@helmholtz-munich.de
#SBATCH --mail-type=END
#SBATCH --mail-type=BEGIN
#SBATCH --mail-type=FAIL
#SBATCH --nice=10000

cd "${SLURM_SUBMIT_DIR:?Submit from the project root}" || exit 1
source ~/.bashrc
conda activate neural_network_env

python3 scripts/train_and_tune.py --config "users/sophie/configs/KORA_fixed_CV_years.yaml"



