#!/bin/bash
#SBATCH -J KORA_cohort_tune_0_combi_S4_FF4_final_CV # Job name
#SBATCH -p gpu_p                   # Partition/queue names
#SBATCH --qos=gpu_normal  # gpu_preemptible has higher max. normally use gpu_normal (max time 1 day)
#SBATCH --gres=gpu:1
#SBATCH -c 20 # cpus per task

#SBATCH --mem=128G
#SBATCH --time 1-00:00:00 # max 3 days

#SBATCH -o 'slurm/logs/KORA_cohort_tune_0_combi_S4_FF4_final_CV_output_%j.log' # output
#SBATCH -e 'slurm/logs/KORA_cohort_tune_0_combi_S4_FF4_final_CV_error_%j.log' # error 
#SBATCH --mail-user=sophie.pusch@helmholtz-munich.de
#SBATCH --mail-type=END
#SBATCH --mail-type=BEGIN
#SBATCH --mail-type=FAIL
#SBATCH --nice=10000

cd "${SLURM_SUBMIT_DIR:?Submit from the project root}" || exit 1
source ~/.bashrc
conda activate neural_network_env

python3 scripts/train_and_tune.py --config "users/sophie/cohort_clock_configs/KORA_cohort_tune_0_combi_S4_FF4_final_CV.yaml"
    