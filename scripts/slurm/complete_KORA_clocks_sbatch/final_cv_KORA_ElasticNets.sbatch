#!/bin/bash
#SBATCH -J final_CV_KORA_ElasticNets # Job name
#SBATCH -p cpu_p                   # Partition/queue names
#SBATCH --qos=cpu_normal  
#SBATCH -c 20 # cpus per task

#SBATCH --mem=128G
#SBATCH --time 1-00:00:00 

#SBATCH -o 'slurm/logs/final_CV_KORA_ElasticNets_output_%j.log' # output
#SBATCH -e 'slurm/logs/final_CV_KORA_ElasticNets_error_%j.log' # error 
#SBATCH --mail-user=sophie.pusch@helmholtz-munich.de
#SBATCH --mail-type=END
#SBATCH --mail-type=BEGIN
#SBATCH --mail-type=FAIL
#SBATCH --nice=10000

cd "${SLURM_SUBMIT_DIR:?Submit from the project root}" || exit 1
source ~/.bashrc
conda activate neural_network_env

python3 -u scripts/train_and_tune.py --config "users/sophie/configs/KORA_ElasticNet_final_cv_years_0.yaml"
