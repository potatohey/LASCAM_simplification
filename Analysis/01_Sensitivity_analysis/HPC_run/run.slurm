#!/bin/bash
#SBATCH -p sapphire
#SBATCH --job-name="RedoGSA"
#SBATCH --time=10:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=64G
#SBATCH --array=1-7

module load GCCcore/11.3.0
module load Python/3.10.4

# Pass array index to Python
source ~/salib_env/bin/activate
export slurm_task=${SLURM_ARRAY_TASK_ID}

python SAlib_HPC.py