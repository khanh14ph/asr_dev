#!/bin/bash
#SBATCH --job-name=job-info
#SBATCH --account=mpcs52018
#SBATCH --partition=caslake
#SBATCH --time=06:00:00
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --mem=80G
#SBATCH --output=/scratch/midway3/khanhnd/Advanced_architecture/project-1-spring-2026-khanh14ph/slurm/%j.%N.stdout
#SBATCH --error=/scratch/midway3/khanhnd/Advanced_architecture/project-1-spring-2026-khanh14ph/slurm/%j.%N.stderr
#SBATCH --chdir=/scratch/midway3/khanhnd/Advanced_architecture/project-1-spring-2026-khanh14ph/

source /scratch/midway3/khanhnd/miniconda3/bin/activate
conda activate nemo
python /scratch/midway3/khanhnd/data/metadata/merge.py