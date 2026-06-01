#!/bin/bash
#SBATCH --mail-user=khanhnd@cs.uchicago.edu
#SBATCH --job-name=hybrid-ray-single
#SBATCH --account=mpcs52018
#SBATCH --partition=gpu
#SBATCH --gres=gpu:2
#SBATCH --time=24:00:00
#SBATCH --constraint=a100
#SBATCH --cpus-per-task=16
#SBATCH --mem=200G
#SBATCH --output=/scratch/midway3/khanhnd/asr_dev/slurm/%j.%N.stdout
#SBATCH --error=/scratch/midway3/khanhnd/asr_dev/slurm/%j.%N.stdin
source /scratch/midway3/khanhnd/miniconda3/bin/activate
conda activate nemo
NEMO_DIR='/scratch/midway3/khanhnd/NeMo'
nvidia-smi
python $NEMO_DIR/examples/asr/speech_to_text_finetune.py \
        --config-path="/scratch/midway3/khanhnd/asr_dev/" --config-name=conformer \
        +init_from_nemo_model=/scratch/midway3/khanhnd/asr_dev/nemo_model.nemo \
        ++model.optim.sched.d_model=1024 \
        ++trainer.precision=bf16 \
        ++model.optim.name="adamw" \
        ++model.optim.lr=0.1 \
        ++model.optim.weight_decay=0.001 \
        ++model.optim.sched.warmup_steps=100 \
