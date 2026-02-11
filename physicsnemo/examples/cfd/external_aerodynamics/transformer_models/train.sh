#!/bin/bash
#SBATCH --job-name=train_transolver
#SBATCH --output=job_logs/train%j.log
#SBATCH --nodes=1
#SBATCH --partition=spgpu2
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --time=12:00:00
#SBATCH --mem=240G
#SBATCH --gres=gpu:1
#SBATCH --account=jjparkcv_owned1

source ~/.bashrc
module load gcc/11
module load cuda/12.8.1
conda activate nemo

# Optional: ensure correct working dir
cd /gpfs/accounts/jjparkcv_root/jjparkcv0/koussa/nemo/physicsnemo/examples/cfd/external_aerodynamics/transformer_models

torchrun --standalone --nproc_per_node=1 src/train.py \
  --config-name transolver_surface \
  run_id=surface/batched \
  data.train.data_path=./drivaer_data.processed.surface/train \
  data.val.data_path=./drivaer_data.processed.surface/val