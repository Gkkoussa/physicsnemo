#!/bin/bash
#SBATCH --job-name=train_transolver_diffusion
#SBATCH --output=job_logs/train_diffusion%j.log
#SBATCH --nodes=1
#SBATCH --partition=spgpu2
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --time=24:00:00
#SBATCH --mem=130G
#SBATCH --gres=gpu:1
#SBATCH --account=jjparkcv_owned1

source ~/.bashrc
module load gcc/11
module load cuda/12.8.1
conda activate nemo

# Optional: if TransformerEngine import causes issues on this node, uncomment:
# export PHYSICSNEMO_DISABLE_TE=1

# Optional: ensure correct working dir
cd /gpfs/accounts/jjparkcv_root/jjparkcv0/koussa/nemo/physicsnemo/examples/cfd/external_aerodynamics/transformer_models

torchrun --standalone --nproc_per_node=1 src/train_diffusion.py \
  --config-name transolver_surface_diffusion \
  run_id=surface/diffusion_x0pred \
  data.train.data_path=./drivaer_data.processed.surface/train \
  data.val.data_path=./drivaer_data.processed.surface/val

