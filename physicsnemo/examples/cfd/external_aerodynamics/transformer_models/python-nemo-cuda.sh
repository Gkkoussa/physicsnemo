#!/bin/bash
module load cuda/12.8.1
source ~/.bashrc
conda activate nemo
exec python "$@"