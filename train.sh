#!/bin/bash

export CUDA_VISIBLE_DEVICES=0

python main_fastmri.py \
  --config=configs/ve/fastmri_knee_320_ncsnpp_continuous_local.py \
  --eval_folder=eval/fastmri_knee_320_local \
  --mode='train' \
  --workdir=workdir/fastmri_knee_320_local