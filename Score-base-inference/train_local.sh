#!/bin/bash

# Score-based Diffusion Model Training Script
# ローカル環境用の学習スクリプト

# GPU設定（使用するGPU番号を指定）
export CUDA_VISIBLE_DEVICES=0

# 学習実行
python main_fastmri.py \
  --config=configs/ve/fastmri_knee_320_ncsnpp_continuous_local.py \
  --eval_folder=eval/fastmri_knee_320_local \
  --mode='train' \
  --workdir=workdir/fastmri_knee_320_local
