# coding=utf-8
# Copyright 2020 The Google Research Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

# Lint as: python3
"""Training NCSN++ on FastMRI knee with VE SDE - Paper Reproduction Configuration"""

from configs.default_lsun_configs import get_default_configs


def get_config():
  config = get_default_configs()
  
  # ========== TRAINING CONFIGURATION (論文準拠) ==========
  training = config.training
  training.sde = 'vesde'
  training.continuous = True
  training.batch_size = 8  # 論文では8-16が一般的
  training.epochs = 300  # 論文では数百エポック
  training.log_freq = 50
  training.eval_freq = 1000  # 評価頻度
  training.snapshot_freq = 10000  # チェックポイント保存頻度
  training.snapshot_freq_for_preemption = 5000
  training.snapshot_sampling = True  # 論文では有効
  training.likelihood_weighting = False
  training.reduce_mean = False
  
  # ========== SAMPLING CONFIGURATION ==========
  sampling = config.sampling
  sampling.method = 'pc'  # Predictor-Corrector
  sampling.predictor = 'reverse_diffusion'
  sampling.corrector = 'langevin'
  sampling.n_steps_each = 1
  sampling.noise_removal = True
  sampling.probability_flow = False
  sampling.snr = 0.16  # 論文での推奨値

  # ========== DATA CONFIGURATION ==========
  data = config.data
  data.dataset = 'fastmri_knee'
  data.root = './data/fastmri/fastmri_processed'  # 実データセット
  data.image_size = 320
  data.num_channels = 1
  data.is_multi = False
  data.is_complex = False
  data.centered = False
  data.random_flip = True  # データ拡張
  data.uniform_dequantization = False
  
  # ========== MODEL CONFIGURATION (論文準拠のフルモデル) ==========
  model = config.model
  model.name = 'ncsnpp'
  model.scale_by_sigma = True
  model.ema_rate = 0.9999  # 論文では0.9999
  model.normalization = 'GroupNorm'
  model.nonlinearity = 'swish'
  model.nf = 128  # 論文準拠（64→128）
  model.ch_mult = (1, 1, 2, 2, 2, 2)  # 論文準拠の深いアーキテクチャ
  model.num_res_blocks = 4  # 論文準拠（2→4）
  model.attn_resolutions = (16,)
  model.resamp_with_conv = True
  model.conditional = True
  model.fir = True
  model.fir_kernel = [1, 3, 3, 1]
  model.skip_rescale = True
  model.resblock_type = 'biggan'
  model.progressive = 'none'
  model.progressive_input = 'residual'
  model.progressive_combine = 'sum'
  model.attention_type = 'ddpm'
  model.embedding_type = 'fourier'
  model.init_scale = 0.
  model.fourier_scale = 16
  model.conv_size = 3
  model.dropout = 0.1  # 論文では0.1
  model.sigma_min = 0.01
  model.sigma_max = 378  # FastMRIに最適化された値
  model.num_scales = 2000

  # ========== OPTIMIZATION CONFIGURATION ==========
  optim = config.optim
  optim.optimizer = 'Adam'
  optim.lr = 2e-4
  optim.beta1 = 0.9
  optim.eps = 1e-8
  optim.warmup = 5000
  optim.grad_clip = 1.0
  optim.weight_decay = 0

  # ========== EVALUATION CONFIGURATION ==========
  config.eval = evaluate = config.eval
  evaluate.batch_size = 8
  evaluate.enable_sampling = True
  evaluate.num_samples = 50000
  evaluate.enable_loss = True
  evaluate.enable_bpd = False
  evaluate.bpd_dataset = 'test'

  # その他
  config.seed = 42

  return config