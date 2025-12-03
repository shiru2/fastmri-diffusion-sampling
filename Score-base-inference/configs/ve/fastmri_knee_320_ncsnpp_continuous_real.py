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
"""Training NCSN++ on fastmri knee with VE SDE - Real Data Configuration"""

from configs.default_lsun_configs import get_default_configs


def get_config():
  config = get_default_configs()
  # training
  training = config.training
  training.sde = 'vesde'
  training.continuous = True
  training.batch_size = 4  # メモリ制約に応じて調整
  training.epochs = 10  # 実データでの学習（時間制約により10エポック）
  training.log_freq = 50  # ログ出力頻度
  training.snapshot_freq = 10000  # チェックポイント保存頻度
  training.snapshot_sampling = False  # 学習中のサンプリングを無効化（高速化）
  training.eval_freq = 500  # 評価頻度

  # sampling
  sampling = config.sampling
  sampling.method = 'pc'
  sampling.predictor = 'reverse_diffusion'
  sampling.corrector = 'langevin'

  # data - 実際のデータセットを指定
  data = config.data
  data.dataset = 'fastmri_knee'
  data.root = './data/fastmri/fastmri_processed'  # 実際のデータパス（npyファイル）
  data.image_size = 320
  data.is_multi = False
  data.is_complex = False  # 複素数値は振幅に変換して使用
  
  # model
  model = config.model
  model.name = 'ncsnpp'
  model.scale_by_sigma = True
  model.ema_rate = 0.999
  model.normalization = 'GroupNorm'
  model.nonlinearity = 'swish'
  model.nf = 64  # ベース特徴数
  model.ch_mult = (1, 2, 2, 2)
  model.num_res_blocks = 2  # メモリ制約により削減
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
  model.init_scale = 0.
  model.fourier_scale = 16
  model.conv_size = 3

  return config