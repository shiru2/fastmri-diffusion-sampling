# coding=utf-8
"""Training NCSN++ on FastMRI knee - Paper Reproduction for 8GB GPU"""

from configs.default_lsun_configs import get_default_configs


def get_config():
  config = get_default_configs()
  
  # ========== TRAINING CONFIGURATION (8GB GPU対応) ==========
  training = config.training
  training.sde = 'vesde'
  training.continuous = True
  training.batch_size = 4  # 8GB GPUに合わせて調整
  training.epochs = 100  # 論文より少ないが実用的
  training.log_freq = 50
  training.eval_freq = 1000  
  training.snapshot_freq = 10000  
  training.snapshot_freq_for_preemption = 5000
  training.snapshot_sampling = True  
  training.likelihood_weighting = False
  training.reduce_mean = False
  
  # ========== SAMPLING CONFIGURATION ==========
  sampling = config.sampling
  sampling.method = 'pc'
  sampling.predictor = 'reverse_diffusion'
  sampling.corrector = 'langevin'
  sampling.n_steps_each = 1
  sampling.noise_removal = True
  sampling.probability_flow = False
  sampling.snr = 0.16

  # ========== DATA CONFIGURATION ==========
  data = config.data
  data.dataset = 'fastmri_knee'
  data.root = './data/fastmri/fastmri_processed'
  data.image_size = 320
  data.num_channels = 1
  data.is_multi = False
  data.is_complex = False
  data.centered = False
  data.random_flip = True
  data.uniform_dequantization = False
  
  # ========== MODEL CONFIGURATION (8GB GPU対応の論文準拠) ==========
  model = config.model
  model.name = 'ncsnpp'
  model.scale_by_sigma = True
  model.ema_rate = 0.9999  # 論文準拠
  model.normalization = 'GroupNorm'
  model.nonlinearity = 'swish'
  model.nf = 96  # 64と128の中間（8GBメモリに最適化）
  model.ch_mult = (1, 1, 2, 2, 2)  # 論文より少し浅く調整
  model.num_res_blocks = 3  # 論文の4→3に調整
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
  model.dropout = 0.1  # 論文準拠
  model.sigma_min = 0.01
  model.sigma_max = 378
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
  evaluate.batch_size = 4  # メモリ制約
  evaluate.enable_sampling = True
  evaluate.num_samples = 10000  # 削減
  evaluate.enable_loss = True
  evaluate.enable_bpd = False

  config.seed = 42
  return config