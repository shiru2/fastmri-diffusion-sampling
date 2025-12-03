# Score-based Diffusion Model 理論と数式詳説

このドキュメントでは、Score-based Diffusion Modelの数学的基礎、学習メカニズム、および実装の詳細を解説します。

---

## 目次

1. [概要と参考文献](#概要と参考文献)
2. [重要な用語の整理](#重要な用語の整理)
3. [確率微分方程式（SDE）の基礎](#確率微分方程式sdeの基礎)
4. [Score Function とは](#score-function-とは)
5. [Forward Diffusion Process](#forward-diffusion-process)
6. [Reverse Diffusion Process](#reverse-diffusion-process)
7. [Training: Score Matching による学習](#training-score-matching-による学習)
8. [Sampling: サンプリングアルゴリズム](#sampling-サンプリングアルゴリズム)
9. [Inference: MRI画像再構成への応用](#inference-mri画像再構成への応用)
10. [実装の詳細](#実装の詳細)

---

## 重要な用語の整理

Diffusion Modelでは、**Training（学習）**、**Sampling（サンプリング）**、**Inference（推論）**という異なる概念があります。これらを正確に区別することが重要です。

### Training（学習）とは

**Training（学習）** = モデルのパラメータを最適化する段階

```
入力: 訓練データ（クリーンな画像）
処理: Score matching損失を最小化
出力: 学習済みスコア関数 s_θ(x, t)
```

**具体的な処理**:
1. データセットからミニバッチをサンプリング
2. ランダムに時刻tとノイズεをサンプリング
3. ノイズ付加: x_t = x_0 + σ(t)ε
4. スコア予測: s_θ(x_t, t)
5. 損失計算: L = ||s_θ(x_t, t) * σ(t) + ε||²
6. 勾配降下でパラメータθを更新

**コード例**:
```python
# Training（学習）
python main_fastmri.py --mode=train --config=... --workdir=...
```

### Sampling（サンプリング）とは

**Sampling（サンプリング）** = 学習済みモデルを使ってランダムノイズから画像を生成する段階

```
入力: ランダムノイズ x_T ~ N(0, σ_max² I)
処理: Reverse diffusion（逆拡散プロセス）
出力: 生成された画像 x_0
```

**具体的な処理**:
1. 純粋なノイズから開始
2. 時刻 T → 0 へ向かって逆向きに進む
3. 各ステップで：
   - Predictor: 逆SDEソルバー
   - Corrector: Langevin dynamics
4. 最終的にクリーンな画像を得る

**別名**:
- Generation（生成）
- Reverse diffusion（逆拡散）
- Denoising process（ノイズ除去プロセス）

**コード例**:
```python
# Sampling（サンプリング）
sampling_fn = sampling.get_sampling_fn(config, sde, shape, ...)
sample = sampling_fn(score_model)
```

### Inference（推論）とは

**Inference（推論）** = 学習済みモデルを実際のタスクに適用する段階

```
入力: タスク固有のデータ（例: アンダーサンプリングされたMRIデータ）
処理: Conditional sampling + Data consistency
出力: タスクの結果（例: 再構成されたMRI画像）
```

**Samplingとの違い**:
- **Sampling**: 無条件生成（ランダムに新しい画像を生成）
- **Inference**: 条件付き生成（特定の条件・制約の下で画像を生成）

**MRIでのInference**:
1. Samplingプロセスを実行
2. 各ステップでdata consistency投影を追加
3. 測定データy と整合性のある画像を生成

**コード例**:
```python
# Inference（推論） - MRI画像再構成
python inference_single-coil.py
python inference_multi-coil_SSOS.py
```

### 用語対照表

| 日本語 | 英語 | 説明 | このプロジェクトでの用途 |
|--------|------|------|------------------------|
| 学習 | Training | モデルパラメータの最適化 | `main_fastmri.py --mode=train` |
| サンプリング | Sampling | ノイズから画像を生成 | `sampling.py` 内の関数 |
| 推論 | Inference | 実際のタスク実行 | `inference_*.py` スクリプト |
| 順拡散 | Forward diffusion | ノイズ付加プロセス | Trainingで使用 |
| 逆拡散 | Reverse diffusion | ノイズ除去プロセス | SamplingとInferenceで使用 |
| 生成 | Generation | 新しいデータを作る | Samplingの別名 |

### プロセス全体の流れ

```
┌─────────────────────────────────────────────────────────────┐
│                  Diffusion Model の全体像                    │
└─────────────────────────────────────────────────────────────┘

[Phase 1: Training（学習）]
┌──────────────┐
│ 訓練データ   │
│  x_0 (画像)  │
└──────┬───────┘
       │
       ▼
┌──────────────────────────────┐
│ Forward diffusion            │
│ x_0 → x_t (ノイズ付加)       │
└──────┬───────────────────────┘
       │
       ▼
┌──────────────────────────────┐
│ Score matching               │
│ s_θ(x_t, t) を学習           │
└──────┬───────────────────────┘
       │
       ▼
┌──────────────┐
│ 学習済みモデル │
│    s_θ        │
└──────┬───────┘
       │
       └─────────┬─────────────────────┐
                 │                     │
                 ▼                     ▼
    [Phase 2: Sampling]    [Phase 3: Inference]
    （無条件生成）          （条件付き生成）
                 │                     │
    ┌────────────▼────────┐  ┌────────▼──────────┐
    │ x_T ~ N(0, σ²I)     │  │ x_T ~ N(0, σ²I)   │
    │ (ランダムノイズ)     │  │ + 測定データ y     │
    └────────────┬────────┘  └────────┬──────────┘
                 │                     │
                 ▼                     ▼
    ┌────────────────────┐  ┌─────────────────────┐
    │ Reverse diffusion  │  │ Reverse diffusion   │
    │ x_T → x_0          │  │ + Data consistency  │
    └────────────┬───────┘  └─────────┬───────────┘
                 │                     │
                 ▼                     ▼
    ┌────────────────────┐  ┌─────────────────────┐
    │ 新しい画像 x_0      │  │ 再構成画像 x_0      │
    │ (生成画像)          │  │ (タスク結果)        │
    └────────────────────┘  └─────────────────────┘
```

### よくある誤解

❌ **誤り**: 「Diffusionモデルの学習はサンプリングと呼ぶ」
✅ **正しい**: 「学習はTraining、画像生成がSampling」

❌ **誤り**: 「SamplingとInferenceは同じ」
✅ **正しい**: 「Samplingは無条件、Inferenceは条件付き（タスク固有の制約あり）」

❌ **誤り**: 「Forward diffusionがSampling」
✅ **正しい**: 「Forward diffusionはTrainingで使用、Samplingは**Reverse** diffusion」

### このドキュメントでの用語使用

以降のセクションでは、以下のように用語を使い分けます：

- **Training**: モデルパラメータの学習（Section 7）
- **Sampling**: 学習済みモデルでの画像生成（Section 8）
- **Inference**: MRI再構成などの実タスク（Section 9）

---

## 概要と参考文献

### このプロジェクトについて

このプロジェクトは **Score-based Diffusion Model** を用いて加速MRI画像再構成を行います。

**論文**:
- "Score-based diffusion models for accelerated MRI"
- 著者: Hyungjin Chung and Jong Chul Ye
- 掲載: Medical Image Analysis 2022
- arXiv: [2110.05243](https://arxiv.org/abs/2110.05243)

### 参考実装

このコードは以下のリポジトリをベースに開発されています：

**メインリポジトリ**:
- **score-MRI**: https://github.com/hyungjin-chung/score-MRI
  - 公式実装（MRI特化）

**ベース実装**:
- **score_sde_pytorch**: https://github.com/yang-song/score_sde_pytorch
  - Yang Song氏による汎用Score-based SDE実装
  - 元論文: "Score-Based Generative Modeling through Stochastic Differential Equations" (ICLR 2021)

**関連手法**:
- **NCSN (Noise Conditional Score Network)**: https://github.com/ermongroup/ncsn
- **NCSNv2**: https://github.com/ermongroup/ncsnv2
- **Diffusion Models (Ho et al.)**: https://github.com/hojonathanho/diffusion

**その他の参考**:
- **EMA (Exponential Moving Average)**: https://github.com/fadel/pytorch_ema
- **StyleGAN2 operations**: https://github.com/NVlabs/stylegan2
  - Up/downsampling と fused operations

---

## 確率微分方程式（SDE）の基礎

### SDE とは

**確率微分方程式 (Stochastic Differential Equation)** は、ランダム性を含む微分方程式です。

一般形式:
```
dx = f(x, t)dt + g(t)dw
```

ここで:
- `x(t)`: 時刻tでの状態（画像）
- `f(x, t)`: **ドリフト係数** (drift coefficient)
- `g(t)`: **拡散係数** (diffusion coefficient)
- `dw`: **ウィーナー過程** (Wiener process / ブラウン運動)
- `t ∈ [0, T]`: 時間

### 直感的理解

SDEは「確定的な変化（ドリフト）」と「ランダムな変化（拡散）」の組み合わせです：

```
新しい状態 = 現在の状態 + 決定論的変化 + ランダムノイズ
```

---

## Score Function とは

### 定義

**Score function** は、確率分布の対数勾配です：

```
s_θ(x, t) ≈ ∇_x log p_t(x)
```

ここで:
- `p_t(x)`: 時刻tでのデータ分布
- `∇_x`: xに関する勾配
- `s_θ`: ニューラルネットワークでパラメータ化されたスコア関数

### 直感的理解

スコア関数は「データ密度が高い方向を指すベクトル場」です：

- **正の勾配**: 確率密度が増加する方向
- **ゼロ**: 確率密度の極大点（モード）
- **負の勾配**: 確率密度が減少する方向

### なぜスコア関数を学習するのか？

1. **正規化不要**: 確率分布そのものを学習するには正規化定数（分配関数）の計算が必要だが、スコア関数は不要
2. **生成が容易**: スコアに従って移動すれば、高確率領域（リアルな画像）に到達できる
3. **柔軟性**: 任意の複雑な分布を表現可能

---

## Forward Diffusion Process

### プロセスの概要

クリーンな画像 `x_0` から始めて、徐々にノイズを付加していきます：

```
x_0 → x_{t_1} → x_{t_2} → ... → x_T
```

最終的に `x_T` はほぼ純粋なガウスノイズになります。

### VESDE (Variance Exploding SDE)

このプロジェクトでは **VESDE** を使用しています。

**SDE定義**:
```
dx = sqrt(d[σ²(t)]/dt) dw
```

より具体的に:
```
dx = σ(t) * sqrt(2 * d[log σ(t)]/dt) dw
```

**実装** (`sde_lib.py:131-136`):
```python
def sde(self, x, t):
    sigma = self.sigma_min * (self.sigma_max / self.sigma_min) ** t
    drift = torch.zeros_like(x)  # ドリフトは0
    diffusion = sigma * torch.sqrt(torch.tensor(
        2 * (np.log(self.sigma_max) - np.log(self.sigma_min))
    ))
    return drift, diffusion
```

**特徴**:
- **ドリフト項が0**: `f(x, t) = 0`
- **拡散項のみ**: ノイズレベルが指数的に増加
- **分散が爆発的に増加**: Variance "Exploding"

### ノイズスケジュール

時刻 `t ∈ [0, 1]` に対して、ノイズレベル `σ(t)` は：

```
σ(t) = σ_min * (σ_max / σ_min)^t
```

**デフォルト値**:
- `σ_min = 0.01`: 最小ノイズレベル
- `σ_max = 50`: 最大ノイズレベル

**時間経過**:
```
t = 0:    σ = 0.01   (ほぼクリーン)
t = 0.5:  σ ≈ 7.07   (中程度のノイズ)
t = 1:    σ = 50     (ほぼ完全なノイズ)
```

### Marginal Distribution

時刻 `t` での条件付き分布 `p_t(x_t | x_0)` は：

```
p_t(x_t | x_0) = N(x_t; x_0, σ²(t)I)
```

つまり:
```
x_t = x_0 + σ(t) * ε,    ε ~ N(0, I)
```

**実装** (`sde_lib.py:138-141`):
```python
def marginal_prob(self, x, t):
    std = self.sigma_min * (self.sigma_max / self.sigma_min) ** t
    mean = x  # VESDeでは平均は変化しない
    return mean, std
```

---

## Reverse Diffusion Process

### 概要

Forward processの逆を辿ることで、ノイズから画像を生成します：

```
x_T (ノイズ) → x_{t_{n-1}} → ... → x_{t_1} → x_0 (画像)
```

### Reverse SDE

Forward SDE:
```
dx = f(x, t)dt + g(t)dw
```

の逆は：

```
dx = [f(x, t) - g²(t) ∇_x log p_t(x)] dt + g(t) d𝐰̄
```

ここで:
- `d𝐰̄`: 逆向きのウィーナー過程
- `∇_x log p_t(x)`: **スコア関数**（これを学習する！）

### VESDeでの逆プロセス

VESDE (`f = 0`) の場合:

```
dx = -g²(t) ∇_x log p_t(x) dt + g(t) d𝐰̄
```

さらに展開:
```
dx = -σ²(t) * 2 * (log σ_max - log σ_min) * ∇_x log p_t(x) dt + σ(t) * sqrt(2 * (log σ_max - log σ_min)) d𝐰̄
```

**実装** (`sde_lib.py:93-100`):
```python
def sde(self, x, t):
    """Reverse-time SDEのドリフトと拡散"""
    drift, diffusion = sde_fn(x, t)  # forward SDE
    score = score_fn(x, t)           # スコア関数（学習済み）

    # Reverse drift
    drift = drift - diffusion[:, None, None, None] ** 2 * score

    # Reverse diffusion (ODEの場合は0)
    diffusion = 0. if self.probability_flow else diffusion

    return drift, diffusion
```

### Probability Flow ODE

SDEの代わりに、決定論的なODE（常微分方程式）でもサンプリング可能です：

```
dx = [f(x, t) - (1/2) g²(t) ∇_x log p_t(x)] dt
```

利点：
- **決定論的**: 同じ初期値から同じ結果
- **高速**: ノイズ項がないため、より大きなステップサイズ可能
- **exact likelihood計算が可能**

---

## Training: Score Matching による学習

このセクションでは、**Training（学習）フェーズ**について説明します。目的は、スコア関数 `s_θ(x, t)` を学習することです。

### 目標

スコア関数 `s_θ(x, t) ≈ ∇_x log p_t(x)` を学習したい。

### Denoising Score Matching

**元論文**: "A Connection Between Score Matching and Denoising Autoencoders" (Pascal Vincent, 2011)

ノイズを付加したデータから、元のノイズを推定することで、スコアを学習できます。

### 損失関数

**基本形**:
```
L_t = E_{x_0, ε} [ λ(t) || s_θ(x_t, t) - ∇_x log p_t(x_t | x_0) ||² ]
```

ここで:
- `x_t = x_0 + σ(t)ε`: ノイズ付加データ
- `ε ~ N(0, I)`: 標準ガウスノイズ
- `λ(t)`: 時刻依存の重み

### スコアの真値

`p_t(x_t | x_0) = N(x_t; x_0, σ²(t)I)` より：

```
∇_x log p_t(x_t | x_0) = -(x_t - x_0) / σ²(t) = -ε / σ(t)
```

### 実用的な損失関数

**標準的なScore Matching損失**:
```
L = E_{x_0, ε, t} [ || s_θ(x_t, t) * σ(t) + ε ||² ]
```

つまり:
```
s_θ(x_t, t) ≈ -ε / σ(t)
```

**Likelihood Weighting損失** (より安定):
```
L = E_{x_0, ε, t} [ g²(t) || s_θ(x_t, t) + ε / σ(t) ||² ]
```

### 実装

**損失関数** (`losses.py:58-100`):

```python
def get_sde_loss_fn(sde, train, reduce_mean=True, continuous=True,
                     likelihood_weighting=True, eps=1e-5):
    """Score matching損失関数"""

    def loss_fn(model, batch):
        # 1. ランダムな時刻をサンプリング
        t = torch.rand(batch.shape[0], device=batch.device) * (sde.T - eps) + eps

        # 2. ガウスノイズをサンプリング
        z = torch.randn_like(batch)  # ε ~ N(0, I)

        # 3. ノイズ付加データを生成
        mean, std = sde.marginal_prob(batch, t)  # x_0, σ(t)
        perturbed_data = mean + std[:, None, None, None] * z  # x_t = x_0 + σ*ε

        # 4. モデルでスコアを予測
        score = score_fn(perturbed_data, t)  # s_θ(x_t, t)

        # 5. 損失計算
        if not likelihood_weighting:
            # 標準的な損失: || s_θ * σ + ε ||²
            losses = torch.square(score * std[:, None, None, None] + z)
        else:
            # Likelihood weighting: g² || s_θ + ε/σ ||²
            g2 = sde.sde(torch.zeros_like(batch), t)[1] ** 2
            losses = torch.square(score + z / std[:, None, None, None]) * g2

        loss = torch.mean(losses)
        return loss

    return loss_fn
```

### Training アルゴリズム（完全版）

```
Algorithm 1: Score Matching Training
─────────────────────────────────────────────────────
入力: 訓練データセット D = {x_0^(1), x_0^(2), ..., x_0^(N)}
出力: 学習済みスコア関数 s_θ

1: Initialize parameters θ randomly
2: for epoch = 1 to num_epochs do
3:     for each mini-batch B ⊂ D do
4:         # Forward diffusion (ノイズ付加)
5:         Sample t ~ Uniform(0, T)
6:         Sample ε ~ N(0, I)
7:         x_t ← x_0 + σ(t) * ε

8:         # Score prediction
9:         s_θ ← model(x_t, t)

10:        # Loss calculation
11:        loss ← || s_θ * σ(t) + ε ||²

12:        # Parameter update
13:        θ ← θ - learning_rate * ∇_θ loss
14:    end for
15: end for
16: return s_θ
```

**実行コマンド**:
```bash
# Training実行
./train_local.sh

# または
python main_fastmri.py \
  --mode=train \
  --config=configs/ve/fastmri_knee_320_ncsnpp_continuous_local.py \
  --workdir=workdir/fastmri_knee_320_local
```

---

## Sampling: サンプリングアルゴリズム

このセクションでは、**Sampling（サンプリング）フェーズ**について説明します。学習済みモデルを使って、ランダムノイズから画像を生成します。

### Predictor-Corrector (PC) サンプリング

このプロジェクトでは **Predictor-Corrector** 法を使用します。

**アルゴリズム**:
```
1. x_T ~ N(0, σ_max² I) からスタート
2. for i = N-1 to 0:
    # Predictor step (SDE/ODEソルバー)
    x_i ← reverse_sde_step(x_{i+1}, t_{i+1}, t_i)

    # Corrector step (Langevin dynamics)
    x_i ← langevin_correction(x_i, t_i)

3. return x_0
```

### Predictor: Reverse Diffusion

Euler-Maruyama法による離散化:

```
x_{i-1} = x_i + f_i * Δt + G_i * z,   z ~ N(0, I)
```

ここで:
```
f_i = -g²(t_i) * s_θ(x_i, t_i)  (reverse drift)
G_i = g(t_i)                     (diffusion coefficient)
Δt = t_{i-1} - t_i               (負の値)
```

### Corrector: Langevin Dynamics

**Langevin MCMC**:
```
x ← x + ε * s_θ(x, t) + sqrt(2ε) * z,   z ~ N(0, I)
```

ここで `ε` はステップサイズ（通常は小さい値）。

これにより、現在の時刻 `t` の分布により忠実にサンプリングできます。

### Signal-to-Noise Ratio (SNR)

Correctorのステップサイズは **SNR** で制御します：

```
SNR = sqrt(ε) * || ∇_x log p_t(x) ||_2 / || x ||_2
```

**実装**では、目標SNRを設定し、それに合わせて `ε` を調整します：

```python
# 目標SNR（例: 0.16）
target_snr = 0.16

# 現在のスコアのノルムを計算
grad_norm = torch.norm(score.reshape(score.shape[0], -1), dim=-1).mean()
noise_norm = np.sqrt(np.prod(x.shape[1:]))

# ステップサイズを計算
epsilon = (target_snr * noise_norm / grad_norm) ** 2
```

### 完全なサンプリングアルゴリズム

**Algorithm 2: Predictor-Corrector Sampling（無条件生成）**:
```
Algorithm 2: PC Sampling (Unconditional Generation)
─────────────────────────────────────────────────────
入力: 学習済みスコア関数 s_θ, SDE, サンプル形状
出力: 生成画像 x_0

1: # 初期化
2: x_T ~ N(0, σ_max² I)  // ランダムノイズから開始
3: timesteps ← linspace(T, ε, N)  // 時間ステップ

4: # Reverse diffusion (逆拡散)
5: for i = N-1 down to 0 do
6:     t ← timesteps[i]
7:
8:     # Predictor step (SDE solver)
9:     score ← s_θ(x, t)
10:    drift ← -g²(t) * score * dt
11:    noise ← g(t) * sqrt(dt) * z,  z ~ N(0, I)
12:    x ← x + drift + noise
13:
14:    # Corrector step (Langevin dynamics)
15:    for j = 1 to n_corrector_steps do
16:        score ← s_θ(x, t)
17:        ε ← compute_epsilon_from_snr(score, target_snr)
18:        noise ← sqrt(2ε) * z,  z ~ N(0, I)
19:        x ← x + ε * score + noise
20:    end for
21: end for
22: return x_0 = x
```

**疑似コード（実装版）**:
```python
def pc_sampler(model, shape, sde, num_steps):
    """Predictor-Corrector サンプリング（無条件生成）"""
    # 1. 初期化: ランダムノイズから開始
    x = torch.randn(shape) * sde.sigma_max

    # 2. 時間ステップ
    timesteps = torch.linspace(sde.T, eps, num_steps)

    # 3. 逆拡散
    for i, t in enumerate(timesteps):
        # Predictor: Reverse SDE
        score = model(x, t)
        drift = -diffusion(t)**2 * score * dt
        noise = diffusion(t) * sqrt(dt) * randn_like(x)
        x = x + drift + noise

        # Corrector: Langevin dynamics (複数回)
        for _ in range(n_corrector_steps):
            score = model(x, t)
            epsilon = compute_epsilon(score, target_snr)
            noise = sqrt(2 * epsilon) * randn_like(x)
            x = x + epsilon * score + noise

    return x
```

**実行方法（学習済みモデルでのサンプリング）**:
```python
# sampling.pyでサンプリング関数を作成
sampling_fn = sampling.get_sampling_fn(
    config, sde, shape, inverse_scaler, sampling_eps
)

# サンプリング実行
samples = sampling_fn(score_model)
```

---

## Inference: MRI画像再構成への応用

このセクションでは、**Inference（推論）フェーズ**について説明します。学習済みモデルを実際のMRI再構成タスクに適用します。

**SamplingとInferenceの違い**:
- **Sampling**: 無条件生成（ランダムに新しい画像を生成）
- **Inference**: 条件付き生成（測定データyとの整合性を保ちながら画像を再構成）

### 問題設定

**順問題** (Forward model):
```
y = A(x) + n
```

ここで:
- `x`: 完全なMRI画像（求めたいもの）
- `A`: 測定演算子（k-space undersampling）
- `y`: 測定データ（アンダーサンプリングされたk-space）
- `n`: ノイズ

**目標**: `y` から `x` を復元する（逆問題）

### Data Consistency

単純な生成モデルでは、測定データとの整合性が保証されません。

**解決策**: Conditional sampling with data consistency

### Conditional Sampling

**アルゴリズム**:
```
1. x_T ~ N(0, σ² I) からスタート
2. for i = N-1 to 0:
    # (a) Unconditional reverse diffusion
    x_i ← reverse_sde_step(x_{i+1})

    # (b) Data consistency projection
    x_i ← data_consistency(x_i, y, A)

3. return x_0
```

### Data Consistency Step

**k-space での制約**:

```python
def data_consistency(x, y, mask):
    """
    Args:
        x: 現在の画像推定値
        y: 測定k-space データ
        mask: アンダーサンプリングマスク
    """
    # 1. 画像をk-spaceに変換
    kspace_x = fft2(x)

    # 2. 測定位置のみを置き換え
    kspace_x[mask] = y[mask]

    # 3. 画像空間に戻す
    x = ifft2(kspace_x)

    return x
```

より一般的には:

```
x_i ← x_i + λ * A^T(y - A(x_i))
```

ここで:
- `A^T`: Aの随伴演算子
- `λ`: ステップサイズ

### 完全な推論アルゴリズム

**Algorithm 3: Conditional PC Sampling for MRI Reconstruction**:
```
Algorithm 3: Conditional PC Sampling (MRI Reconstruction)
─────────────────────────────────────────────────────
入力: 学習済みスコア s_θ, 測定データ y, マスク A
出力: 再構成画像 x_0

1: # 初期化
2: x_T ~ N(0, σ_max² I)
3: timesteps ← linspace(T, ε, N)

4: # Conditional reverse diffusion
5: for i = N-1 down to 0 do
6:     t ← timesteps[i]
7:
8:     # Predictor step
9:     score ← s_θ(x, t)
10:    x ← x - g²(t) * score * dt + g(t) * sqrt(dt) * z
11:
12:    # Corrector step
13:    for j = 1 to n_corrector_steps do
14:        score ← s_θ(x, t)
15:        ε ← compute_epsilon_from_snr(score, target_snr)
16:        x ← x + ε * score + sqrt(2ε) * z
17:    end for
18:
19:    # Data consistency projection ★重要★
20:    kspace ← FFT(x)
21:    kspace[A] ← y[A]  // 測定位置を置き換え
22:    x ← IFFT(kspace)
23: end for
24: return x_0 = x
```

**疑似コード（実装版）**:
```python
def conditional_pc_sampler(model, y, mask, sde, num_steps):
    """条件付きPC Sampling（MRI再構成）"""
    # 初期化
    x = torch.randn(shape) * sde.sigma_max

    # 時間ステップ
    timesteps = torch.linspace(sde.T, eps, num_steps)

    for i, t in enumerate(timesteps):
        # Predictor step（通常のサンプリング）
        score = model(x, t)
        x = reverse_diffusion_step(x, score, t)

        # Corrector step（通常のサンプリング）
        for _ in range(n_corrector_steps):
            score = model(x, t)
            x = langevin_step(x, score, t)

        # Data consistency projection ★MRI特有★
        x = data_consistency_projection(x, y, mask)

    return x
```

**実行コマンド**:
```bash
# シングルコイルMRI再構成
python inference_single-coil.py

# マルチコイルMRI再構成（SSOS）
python inference_multi-coil_SSOS.py

# マルチコイル（ハイブリッド）
python inference_multi-coil_hybrid.py

# 実数値データ
python inference_real.py
```

### Training vs Sampling vs Inference まとめ

| 項目 | Training | Sampling | Inference |
|------|----------|----------|-----------|
| **日本語** | 学習 | サンプリング | 推論 |
| **目的** | モデルを訓練 | 画像を生成 | タスクを実行 |
| **入力** | 訓練データ | ランダムノイズ | タスク固有データ |
| **処理** | Score matching | Reverse diffusion | Conditional reverse diffusion |
| **制約** | なし | なし | Data consistency等 |
| **出力** | 学習済みモデル | 新しい画像 | タスク結果（再構成画像等） |
| **実行** | `--mode=train` | `sampling.py` | `inference_*.py` |

---

## 実装の詳細

### モデルアーキテクチャ: NCSN++

**Noise Conditional Score Network ++** は、U-Net風のアーキテクチャです。

**主要コンポーネント**:

1. **時間埋め込み (Time Embedding)**:
   ```python
   # Positional encoding
   t_emb = get_timestep_embedding(t, embedding_dim)
   t_emb = dense(t_emb)  # 線形変換
   ```

2. **Downsampling blocks**:
   - Residual blocks
   - Attention layers (低解像度で)
   - Downsampling

3. **Bottleneck**:
   - Residual blocks
   - Attention

4. **Upsampling blocks**:
   - Residual blocks with skip connections
   - Attention layers
   - Upsampling

5. **出力**:
   - スコア `s_θ(x, t)` を出力

### 設定パラメータ

**モデル設定** (`configs/ve/fastmri_knee_320_ncsnpp_continuous_local.py`):

```python
model.name = 'ncsnpp'           # NCSN++
model.nf = 128                  # ベースチャンネル数
model.ch_mult = (1, 2, 2, 2)    # 各レベルのチャンネル倍率
model.num_res_blocks = 4        # Residualブロック数
model.attn_resolutions = (16,)  # Attention適用解像度
model.sigma_min = 0.01
model.sigma_max = 50
model.num_scales = 1000         # 時間離散化ステップ数
```

### Exponential Moving Average (EMA)

学習の安定化のため、パラメータの移動平均を保持します：

```python
ema_params = decay * ema_params + (1 - decay) * current_params
```

**デフォルト**: `decay = 0.999`

**使用方法**:
- 学習中: 通常のパラメータで学習
- サンプリング時: EMAパラメータを使用

### オプティマイザ設定

```python
optimizer = Adam
learning_rate = 2e-4
beta1 = 0.9
beta2 = 0.999
weight_decay = 0
grad_clip = 1.0
warmup_steps = 5000
```

### 学習設定

```python
batch_size = 8
epochs = 100
log_freq = 50           # ログ出力頻度
snapshot_freq = 1000    # チェックポイント保存頻度
```

---

## 数式一覧

### Forward Process (VESDE)

1. **SDE**:
   ```
   dx = 0 * dt + σ(t) * sqrt(2(log σ_max - log σ_min)) dw
   ```

2. **ノイズスケジュール**:
   ```
   σ(t) = σ_min * (σ_max / σ_min)^t
   ```

3. **Marginal分布**:
   ```
   p_t(x_t | x_0) = N(x_t; x_0, σ²(t)I)
   x_t = x_0 + σ(t) * ε
   ```

### Score Function

1. **定義**:
   ```
   s(x, t) = ∇_x log p_t(x)
   ```

2. **真のスコア**:
   ```
   ∇_x log p_t(x_t | x_0) = -(x_t - x_0) / σ²(t) = -ε / σ(t)
   ```

### Loss Functions

1. **標準Score Matching**:
   ```
   L = E_{x_0,ε,t} [ || s_θ(x_t, t) * σ(t) + ε ||² ]
   ```

2. **Likelihood Weighting**:
   ```
   L = E_{x_0,ε,t} [ g²(t) || s_θ(x_t, t) + ε/σ(t) ||² ]
   ```

### Reverse Process

1. **Reverse SDE**:
   ```
   dx = -g²(t) * s_θ(x, t) dt + g(t) d𝐰̄
   ```

2. **Probability Flow ODE**:
   ```
   dx = -(1/2) * g²(t) * s_θ(x, t) dt
   ```

3. **離散化 (Euler-Maruyama)**:
   ```
   x_{i-1} = x_i - g²(t_i) * s_θ(x_i, t_i) * Δt + g(t_i) * sqrt(Δt) * z
   ```

### Langevin Dynamics

```
x^{k+1} = x^k + ε * s_θ(x^k, t) + sqrt(2ε) * z
```

**SNR制御**:
```
ε = (target_snr * ||x|| / ||∇log p||)²
```

### Data Consistency

1. **k-space投影**:
   ```
   k_updated = k_measured * mask + k_predicted * (1 - mask)
   ```

2. **勾配降下**:
   ```
   x ← x + λ * A^T(y - Ax)
   ```

---

## 参考文献

### 主要論文

1. **Score-based diffusion models for accelerated MRI**
   - Chung & Ye, Medical Image Analysis 2022
   - https://arxiv.org/abs/2110.05243

2. **Score-Based Generative Modeling through Stochastic Differential Equations**
   - Song et al., ICLR 2021
   - https://arxiv.org/abs/2011.13456

3. **Generative Modeling by Estimating Gradients of the Data Distribution**
   - Song & Ermon, NeurIPS 2019
   - https://arxiv.org/abs/1907.05600

4. **Denoising Diffusion Probabilistic Models**
   - Ho et al., NeurIPS 2020
   - https://arxiv.org/abs/2006.11239

### 理論的背景

5. **A Connection Between Score Matching and Denoising Autoencoders**
   - Vincent, Neural Computation 2011

6. **Estimation of Non-Normalized Statistical Models by Score Matching**
   - Hyvärinen, JMLR 2005

### MRI関連

7. **Compressed Sensing MRI**
   - Lustig et al., IEEE Signal Processing Magazine 2008

8. **Deep Learning for MRI Reconstruction**
   - 各種survey論文

---

## まとめ

このドキュメントでは、Score-based Diffusion Modelの理論から実装まで、数式を交えて詳細に解説しました。

**重要なポイント**:

1. **Forward process**: 画像に徐々にノイズを付加（VESDE）
2. **Score learning**: Denoising score matchingで学習
3. **Reverse process**: Predictor-Correctorで逆拡散サンプリング
4. **MRI応用**: Data consistency stepで測定データとの整合性を保証

このフレームワークにより、高品質なMRI画像再構成が可能になります。

---

**詳細な実装**: `CLAUDE.md`、`README_SETUP.md`を参照してください。
