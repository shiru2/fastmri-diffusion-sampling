# Score-based Diffusion Model セットアップガイド

このガイドでは、Score-based Diffusion Modelを使ったMRI画像再構成の学習環境をセットアップする方法を説明します。

## 📚 目次

1. [クイックスタート](#クイックスタート)
2. [詳細なセットアップ手順](#詳細なセットアップ手順)
3. [作成されたスクリプト一覧](#作成されたスクリプト一覧)
4. [学習の実行](#学習の実行)
5. [トラブルシューティング](#トラブルシューティング)

---

## クイックスタート

最も簡単な方法は`quick_start.sh`を実行することです：

```bash
# 実行権限を付与
chmod +x quick_start.sh

# クイックスタートを実行
./quick_start.sh
```

このスクリプトは以下を自動的に行います：
- Python環境の確認
- 仮想環境の作成（必要な場合）
- 依存関係のインストール
- データセットの検証
- 設定ファイルの確認

---

## 詳細なセットアップ手順

### 1. 環境セットアップ

#### 仮想環境の作成（推奨）

```bash
# 仮想環境を作成
python3 -m venv venv

# 仮想環境を有効化
source venv/bin/activate  # Linux/Mac
# または
venv\Scripts\activate     # Windows
```

#### 依存関係のインストール

```bash
# 全自動インストール
./setup_environment.sh
```

このスクリプトは以下をインストールします：
- PyTorch（CUDA/MPS/CPU対応）
- TensorFlow
- その他の必要なパッケージ（scipy, matplotlib, ml_collections等）

手動でインストールする場合：

```bash
pip install --upgrade pip
pip install torch torchvision torchaudio
pip install tensorflow tensorflow-gan
pip install scipy matplotlib tqdm ml_collections sigpy h5py tensorboard
```

### 2. データセットのセットアップ

#### FastMRIデータセットのダウンロード

```bash
# セットアップスクリプトを実行
./setup_dataset.sh
```

または手動でセットアップ：

1. [FastMRI公式サイト](https://fastmri.org/)にアクセス
2. アカウントを作成
3. `knee_singlecoil_train.tar.gz`または`knee_multicoil_train.tar.gz`をダウンロード
4. データを展開：

```bash
mkdir -p data/fastmri
tar -xzf knee_singlecoil_train.tar.gz -C data/fastmri/
```

#### データセットの検証

```bash
# データセットを検証
python3 verify_dataset.py ./data/fastmri

# 詳細情報を表示
python3 verify_dataset.py ./data/fastmri --details
```

### 3. 設定ファイルの準備

設定ファイルは既に作成されています：

- `configs/ve/fastmri_knee_320_ncsnpp_continuous_local.py` - ローカル環境用設定

必要に応じてデータパスを変更：

```python
# 設定ファイル内で
data.root = './data/fastmri'  # データセットのパス
```

---

## 作成されたスクリプト一覧

### セットアップ関連

| スクリプト | 説明 |
|-----------|------|
| `quick_start.sh` | 完全な初期セットアップを自動実行 |
| `setup_environment.sh` | 依存関係を自動インストール |
| `setup_dataset.sh` | データセットのセットアップを支援 |
| `verify_dataset.py` | データセットの検証 |

### 学習関連

| スクリプト | 説明 |
|-----------|------|
| `train_local.sh` | ローカル環境で学習を実行 |
| `configs/ve/fastmri_knee_320_ncsnpp_continuous_local.py` | ローカル用設定ファイル |

### モニタリング関連

| スクリプト | 説明 |
|-----------|------|
| `monitor_training.sh` | 学習の進捗を対話的にモニタリング |
| `utils/training_utils.py` | 学習曲線のプロット等のユーティリティ |
| `utils/checkpoint_manager.py` | チェックポイント管理ツール |

### 使用例

```bash
# すべてのスクリプトに実行権限を付与
chmod +x *.sh

# 1. 環境セットアップ
./setup_environment.sh

# 2. データセットセットアップ
./setup_dataset.sh

# 3. 学習開始
./train_local.sh

# 4. 別のターミナルでモニタリング
./monitor_training.sh
```

---

## 学習の実行

### 基本的な実行方法

```bash
# 学習スクリプトを実行
./train_local.sh
```

### カスタム設定で実行

```bash
# GPU番号を指定
export CUDA_VISIBLE_DEVICES=0

# 学習実行
python main_fastmri.py \
  --config=configs/ve/fastmri_knee_320_ncsnpp_continuous_local.py \
  --workdir=workdir/my_experiment \
  --mode=train
```

### 学習の継続（チェックポイントから再開）

学習は自動的に最新のチェックポイントから再開されます：

```bash
# 同じコマンドで再実行すると自動的に継続
./train_local.sh
```

---

## 学習のモニタリング

### 1. 対話型モニタリング

```bash
./monitor_training.sh
```

このスクリプトでできること：
- ログのリアルタイム表示
- 学習損失の確認
- チェックポイント一覧
- 生成サンプル画像の表示
- TensorBoard起動
- GPU使用状況確認

### 2. TensorBoard

```bash
# TensorBoard起動
tensorboard --logdir=workdir/fastmri_knee_320_local/tensorboard --port=6006

# ブラウザで開く
# http://localhost:6006
```

### 3. ログファイル

```bash
# リアルタイムでログ確認
tail -f workdir/fastmri_knee_320_local/stdout.txt

# 損失の履歴を表示
grep "training_loss" workdir/fastmri_knee_320_local/stdout.txt
```

### 4. Python ユーティリティ

```bash
# 学習サマリーを表示
python3 utils/training_utils.py workdir/fastmri_knee_320_local

# 学習曲線をプロット
python3 utils/training_utils.py workdir/fastmri_knee_320_local plot

# チェックポイント一覧
python3 utils/checkpoint_manager.py list workdir/fastmri_knee_320_local/checkpoints
```

---

## チェックポイント管理

### チェックポイント一覧の確認

```bash
python3 utils/checkpoint_manager.py list workdir/fastmri_knee_320_local/checkpoints
```

### 推論用チェックポイントの作成

```bash
# モデルの重みのみを抽出（ファイルサイズを削減）
python3 utils/checkpoint_manager.py convert \
  workdir/fastmri_knee_320_local/checkpoints/checkpoint_100.pth \
  inference_model.pth
```

---

## トラブルシューティング

### 問題1: Python が見つからない

**症状**: `python3: command not found`

**解決策**:
```bash
# Python 3.8以上をインストール
# macOS
brew install python@3.10

# Ubuntu
sudo apt-get install python3.10

# または Anaconda を使用
conda create -n score-mri python=3.10
conda activate score-mri
```

### 問題2: CUDA が認識されない

**症状**: `CUDA not available`

**解決策**:
```bash
# CUDA バージョン確認
nvcc --version

# PyTorch の CUDA 対応版をインストール
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118

# 確認
python3 -c "import torch; print(torch.cuda.is_available())"
```

### 問題3: GPU メモリ不足

**症状**: `CUDA out of memory`

**解決策**: バッチサイズを減らす

```python
# configs/ve/fastmri_knee_320_ncsnpp_continuous_local.py
training.batch_size = 4  # デフォルトの8から4に減らす
```

### 問題4: データセットが見つからない

**症状**: `FileNotFoundError: data.root path not found`

**解決策**:
```bash
# データセットのパスを確認
ls -la data/fastmri/

# 設定ファイルのパスを修正
# configs/ve/fastmri_knee_320_ncsnpp_continuous_local.py
data.root = '/path/to/your/fastmri'  # 絶対パスを指定
```

### 問題5: 依存関係のエラー

**症状**: `ModuleNotFoundError: No module named 'XXX'`

**解決策**:
```bash
# 不足しているパッケージをインストール
pip install XXX

# または全依存関係を再インストール
./setup_environment.sh
```

### 問題6: 学習が進まない

**チェックリスト**:
1. ログファイルを確認: `tail -f workdir/*/stdout.txt`
2. GPU使用状況を確認: `nvidia-smi` または `./monitor_training.sh`
3. データセットを確認: `python3 verify_dataset.py data/fastmri`
4. ディスク容量を確認: `df -h`

---

## 詳細ドキュメント

より詳細な情報は以下を参照してください：

- **学習プロセスの詳細**: `CLAUDE.md` の「Score-based Diffusion Model 学習プロセス詳細」セクション
- **設定ファイルの説明**: `CLAUDE.md` の「設定ファイル詳細」セクション
- **プロジェクト全体のREADME**: `README.md`

---

## ヘルプとサポート

### コマンドラインヘルプ

```bash
# メインスクリプトのヘルプ
python main_fastmri.py --help

# 設定ファイルのパラメータを確認
python -c "from configs.ve.fastmri_knee_320_ncsnpp_continuous_local import get_config; print(get_config())"
```

### よくある質問

**Q: 学習にどれくらい時間がかかりますか？**

A: データセットのサイズとGPUによりますが、通常は数時間〜数日です。1エポックあたり約1-2時間が目安です。

**Q: 最低限必要なGPUメモリは？**

A: 8GB以上推奨。メモリが不足する場合はバッチサイズを減らしてください。

**Q: CPUでも学習できますか？**

A: 可能ですが、非常に時間がかかります（100倍以上遅い）。テスト目的以外では推奨しません。

**Q: Apple Silicon (M1/M2/M3) で動作しますか？**

A: はい、MPSバックエンドを使用して動作します。`setup_environment.sh`が自動的に検出します。

---

## 次のステップ

セットアップが完了したら：

1. **小規模テスト**: 少量のデータで短時間学習し、動作を確認
2. **ハイパーパラメータ調整**: `configs/`の設定ファイルを編集
3. **本格的な学習**: 完全なデータセットで学習を実行
4. **推論**: 学習済みモデルで画像再構成を実行

推論の実行方法については `README.md` を参照してください。
