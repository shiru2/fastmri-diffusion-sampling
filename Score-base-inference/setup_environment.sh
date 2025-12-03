#!/bin/bash

# Score-based Diffusion Model 環境セットアップスクリプト
# このスクリプトは必要な依存関係をすべてインストールします

set -e  # エラーが発生したら即座に終了

echo "=========================================="
echo "Score-based Diffusion Model 環境セットアップ"
echo "=========================================="
echo ""

# Python バージョン確認
echo "[1/6] Python バージョン確認..."
python_version=$(python3 --version 2>&1 | awk '{print $2}')
echo "Python バージョン: $python_version"

# 仮想環境の確認
if [ -z "$VIRTUAL_ENV" ]; then
    echo ""
    echo "警告: 仮想環境が検出されませんでした"
    echo "仮想環境の作成を推奨します:"
    echo "  python3 -m venv venv"
    echo "  source venv/bin/activate"
    echo ""
    read -p "仮想環境なしで続行しますか? (y/N): " -n 1 -r
    echo
    if [[ ! $REPLY =~ ^[Yy]$ ]]; then
        echo "セットアップを中止しました"
        exit 1
    fi
fi

# pip のアップグレード
echo ""
echo "[2/6] pip をアップグレード中..."
pip install --upgrade pip

# 基本的な依存関係のインストール
echo ""
echo "[3/6] 基本的な依存関係をインストール中..."
pip install scipy
pip install matplotlib
pip install tqdm
pip install ipdb
pip install packaging
pip install ml_collections
pip install sigpy
pip install h5py

# PyTorch のインストール
echo ""
echo "[4/6] PyTorch をインストール中..."
echo "システム構成を検出しています..."

# OS 検出
if [[ "$OSTYPE" == "darwin"* ]]; then
    # macOS
    echo "macOS を検出しました"
    if [[ $(uname -m) == "arm64" ]]; then
        echo "Apple Silicon (M1/M2/M3) を検出"
        echo "MPS (Metal Performance Shaders) 対応 PyTorch をインストール..."
        pip install torch torchvision torchaudio
    else
        echo "Intel Mac を検出"
        pip install torch torchvision torchaudio
    fi
elif [[ "$OSTYPE" == "linux-gnu"* ]]; then
    # Linux
    echo "Linux を検出しました"

    # CUDA チェック
    if command -v nvcc &> /dev/null; then
        cuda_version=$(nvcc --version | grep "release" | awk '{print $5}' | cut -d',' -f1)
        echo "CUDA $cuda_version を検出"
        echo "CUDA 対応 PyTorch をインストール..."
        pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
    else
        echo "CUDA が検出されませんでした。CPU版をインストール..."
        pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu
    fi
else
    echo "サポートされていないOS: $OSTYPE"
    echo "手動で PyTorch をインストールしてください"
    echo "https://pytorch.org/get-started/locally/"
    exit 1
fi

# TensorFlow のインストール
echo ""
echo "[5/6] TensorFlow をインストール中..."
pip install tensorflow
pip install tensorflow-gan

# その他の依存関係
echo ""
echo "[6/6] その他の依存関係をインストール中..."
pip install tensorboard
pip install Ninja

# インストール確認
echo ""
echo "=========================================="
echo "インストール確認"
echo "=========================================="
echo ""

# PyTorch 確認
echo "[確認 1/3] PyTorch..."
python3 -c "import torch; print(f'PyTorch バージョン: {torch.__version__}')"
python3 -c "import torch; print(f'CUDA 利用可能: {torch.cuda.is_available()}')"
if [[ "$OSTYPE" == "darwin"* ]] && [[ $(uname -m) == "arm64" ]]; then
    python3 -c "import torch; print(f'MPS 利用可能: {torch.backends.mps.is_available()}')"
fi

# TensorFlow 確認
echo ""
echo "[確認 2/3] TensorFlow..."
python3 -c "import tensorflow as tf; print(f'TensorFlow バージョン: {tf.__version__}')"

# その他のパッケージ確認
echo ""
echo "[確認 3/3] その他のパッケージ..."
python3 -c "import ml_collections; print('ml_collections: OK')"
python3 -c "import sigpy; print('sigpy: OK')"
python3 -c "import h5py; print('h5py: OK')"

echo ""
echo "=========================================="
echo "セットアップ完了！"
echo "=========================================="
echo ""
echo "次のステップ:"
echo "1. FastMRI データセットをダウンロード"
echo "   ./setup_dataset.sh"
echo ""
echo "2. 学習を開始"
echo "   ./train_local.sh"
echo ""
echo "3. TensorBoard でモニタリング"
echo "   ./monitor_training.sh"
echo ""
