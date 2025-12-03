#!/bin/bash

# Score-based Diffusion Model クイックスタートスクリプト
# 初めて使用する場合の完全セットアップガイド

set -e

echo "=========================================="
echo "Score-based Diffusion Model"
echo "クイックスタートガイド"
echo "=========================================="
echo ""

echo "このスクリプトは以下を実行します:"
echo "1. Python環境の確認"
echo "2. 依存関係のインストール"
echo "3. データセットのセットアップ確認"
echo "4. 設定ファイルの検証"
echo ""

read -p "続行しますか? (Y/n): " -n 1 -r
echo
if [[ $REPLY =~ ^[Nn]$ ]]; then
    echo "セットアップを中止しました"
    exit 0
fi

# ステップ 1: Python環境の確認
echo ""
echo "=========================================="
echo "[1/4] Python環境の確認"
echo "=========================================="

if ! command -v python3 &> /dev/null; then
    echo "❌ エラー: Python3 が見つかりません"
    echo "Python 3.7以上をインストールしてください"
    exit 1
fi

python_version=$(python3 --version 2>&1 | awk '{print $2}')
echo "✓ Python バージョン: $python_version"

# 仮想環境の確認
if [ -z "$VIRTUAL_ENV" ]; then
    echo ""
    echo "⚠️  仮想環境が検出されませんでした"
    echo ""
    read -p "仮想環境を作成しますか? (Y/n): " -n 1 -r
    echo
    if [[ ! $REPLY =~ ^[Nn]$ ]]; then
        echo "仮想環境を作成しています..."
        python3 -m venv venv
        echo ""
        echo "仮想環境を作成しました: ./venv"
        echo ""
        echo "次のコマンドで仮想環境を有効化してください:"
        echo "  source venv/bin/activate  # Linux/Mac"
        echo "  venv\\Scripts\\activate     # Windows"
        echo ""
        echo "有効化後、このスクリプトを再実行してください:"
        echo "  ./quick_start.sh"
        exit 0
    fi
else
    echo "✓ 仮想環境: $VIRTUAL_ENV"
fi

# ステップ 2: 依存関係のインストール
echo ""
echo "=========================================="
echo "[2/4] 依存関係のインストール"
echo "=========================================="
echo ""

read -p "依存関係をインストールしますか? (Y/n): " -n 1 -r
echo
if [[ ! $REPLY =~ ^[Nn]$ ]]; then
    if [ -f "setup_environment.sh" ]; then
        echo "setup_environment.sh を実行しています..."
        bash setup_environment.sh
    else
        echo "基本的なパッケージをインストールしています..."
        pip install --upgrade pip
        pip install torch torchvision torchaudio
        pip install tensorflow tensorflow-gan
        pip install scipy matplotlib tqdm ml_collections sigpy h5py
        pip install tensorboard
    fi
else
    echo "依存関係のインストールをスキップしました"
fi

# ステップ 3: データセットの確認
echo ""
echo "=========================================="
echo "[3/4] データセットの確認"
echo "=========================================="
echo ""

DATA_DIR="./data/fastmri"

if [ -d "$DATA_DIR/knee_singlecoil_train" ] || [ -d "$DATA_DIR/knee_multicoil_train" ]; then
    echo "✓ データセットが見つかりました: $DATA_DIR"

    # データセット検証
    if [ -f "verify_dataset.py" ]; then
        echo ""
        read -p "データセットを検証しますか? (Y/n): " -n 1 -r
        echo
        if [[ ! $REPLY =~ ^[Nn]$ ]]; then
            python3 verify_dataset.py "$DATA_DIR"
        fi
    fi
else
    echo "⚠️  データセットが見つかりません: $DATA_DIR"
    echo ""
    echo "FastMRI データセットをセットアップしてください:"
    echo ""
    read -p "セットアップスクリプトを実行しますか? (Y/n): " -n 1 -r
    echo
    if [[ ! $REPLY =~ ^[Nn]$ ]]; then
        if [ -f "setup_dataset.sh" ]; then
            bash setup_dataset.sh
        else
            echo "エラー: setup_dataset.sh が見つかりません"
            echo ""
            echo "手動でデータセットをセットアップしてください:"
            echo "1. https://fastmri.org/ からデータセットをダウンロード"
            echo "2. $DATA_DIR に展開"
        fi
    fi
fi

# ステップ 4: 設定ファイルの検証
echo ""
echo "=========================================="
echo "[4/4] 設定ファイルの検証"
echo "=========================================="
echo ""

CONFIG_FILE="configs/ve/fastmri_knee_320_ncsnpp_continuous_local.py"

if [ -f "$CONFIG_FILE" ]; then
    echo "✓ 設定ファイルが見つかりました: $CONFIG_FILE"

    # データパスの確認
    if grep -q "data.root = './data/fastmri'" "$CONFIG_FILE"; then
        echo "✓ データパスが設定されています"
    else
        echo "⚠️  データパスを確認してください"
    fi
else
    echo "❌ エラー: 設定ファイルが見つかりません: $CONFIG_FILE"
    echo ""
    echo "configs/ve/ ディレクトリを確認してください"
fi

# 完了メッセージ
echo ""
echo "=========================================="
echo "セットアップ完了！"
echo "=========================================="
echo ""
echo "次のステップ:"
echo ""
echo "1. 学習を開始:"
echo "   ./train_local.sh"
echo ""
echo "2. 学習をモニタリング:"
echo "   ./monitor_training.sh"
echo ""
echo "3. TensorBoard で可視化:"
echo "   tensorboard --logdir=workdir/fastmri_knee_320_local/tensorboard --port=6006"
echo ""
echo "4. ヘルプを表示:"
echo "   python main_fastmri.py --help"
echo ""
echo "詳細なドキュメント: CLAUDE.md"
echo ""
