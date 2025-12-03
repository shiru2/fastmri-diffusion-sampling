#!/bin/bash

# FastMRI データセットセットアップスクリプト
# データセットのダウンロードと配置を支援します

set -e

echo "=========================================="
echo "FastMRI データセットセットアップ"
echo "=========================================="
echo ""

# デフォルトのデータディレクトリ
DATA_DIR="./data/fastmri"

echo "このスクリプトは FastMRI データセットのセットアップを支援します"
echo ""
echo "FastMRI データセットは以下から入手できます:"
echo "  https://fastmri.org/"
echo ""
echo "アカウント登録が必要です"
echo ""

# データディレクトリの確認
echo "データディレクトリ: $DATA_DIR"
read -p "このパスを使用しますか? (Y/n): " -n 1 -r
echo
if [[ $REPLY =~ ^[Nn]$ ]]; then
    read -p "データディレクトリのパスを入力してください: " DATA_DIR
fi

# ディレクトリ作成
echo ""
echo "データディレクトリを作成しています..."
mkdir -p "$DATA_DIR"

# 既存ファイルの確認
echo ""
echo "データセットの確認中..."
if [ -d "$DATA_DIR/knee_singlecoil_train" ] || [ -d "$DATA_DIR/knee_multicoil_train" ]; then
    echo "既存のデータセットが見つかりました:"
    ls -la "$DATA_DIR"
    echo ""
    echo "データセットは既にセットアップされているようです"
else
    echo ""
    echo "データセットが見つかりません"
    echo ""
    echo "以下の手順でデータセットをセットアップしてください:"
    echo ""
    echo "1. FastMRI 公式サイトにアクセス"
    echo "   https://fastmri.org/"
    echo ""
    echo "2. アカウントを作成してログイン"
    echo ""
    echo "3. 以下のいずれかをダウンロード:"
    echo "   - knee_singlecoil_train.tar.gz (シングルコイル)"
    echo "   - knee_multicoil_train.tar.gz (マルチコイル)"
    echo ""
    echo "4. ダウンロードしたファイルを展開:"
    echo "   tar -xzf knee_singlecoil_train.tar.gz -C $DATA_DIR"
    echo "   または"
    echo "   tar -xzf knee_multicoil_train.tar.gz -C $DATA_DIR"
    echo ""
    echo "5. ディレクトリ構造を確認:"
    echo "   $DATA_DIR/"
    echo "   ├── knee_singlecoil_train/"
    echo "   │   ├── file1000001.h5"
    echo "   │   ├── file1000002.h5"
    echo "   │   └── ..."
    echo "   または"
    echo "   └── knee_multicoil_train/"
    echo "       ├── file1000001.h5"
    echo "       └── ..."
    echo ""
fi

# 設定ファイルの更新
echo ""
read -p "設定ファイルのデータパスを更新しますか? (Y/n): " -n 1 -r
echo
if [[ ! $REPLY =~ ^[Nn]$ ]]; then
    CONFIG_FILE="configs/ve/fastmri_knee_320_ncsnpp_continuous_local.py"

    if [ -f "$CONFIG_FILE" ]; then
        # 絶対パスに変換
        ABS_DATA_DIR=$(cd "$DATA_DIR" && pwd)

        echo "設定ファイルを更新しています: $CONFIG_FILE"
        echo "データパス: $ABS_DATA_DIR"

        # data.root を更新（既に存在する場合）
        if grep -q "data.root = " "$CONFIG_FILE"; then
            # macOS と Linux で sed の動作が異なるため、両方に対応
            if [[ "$OSTYPE" == "darwin"* ]]; then
                sed -i '' "s|data.root = .*|data.root = '$ABS_DATA_DIR'|g" "$CONFIG_FILE"
            else
                sed -i "s|data.root = .*|data.root = '$ABS_DATA_DIR'|g" "$CONFIG_FILE"
            fi
            echo "設定ファイルを更新しました"
        else
            echo "警告: data.root が設定ファイルに見つかりませんでした"
            echo "手動で以下を追加してください:"
            echo "  data.root = '$ABS_DATA_DIR'"
        fi
    else
        echo "警告: 設定ファイルが見つかりません: $CONFIG_FILE"
    fi
fi

echo ""
echo "=========================================="
echo "データセットセットアップ完了"
echo "=========================================="
echo ""
