#!/bin/bash

# 学習モニタリングスクリプト
# 学習の進捗を確認するための便利なツール

# デフォルトの作業ディレクトリ
WORKDIR="workdir/fastmri_knee_320_local"

echo "=========================================="
echo "Score-based Diffusion Model 学習モニタリング"
echo "=========================================="
echo ""

# 作業ディレクトリの確認
if [ ! -d "$WORKDIR" ]; then
    echo "警告: 作業ディレクトリが見つかりません: $WORKDIR"
    echo ""
    read -p "作業ディレクトリのパスを入力してください: " WORKDIR

    if [ ! -d "$WORKDIR" ]; then
        echo "エラー: ディレクトリが存在しません: $WORKDIR"
        exit 1
    fi
fi

echo "作業ディレクトリ: $WORKDIR"
echo ""

# メニュー表示
while true; do
    echo "=========================================="
    echo "モニタリングメニュー"
    echo "=========================================="
    echo "1. ログをリアルタイム表示"
    echo "2. 最新の学習損失を表示"
    echo "3. チェックポイント一覧を表示"
    echo "4. 生成サンプル画像を表示"
    echo "5. TensorBoard を起動"
    echo "6. 学習統計を表示"
    echo "7. GPU使用状況を表示"
    echo "0. 終了"
    echo ""
    read -p "選択してください (0-7): " choice

    case $choice in
        1)
            # ログのリアルタイム表示
            echo ""
            echo "ログをリアルタイム表示中 (Ctrl+C で終了)..."
            echo ""
            if [ -f "$WORKDIR/stdout.txt" ]; then
                tail -f "$WORKDIR/stdout.txt"
            else
                echo "エラー: ログファイルが見つかりません: $WORKDIR/stdout.txt"
            fi
            ;;

        2)
            # 最新の学習損失を表示
            echo ""
            echo "最新の学習損失:"
            echo "----------------------------------------"
            if [ -f "$WORKDIR/stdout.txt" ]; then
                grep "training_loss" "$WORKDIR/stdout.txt" | tail -20
            else
                echo "エラー: ログファイルが見つかりません"
            fi
            echo ""
            ;;

        3)
            # チェックポイント一覧
            echo ""
            echo "チェックポイント一覧:"
            echo "----------------------------------------"
            if [ -d "$WORKDIR/checkpoints" ]; then
                ls -lth "$WORKDIR/checkpoints/" | head -20
                echo ""
                checkpoint_count=$(ls -1 "$WORKDIR/checkpoints/"*.pth 2>/dev/null | wc -l)
                echo "総チェックポイント数: $checkpoint_count"
            else
                echo "エラー: チェックポイントディレクトリが見つかりません"
            fi
            echo ""
            ;;

        4)
            # 生成サンプル画像
            echo ""
            echo "生成サンプル画像一覧:"
            echo "----------------------------------------"
            if [ -d "$WORKDIR/samples" ]; then
                ls -lt "$WORKDIR/samples/" | head -20
                echo ""

                # 最新のサンプルを表示（macOS の場合）
                if [[ "$OSTYPE" == "darwin"* ]]; then
                    latest_sample=$(find "$WORKDIR/samples" -name "sample.png" -type f | sort -r | head -1)
                    if [ -n "$latest_sample" ]; then
                        echo "最新のサンプル画像: $latest_sample"
                        read -p "画像を開きますか? (y/N): " -n 1 -r
                        echo
                        if [[ $REPLY =~ ^[Yy]$ ]]; then
                            open "$latest_sample"
                        fi
                    fi
                else
                    latest_sample=$(find "$WORKDIR/samples" -name "sample.png" -type f | sort -r | head -1)
                    if [ -n "$latest_sample" ]; then
                        echo "最新のサンプル画像: $latest_sample"
                    fi
                fi
            else
                echo "エラー: サンプルディレクトリが見つかりません"
            fi
            echo ""
            ;;

        5)
            # TensorBoard起動
            echo ""
            echo "TensorBoard を起動しています..."
            echo "ブラウザで http://localhost:6006 を開いてください"
            echo "(Ctrl+C で終了)"
            echo ""
            if [ -d "$WORKDIR/tensorboard" ]; then
                tensorboard --logdir="$WORKDIR/tensorboard" --port=6006
            else
                echo "エラー: TensorBoard ディレクトリが見つかりません"
            fi
            ;;

        6)
            # 学習統計
            echo ""
            echo "学習統計:"
            echo "----------------------------------------"

            if [ -f "$WORKDIR/stdout.txt" ]; then
                # エポック数
                last_epoch=$(grep "Epoch:" "$WORKDIR/stdout.txt" | tail -1 | awk '{print $2}')
                echo "現在のエポック: $last_epoch"

                # 総ステップ数
                total_steps=$(grep "step:" "$WORKDIR/stdout.txt" | wc -l)
                echo "総ステップ数: $total_steps"

                # 最初と最後の損失
                first_loss=$(grep "training_loss" "$WORKDIR/stdout.txt" | head -1 | awk '{print $NF}')
                last_loss=$(grep "training_loss" "$WORKDIR/stdout.txt" | tail -1 | awk '{print $NF}')
                echo "初期損失: $first_loss"
                echo "現在の損失: $last_loss"

                # ディスク使用量
                echo ""
                echo "ディスク使用量:"
                du -sh "$WORKDIR"
                du -sh "$WORKDIR/checkpoints" 2>/dev/null || echo "  checkpoints: N/A"
                du -sh "$WORKDIR/samples" 2>/dev/null || echo "  samples: N/A"
            else
                echo "エラー: ログファイルが見つかりません"
            fi
            echo ""
            ;;

        7)
            # GPU使用状況
            echo ""
            echo "GPU使用状況:"
            echo "----------------------------------------"

            # nvidia-smi がある場合
            if command -v nvidia-smi &> /dev/null; then
                nvidia-smi
            # Apple Silicon (MPS) の場合
            elif [[ "$OSTYPE" == "darwin"* ]] && [[ $(uname -m) == "arm64" ]]; then
                echo "Apple Silicon 検出"
                echo ""
                echo "メモリ使用状況:"
                vm_stat | grep "Pages active" | awk '{print "  Active Memory: " $3*4096/1024/1024 " MB"}'
                vm_stat | grep "Pages wired down" | awk '{print "  Wired Memory: " $4*4096/1024/1024 " MB"}'
                echo ""
                echo "プロセス一覧:"
                ps aux | grep python | grep -v grep
            else
                echo "GPU情報を取得できません"
                echo ""
                echo "CPU使用状況:"
                top -l 1 | head -10
            fi
            echo ""
            ;;

        0)
            # 終了
            echo "モニタリングを終了します"
            exit 0
            ;;

        *)
            echo "無効な選択です"
            echo ""
            ;;
    esac

    # 次の操作まで一時停止
    read -p "Enterキーを押して続行..."
    echo ""
done
