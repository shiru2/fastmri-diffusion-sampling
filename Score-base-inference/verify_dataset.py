#!/usr/bin/env python3
"""FastMRI データセット検証スクリプト"""

import os
import sys
import h5py
from pathlib import Path


def verify_dataset(data_root):
    """データセットの検証

    Args:
        data_root: データセットのルートディレクトリ

    Returns:
        bool: 検証が成功した場合 True
    """
    print(f"データセットを検証中: {data_root}")
    print()

    # ディレクトリ確認
    data_path = Path(data_root)
    if not data_path.exists():
        print(f"❌ エラー: データディレクトリが存在しません: {data_root}")
        return False

    # サブディレクトリ確認
    singlecoil_dir = data_path / "knee_singlecoil_train"
    multicoil_dir = data_path / "knee_multicoil_train"

    found_dataset = False

    # シングルコイルデータセット確認
    if singlecoil_dir.exists():
        print(f"✓ シングルコイルデータセットを検出: {singlecoil_dir}")
        h5_files = list(singlecoil_dir.glob("*.h5"))
        print(f"  ファイル数: {len(h5_files)}")

        if h5_files:
            # 最初のファイルを検証
            first_file = h5_files[0]
            print(f"  サンプルファイル: {first_file.name}")

            try:
                with h5py.File(first_file, 'r') as f:
                    print(f"  キー: {list(f.keys())}")
                    if 'reconstruction_rss' in f:
                        shape = f['reconstruction_rss'].shape
                        print(f"  画像形状: {shape}")
                        print(f"  スライス数: {shape[0]}")
                print("  ✓ ファイル形式は正常です")
                found_dataset = True
            except Exception as e:
                print(f"  ❌ ファイル読み込みエラー: {e}")
        else:
            print("  ❌ .h5 ファイルが見つかりません")
        print()

    # マルチコイルデータセット確認
    if multicoil_dir.exists():
        print(f"✓ マルチコイルデータセットを検出: {multicoil_dir}")
        h5_files = list(multicoil_dir.glob("*.h5"))
        print(f"  ファイル数: {len(h5_files)}")

        if h5_files:
            # 最初のファイルを検証
            first_file = h5_files[0]
            print(f"  サンプルファイル: {first_file.name}")

            try:
                with h5py.File(first_file, 'r') as f:
                    print(f"  キー: {list(f.keys())}")
                    if 'kspace' in f:
                        shape = f['kspace'].shape
                        print(f"  k-space形状: {shape}")
                        print(f"  スライス数: {shape[0]}")
                        print(f"  コイル数: {shape[1] if len(shape) > 1 else 'N/A'}")
                    if 'reconstruction_rss' in f:
                        shape = f['reconstruction_rss'].shape
                        print(f"  RSS画像形状: {shape}")
                print("  ✓ ファイル形式は正常です")
                found_dataset = True
            except Exception as e:
                print(f"  ❌ ファイル読み込みエラー: {e}")
        else:
            print("  ❌ .h5 ファイルが見つかりません")
        print()

    if not found_dataset:
        print("❌ データセットが見つかりませんでした")
        print()
        print("以下のディレクトリ構造を確認してください:")
        print(f"  {data_root}/")
        print("  ├── knee_singlecoil_train/ または")
        print("  └── knee_multicoil_train/")
        return False

    print("=" * 50)
    print("✓ データセット検証完了")
    print("=" * 50)
    return True


def show_sample_data(data_root, num_samples=3):
    """サンプルデータの詳細を表示

    Args:
        data_root: データセットのルートディレクトリ
        num_samples: 表示するサンプル数
    """
    data_path = Path(data_root)

    # シングルコイルデータセット
    singlecoil_dir = data_path / "knee_singlecoil_train"
    if singlecoil_dir.exists():
        h5_files = sorted(list(singlecoil_dir.glob("*.h5")))[:num_samples]

        print()
        print("=" * 50)
        print("シングルコイルデータセット サンプル詳細")
        print("=" * 50)

        for i, h5_file in enumerate(h5_files, 1):
            print(f"\n[サンプル {i}] {h5_file.name}")
            try:
                with h5py.File(h5_file, 'r') as f:
                    for key in f.keys():
                        data = f[key]
                        if hasattr(data, 'shape'):
                            print(f"  {key}: shape={data.shape}, dtype={data.dtype}")
                        else:
                            print(f"  {key}: {type(data)}")
            except Exception as e:
                print(f"  エラー: {e}")

    # マルチコイルデータセット
    multicoil_dir = data_path / "knee_multicoil_train"
    if multicoil_dir.exists():
        h5_files = sorted(list(multicoil_dir.glob("*.h5")))[:num_samples]

        print()
        print("=" * 50)
        print("マルチコイルデータセット サンプル詳細")
        print("=" * 50)

        for i, h5_file in enumerate(h5_files, 1):
            print(f"\n[サンプル {i}] {h5_file.name}")
            try:
                with h5py.File(h5_file, 'r') as f:
                    for key in f.keys():
                        data = f[key]
                        if hasattr(data, 'shape'):
                            print(f"  {key}: shape={data.shape}, dtype={data.dtype}")
                        else:
                            print(f"  {key}: {type(data)}")

                    # 属性も表示
                    if 'ismrmrd_header' in f.attrs:
                        print(f"  属性: ismrmrd_header (MRI メタデータ)")
            except Exception as e:
                print(f"  エラー: {e}")


if __name__ == "__main__":
    # コマンドライン引数の処理
    if len(sys.argv) > 1:
        data_root = sys.argv[1]
    else:
        data_root = "./data/fastmri"

    # 詳細表示オプション
    show_details = "--details" in sys.argv or "-d" in sys.argv

    # データセット検証
    success = verify_dataset(data_root)

    # 詳細表示
    if success and show_details:
        show_sample_data(data_root)

    sys.exit(0 if success else 1)
