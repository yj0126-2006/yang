# -*- coding: utf-8 -*-
"""
NEU 表面缺陷数据集下载脚本
=========================
从 Kaggle 匿名直链下载 NEU surface defect database（NEU-DET）并解压到 data/raw/NEU-DET/。

用法：
  python data/download_data.py            # 下载并解压
  python data/download_data.py --keep-zip # 保留压缩包
"""

import argparse
import os
import subprocess
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw"
ZIP_PATH = RAW_DIR / "neu.zip"

# Kaggle 公开数据集匿名下载直链（已验证有效，2026-08-29）
KAGGLE_URL = (
    "https://www.kaggle.com/api/v1/datasets/download/"
    "kaustubhdikshit/neu-surface-defect-database"
)

# 备用官方链接（供人工下载）
OFFICIAL_URL = "http://faculty.neu.edu.cn/songkechen/zh_CN/zdylm/263270/list/index.htm"


def main():
    parser = argparse.ArgumentParser(description="下载 NEU 表面缺陷数据集")
    parser.add_argument("--keep-zip", action="store_true", help="解压后保留压缩包")
    args = parser.parse_args()

    RAW_DIR.mkdir(parents=True, exist_ok=True)

    if (RAW_DIR / "NEU-DET").exists():
        print("[跳过] 检测到已存在 data/raw/NEU-DET，无需重复下载。")
        return

    print(f"[1/3] 从 Kaggle 下载数据集 ...\n  {KAGGLE_URL}")
    result = subprocess.run(
        ["curl", "-L", "-o", str(ZIP_PATH), KAGGLE_URL],
        capture_output=True,
        text=True,
    )
    if result.returncode != 0 or not ZIP_PATH.exists():
        print("[错误] 下载失败，可改用官方链接手动下载：")
        print(f"  {OFFICIAL_URL}")
        sys.exit(1)
    size_mb = ZIP_PATH.stat().st_size / 1024 / 1024
    print(f"      下载完成：{ZIP_PATH.name}（{size_mb:.1f} MB）")

    print("[2/3] 解压数据集 ...")
    with zipfile.ZipFile(ZIP_PATH) as zf:
        zf.extractall(RAW_DIR)
    print(f"      已解压到 {RAW_DIR / 'NEU-DET'}")

    print("[3/3] 校验目录结构 ...")
    exp_dirs = [
        "train/images", "train/annotations",
        "validation/images", "validation/annotations",
    ]
    det_dir = RAW_DIR / "NEU-DET"
    for d in exp_dirs:
        if not (det_dir / d).exists():
            print(f"  [警告] 缺少目录：{d}")
    img_count = sum(len(files) for _, _, files in os.walk(det_dir / "train" / "images"))
    print(f"      训练图像数量：{img_count}")

    if not args.keep_zip:
        ZIP_PATH.unlink(missing_ok=True)
        print("      已删除临时压缩包（如需保留请加 --keep-zip）。")

    print("\n[完成] 数据集就绪：data/raw/NEU-DET/")


if __name__ == "__main__":
    main()
