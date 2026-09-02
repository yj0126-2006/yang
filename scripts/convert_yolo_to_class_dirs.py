# -*- coding: utf-8 -*-
"""
YOLO 格式 NEU-DET 数据转换脚本
==============================
GitCode 镜像的 NEU-DET 数据集为 YOLO 检测格式（train/valid 下扁平 images + labels），
本脚本将其转换为分类友好的目录结构：

    NEU-DET/train/images/<类别>/      每类前 240 张（按编号排序）
    NEU-DET/validation/images/<类别>/ 每类后 60 张

转换后结构与 scripts/preprocess.py / scripts/train_model.py 期望的结构一致。

用法：
  python scripts/convert_yolo_to_class_dirs.py [--raw data/raw/NEU-DET]
"""

import re
import shutil
from pathlib import Path

CLS_RE = re.compile(r"^([a-z_\-]+)_(\d+)\.(jpg|png|bmp)$")
TRAIN_SPLIT_AT = 240  # 每类前 240 张作为训练集，其余作为验证集


def convert(raw_dir: Path):
    """将 YOLO 扁平结构重组为分类目录结构（复制，不删除源文件）。"""
    if not raw_dir.exists():
        raise FileNotFoundError(f"原始数据目录不存在：{raw_dir}")
    copied = 0
    for split in ("train", "valid"):
        img_dir = raw_dir / split / "images"
        if not img_dir.exists():
            print(f"[跳过] {img_dir} 不存在")
            continue
        for f in img_dir.iterdir():
            m = CLS_RE.match(f.name)
            if not m:
                continue
            cls, num = m.group(1), int(m.group(2))
            new_split = "train" if num <= TRAIN_SPLIT_AT else "validation"
            dst = raw_dir / new_split / "images" / cls
            dst.mkdir(parents=True, exist_ok=True)
            target = dst / f.name
            if not target.exists():
                shutil.copy2(f, target)
                copied += 1
    print(f"已复制 {copied} 张图像到分类目录结构（train/validation + <类别>）")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="YOLO 格式 NEU-DET 转分类目录结构")
    parser.add_argument("--raw", type=str, default="data/raw/NEU-DET")
    args = parser.parse_args()
    convert(Path(args.raw))
    print("[完成] 转换结束。")
