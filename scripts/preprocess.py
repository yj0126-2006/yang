# -*- coding: utf-8 -*-
"""
基于机器视觉的工件表面缺陷检测系统 —— 数据预处理程序
====================================================

功能：
  1. 扫描 NEU 表面缺陷数据集（NEU-DET）原始图像，构建全量索引
  2. 对图像进行预处理流程演示：
       - 灰度化（原图即灰度，此处统一转灰度确保一致性）
       - 尺寸统一（原图为 200x200，此处统一 resize 保证一致）
       - 像素归一化（[0,255] -> [0,1]）
       - 图像增强（旋转 / 水平翻转 / 亮度调整 / 高斯噪声）
  3. 输出预处理产物到 data/processed/：
       - dataset_index.csv       全量图像索引（split, class, filename, relative_path）
       - class_labels.json       类别名称 -> 数值标签 映射
       - dataset_stats.json      数据集统计信息（各类数量、像素均值/标准差、图像尺寸）
       - augmented_samples/      对各类样例图做增强后的演示图像
  4. 自动从原始数据中为每个类别抽取 1 张样例图，复制到 data/raw/samples/，
     便于在仓库中直接查看原始数据形态（完整原始数据请按 data/README.md 指引下载）。

用法：
  python scripts/preprocess.py [--raw data/raw/NEU-DET] [--out data/processed]
  python scripts/preprocess.py --augment   # 开启对全量数据的增强（可选，体积较大）
"""

import argparse
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import cv2

# 6 类典型表面缺陷（NEU 数据集类别）
CLASS_NAMES = [
    "crazing",        # 开裂
    "inclusion",      # 夹杂物
    "patches",        # 斑块
    "pitted_surface", # 麻点/点蚀
    "rolled-in_scale",# 轧制氧化皮
    "scratches",      # 划痕
]

# 类别 -> 数值标签（供机器学习模型使用）
CLASS_LABELS = {name: idx for idx, name in enumerate(CLASS_NAMES)}

IMG_EXTENSIONS = {".bmp", ".png", ".jpg", ".jpeg", ".tif", ".tiff"}

TARGET_SIZE = (200, 200)  # 统一图像尺寸 (H, W)


def list_images(root: Path):
    """递归扫描目录下所有支持格式的图片文件。"""
    return [p for p in root.rglob("*") if p.suffix.lower() in IMG_EXTENSIONS]


def build_index(raw_dir: Path):
    """扫描原始数据，构建索引 DataFrame：split, class, filename, relative_path。"""
    records = []
    for split in ("train", "validation"):
        split_dir = raw_dir / split / "images"
        if not split_dir.exists():
            continue
        for cls_dir in sorted(split_dir.iterdir()):
            if not cls_dir.is_dir():
                continue
            cls = cls_dir.name
            for img in sorted(list_images(cls_dir)):
                rel = img.relative_to(raw_dir).as_posix()
                records.append(
                    {
                        "split": split,
                        "class": cls,
                        "filename": img.name,
                        "relative_path": rel,
                    }
                )
    df = pd.DataFrame(records, columns=["split", "class", "filename", "relative_path"])
    df["label"] = df["class"].map(CLASS_LABELS)
    return df


def compute_stats(df: pd.DataFrame, raw_dir: Path):
    """抽样统计像素均值/标准差与图像尺寸（全量读取 1800 张亦很快，此处全量）。"""
    sum_px = 0.0
    sum_px2 = 0.0
    count_px = 0
    sizes = set()
    per_class_pixels = {}

    for _, row in df.iterrows():
        img = cv2.imread(str(raw_dir / row["relative_path"]), cv2.IMREAD_GRAYSCALE)
        if img is None:
            continue
        img_f = img.astype(np.float64)
        sum_px += img_f.sum()
        sum_px2 += (img_f ** 2).sum()
        count_px += img_f.size
        sizes.add(img.shape[:2])
        per_class_pixels.setdefault(row["class"], []).append(img.mean())

    mean = sum_px / count_px if count_px else 0.0
    var = (sum_px2 / count_px - mean ** 2) if count_px else 0.0
    std = float(np.sqrt(max(var, 0.0)))

    per_class_mean = {k: float(np.mean(v)) for k, v in per_class_pixels.items()}
    return {
        "image_size": sorted(sizes),
        "pixel_mean_0_255": float(mean),
        "pixel_std_0_255": float(std),
        "per_class_pixel_mean": per_class_mean,
    }


def augment_image(img, seed=42):
    """对单张灰度图做基础数据增强，返回 (名称后缀, 增强后图像) 列表。

    使用固定随机种子生成高斯噪声，保证多次运行增强结果可复现（避免 git 噪音）。
    """
    h, w = img.shape
    augs = {}
    # 90° 旋转
    augs["rot90"] = cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE)
    # 水平翻转
    augs["flip_h"] = cv2.flip(img, 1)
    # 亮度调整（增益 0.8 / 1.2）
    augs["bright_0.8"] = np.clip(img * 0.8, 0, 255).astype(np.uint8)
    augs["bright_1.2"] = np.clip(img * 1.2, 0, 255).astype(np.uint8)
    # 高斯噪声（sigma=10），固定种子保证可复现
    rng = np.random.default_rng(seed)
    noise = rng.normal(0, 10, (h, w)).astype(np.float32)
    augs["noise_s10"] = np.clip(img.astype(np.float32) + noise, 0, 255).astype(np.uint8)
    return augs


def preprocess_image(img):
    """预处理单张图像：灰度化 -> resize -> 归一化到 [0,1]。返回 (归一化数组, 处理后的 uint8 图)。"""
    gray = img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    resized = cv2.resize(gray, TARGET_SIZE, interpolation=cv2.INTER_AREA)
    normalized = resized.astype(np.float32) / 255.0
    return normalized, resized


def main():
    parser = argparse.ArgumentParser(description="NEU 数据集数据预处理")
    parser.add_argument("--raw", type=str, default="data/raw/NEU-DET", help="原始数据目录")
    parser.add_argument("--out", type=str, default="data/processed", help="预处理输出目录")
    parser.add_argument("--samples", type=str, default="data/raw/samples", help="样例图输出目录")
    parser.add_argument("--augment", action="store_true", help="对全量数据做增强（默认仅对样例图演示）")
    args = parser.parse_args()

    raw_dir = Path(args.raw)
    out_dir = Path(args.out)
    samples_dir = Path(args.samples)

    if not raw_dir.exists():
        sys.exit(f"[错误] 原始数据目录不存在：{raw_dir}。请先按 data/README.md 指引下载数据集。")

    out_dir.mkdir(parents=True, exist_ok=True)
    samples_dir.mkdir(parents=True, exist_ok=True)
    aug_out = out_dir / "augmented_samples"
    aug_out.mkdir(parents=True, exist_ok=True)

    # 1) 构建索引
    print("[1/4] 扫描原始数据，构建索引 ...")
    df = build_index(raw_dir)
    if df.empty:
        sys.exit("[错误] 未在原始数据中发现任何图片，请检查 --raw 目录结构。")
    df = df.sort_values(["split", "class", "filename"]).reset_index(drop=True)
    print(f"    共 {len(df)} 张图像（train={len(df[df.split=='train'])}，"
          f"validation={len(df[df.split=='validation'])}）")

    # 2) 统计信息
    print("[2/4] 计算像素统计信息 ...")
    stats = compute_stats(df, raw_dir)
    stats["total_images"] = int(len(df))
    stats["num_classes"] = len(CLASS_NAMES)
    stats["class_names"] = CLASS_NAMES
    stats["train_images"] = int((df.split == "train").sum())
    stats["validation_images"] = int((df.split == "validation").sum())
    stats["per_class_count"] = (
        df.groupby("class").size().to_dict()
    )
    stats["preprocess"] = {
        "gray": True,
        "resize": list(TARGET_SIZE),
        "normalize": "divide_by_255_to_0_1",
        "augmentations": ["rot90", "flip_h", "bright_0.8", "bright_1.2", "noise_s10"],
    }

    # 3) 输出索引与统计文件
    print("[3/4] 写出索引与统计文件 ...")
    index_path = out_dir / "dataset_index.csv"
    df.to_csv(index_path, index=False, encoding="utf-8-sig")
    print(f"    -> {index_path}")

    labels_path = out_dir / "class_labels.json"
    labels_path.write_text(
        json.dumps(CLASS_LABELS, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"    -> {labels_path}")

    stats_path = out_dir / "dataset_stats.json"
    stats_path.write_text(
        json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"    -> {stats_path}")

    # 4) 抽取各类样例图 + 增强演示（默认模式）；--augment 时对全量做增强并输出清单
    print("[4/4] 生成样例图与增强演示 ...")
    sample_rows = df.groupby("class").first().reset_index()
    copied = 0
    for _, row in sample_rows.iterrows():
        src = raw_dir / row["relative_path"]
        dst = samples_dir / f"{row['class']}_{row['filename']}"
        if src.exists():
            shutil.copy2(src, dst)
            copied += 1
            # 对样例图做增强演示
            img = cv2.imread(str(src), cv2.IMREAD_GRAYSCALE)
            for name, aug in augment_image(img).items():
                cv2.imwrite(str(aug_out / f"{row['class']}_{row['filename'].split('.')[0]}_{name}.png"), aug)
    print(f"    样例图已复制到 {samples_dir}（{copied} 张）")
    print(f"    增强演示图已输出到 {aug_out}")

    if args.augment:
        aug_list = []
        for _, row in df.iterrows():
            img = cv2.imread(str(raw_dir / row["relative_path"]), cv2.IMREAD_GRAYSCALE)
            for name, aug in augment_image(img).items():
                aug_list.append(
                    {
                        "source": row["relative_path"],
                        "augmentation": name,
                        "class": row["class"],
                        "split": row["split"],
                    }
                )
        aug_df = pd.DataFrame(aug_list)
        aug_df.to_csv(out_dir / "augmented_index.csv", index=False, encoding="utf-8-sig")
        print(f"    全量增强索引已输出：{out_dir / 'augmented_index.csv'}（共 {len(aug_df)} 条）")

    print("\n[完成] 预处理产物已生成，请查看 data/processed/ 目录。")


if __name__ == "__main__":
    main()
