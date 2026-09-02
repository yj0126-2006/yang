# -*- coding: utf-8 -*-
"""
模型训练脚本
============
使用 NEU 表面缺陷数据集（1800 张）训练缺陷分类模型（SVM / 随机森林）。

流程：
  1. 读取预处理生成的索引 data/processed/dataset_index.csv
  2. 逐张执行：预处理 -> 缺陷分割 -> 特征提取
  3. 分别训练 SVM 与随机森林，输出验证精度
  4. 保存效果更优的模型至 models/defect_classifier.joblib
  5. 输出训练报告 models/training_report.json

用法：
  python scripts/train_model.py
  python scripts/train_model.py --sample 200   # 快速验证模式（抽样 200 张）
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

# 确保项目根目录在 sys.path 中（以便直接运行本脚本时能导入 app 包）
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import cv2
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score

from app.algorithms.classifier import DefectClassifier
from app.algorithms.feature_extraction import FEATURE_COLUMNS, extract_feature_vector, to_feature_row
from app.algorithms.image_processing import preprocess, segment_defects

BASE_DIR = Path(__file__).resolve().parent.parent
INDEX_PATH = BASE_DIR / "data" / "processed" / "dataset_index.csv"
RAW_DIR = BASE_DIR / "data" / "raw" / "NEU-DET"
MODEL_DIR = BASE_DIR / "models"


def build_dataset(index_path: Path, raw_dir: Path, sample: int | None = None):
    """为索引中的每张图提取特征，返回 (X, y, labels)。"""
    df = pd.read_csv(index_path)
    if sample:
        df = df.groupby("label", group_keys=False).apply(
            lambda g: g.sample(min(sample, len(g)), random_state=42)
        ).reset_index(drop=True)

    labels = sorted(df["class"].unique().tolist())
    print(f"类别：{labels}，共 {len(df)} 张图像，开始特征提取 ...")

    X_list, y_list = [], []
    for i, row in df.iterrows():
        img_path = raw_dir / row["relative_path"]
        img = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
        if img is None:
            print(f"  [跳过] 无法读取 {img_path}")
            continue
        processed = preprocess(img)
        seg = segment_defects(processed)
        feats = extract_feature_vector(processed, seg.regions)
        X_list.append(to_feature_row(feats))
        y_list.append(int(row["label"]))
        if (i + 1) % 300 == 0:
            print(f"  已处理 {i + 1}/{len(df)}")

    X = np.vstack(X_list)
    y = np.array(y_list)
    return X, y, labels


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sample", type=int, default=None,
                        help="每类抽样数量（快速验证用）")
    parser.add_argument("--index", type=str, default=str(INDEX_PATH))
    parser.add_argument("--raw", type=str, default=str(RAW_DIR))
    args = parser.parse_args()

    if not Path(args.index).exists():
        print(f"[错误] 索引文件不存在：{args.index}")
        print("请先运行 python scripts/preprocess.py 生成索引（或下载数据）。")
        return

    X, y, labels = build_dataset(Path(args.index), Path(args.raw), args.sample)

    results = {}
    best = None
    best_acc = -1.0
    for model_type in ("svm", "rf"):
        print(f"\n===== 训练 {model_type.upper()} =====")
        clf = DefectClassifier(model_type=model_type)
        report = clf.train(X, y, labels)
        results[model_type] = report
        acc = report["val_accuracy"]
        print(f"验证精度：{acc:.4f}")
        if acc > best_acc:
            best_acc = acc
            best = clf
        clf.save(MODEL_DIR / f"defect_classifier_{model_type}.joblib")

    # 保存最佳模型（供系统使用）
    best.save(MODEL_DIR / "defect_classifier.joblib")
    results["best_model"] = best.model_type
    results["best_val_accuracy"] = best_acc
    results["feature_columns"] = FEATURE_COLUMNS
    results["num_samples"] = int(len(X))

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    report_path = MODEL_DIR / "training_report.json"
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print(f"\n[完成] 最佳模型：{best.model_type}（精度 {best_acc:.4f}）")
    print(f"模型已保存：{MODEL_DIR / 'defect_classifier.joblib'}")
    print(f"训练报告：{report_path}")


if __name__ == "__main__":
    main()
