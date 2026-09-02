# -*- coding: utf-8 -*-
"""
技术方向②：缺陷特征提取模块（特征工程 / 数据分析）
====================================================
从分割后的缺陷区域提取量化特征，供机器学习分类器使用。
覆盖三类特征：
  1. 统计特征：灰度均值、方差、偏度、峰度、信息熵
  2. 几何特征：缺陷面积、周长、长宽比、填充率、矩形度、圆形度
  3. 纹理特征：LBP 直方图、灰度共生矩阵（GLCM）对比度/能量/相关性/同质性
"""

from __future__ import annotations

import math
from typing import Dict, List

import cv2
import numpy as np

from .image_processing import DefectRegion


# --------------------------------------------------------------------------- #
# 1. 统计特征
# --------------------------------------------------------------------------- #
def statistical_features(gray: np.ndarray) -> Dict[str, float]:
    """灰度图像的统计特征。gray: 预处理后的灰度图（float 或 uint8）。"""
    img = gray.astype(np.float64)
    mean = float(img.mean())
    std = float(img.std())
    if std == 0:
        skew, kurt = 0.0, 0.0
    else:
        centered = img - mean
        skew = float((centered ** 3).mean() / (std ** 3))
        kurt = float((centered ** 4).mean() / (std ** 4)) - 3.0
    # 信息熵
    hist = cv2.calcHist([gray.astype(np.uint8)], [0], None, [256], [0, 256]).ravel()
    hist = hist / hist.sum() if hist.sum() > 0 else hist
    entropy = float(-np.sum(hist[hist > 0] * np.log2(hist[hist > 0])))
    return {
        "gray_mean": round(mean, 4),
        "gray_std": round(std, 4),
        "gray_skew": round(skew, 4),
        "gray_kurtosis": round(kurt, 4),
        "gray_entropy": round(entropy, 4),
    }


# --------------------------------------------------------------------------- #
# 2. 几何特征
# --------------------------------------------------------------------------- #
def geometric_features(region: DefectRegion) -> Dict[str, float]:
    """单个缺陷区域的几何特征。"""
    perimeter = 0.0
    if region.contour is not None:
        perimeter = float(cv2.arcLength(region.contour, True))

    fill_ratio = region.fill_ratio
    aspect_ratio = region.aspect_ratio
    # 矩形度 = 缺陷面积 / 包围盒面积（即填充率）
    rectangularity = fill_ratio
    # 圆形度 = 4π×面积 / 周长²
    circularity = (4 * math.pi * region.area / (perimeter ** 2)) if perimeter > 0 else 0.0
    return {
        "area": float(region.area),
        "perimeter": round(perimeter, 4),
        "aspect_ratio": round(aspect_ratio, 4),
        "fill_ratio": round(fill_ratio, 4),
        "rectangularity": round(rectangularity, 4),
        "circularity": round(circularity, 4),
    }


# --------------------------------------------------------------------------- #
# 3. 纹理特征
# --------------------------------------------------------------------------- #
def lbp_histogram(gray: np.ndarray, radius: int = 1, n_points: int = 8) -> np.ndarray:
    """局部二值模式（LBP）直方图，刻画局部纹理结构。

    采用 numpy 向量化实现（3×3 邻域 8 邻域 LBP，等价于 radius=1, n_points=8），
    大幅提升批量特征提取速度。
    """
    padded = np.pad(gray, 1, mode="reflect")
    center = padded[1:-1, 1:-1].astype(np.int16)
    # 8 邻域方向（逆时针）
    directions = [
        padded[0:-2, 0:-2],  # NW
        padded[0:-2, 1:-1],  # N
        padded[0:-2, 2:],    # NE
        padded[1:-1, 2:],    # E
        padded[2:, 2:],      # SE
        padded[2:, 1:-1],    # S
        padded[2:, 0:-2],    # SW
        padded[1:-1, 0:-2],  # W
    ]
    code = np.zeros(center.shape, dtype=np.uint8)
    for i, d in enumerate(directions):
        code |= ((d.astype(np.int16) >= center).astype(np.uint8) << i)
    hist = cv2.calcHist([code], [0], None, [256], [0, 256]).ravel()
    hist = hist / (hist.sum() + 1e-6)
    return hist


def glcm_features(gray: np.ndarray, distance: int = 1) -> Dict[str, float]:
    """灰度共生矩阵（GLCM）纹理特征：对比度、能量、相关性、同质性。

    仅计算 0°（水平）方向作为代表，采用 numpy 向量化统计，兼顾效率。
    """
    img = gray.astype(np.uint8)
    max_level = 256
    glcm = np.zeros((max_level, max_level), dtype=np.float64)
    h, w = img.shape
    if w <= distance:
        return {"glcm_contrast": 0.0, "glcm_energy": 0.0,
                "glcm_correlation": 0.0, "glcm_homogeneity": 0.0}
    p = img[:, :-distance].ravel()
    q = img[:, distance:].ravel()
    np.add.at(glcm, (p, q), 1)
    if glcm.sum() == 0:
        return {"glcm_contrast": 0.0, "glcm_energy": 0.0,
                "glcm_correlation": 0.0, "glcm_homogeneity": 0.0}
    glcm /= glcm.sum()

    idx = np.arange(max_level)
    px = glcm.sum(axis=1)
    py = glcm.sum(axis=0)
    mean_x = float((idx * px).sum())
    mean_y = float((idx * py).sum())
    std_x = float(np.sqrt(((idx - mean_x) ** 2 * px).sum() + 1e-12))
    std_y = float(np.sqrt(((idx - mean_y) ** 2 * py).sum() + 1e-12))

    i_idx, j_idx = np.meshgrid(idx, idx, indexing="ij")
    contrast = float(((i_idx - j_idx) ** 2 * glcm).sum())
    energy = float((glcm ** 2).sum())
    correlation = float(
        ((i_idx - mean_x) * (j_idx - mean_y) * glcm).sum() / (std_x * std_y + 1e-12)
    )
    homogeneity = float((glcm / (1 + np.abs(i_idx - j_idx))).sum())
    return {
        "glcm_contrast": round(contrast, 4),
        "glcm_energy": round(energy, 4),
        "glcm_correlation": round(correlation, 4),
        "glcm_homogeneity": round(homogeneity, 4),
    }


# --------------------------------------------------------------------------- #
# 4. 特征汇总
# --------------------------------------------------------------------------- #
def extract_feature_vector(
    gray: np.ndarray,
    regions: List[DefectRegion],
    use_lbp: bool = True,
) -> Dict[str, float]:
    """提取整幅图像的汇总特征向量（含统计 + 几何 + 纹理）。

    返回一个扁平 dict，可直接用于 sklearn 模型输入。
    """
    feats: Dict[str, float] = {}

    # 统计特征
    stat = statistical_features(gray)
    feats.update(stat)

    # 几何特征（取最大缺陷区域 + 全局汇总）
    if regions:
        main = regions[0]  # 面积最大的缺陷
        geo = geometric_features(main)
        for k, v in geo.items():
            feats[f"defect_{k}"] = v
        feats["defect_count"] = float(len(regions))
        feats["total_defect_area"] = float(sum(r.area for r in regions))
    else:
        for k in ["area", "perimeter", "aspect_ratio", "fill_ratio",
                  "rectangularity", "circularity"]:
            feats[f"defect_{k}"] = 0.0
        feats["defect_count"] = 0.0
        feats["total_defect_area"] = 0.0

    # 纹理特征
    if use_lbp:
        lbp = lbp_histogram(gray, radius=1, n_points=8)
        # 降维：对 256 维 LBP 直方图取关键统计量
        feats["lbp_mean"] = round(float(lbp.mean()), 6)
        feats["lbp_std"] = round(float(lbp.std()), 6)
        feats["lbp_entropy"] = round(
            float(-np.sum(lbp * np.log2(lbp + 1e-12))), 6
        )
        # 均匀模式占比近似：取 0~7 位全为 0/1 的 bin 能量
        feats["lbp_uniform_energy"] = round(float((lbp[:8] ** 2).sum()), 6)
    glcm = glcm_features(gray)
    feats.update(glcm)

    return feats


# 特征列顺序（供模型训练时固定特征维度）
FEATURE_COLUMNS = [
    "gray_mean", "gray_std", "gray_skew", "gray_kurtosis", "gray_entropy",
    "defect_area", "defect_perimeter", "defect_aspect_ratio", "defect_fill_ratio",
    "defect_rectangularity", "defect_circularity", "defect_count", "total_defect_area",
    "lbp_mean", "lbp_std", "lbp_entropy", "lbp_uniform_energy",
    "glcm_contrast", "glcm_energy", "glcm_correlation", "glcm_homogeneity",
]


def to_feature_row(feats: Dict[str, float]) -> np.ndarray:
    """按固定列顺序将特征 dict 转为一行向量。"""
    return np.array([feats.get(col, 0.0) for col in FEATURE_COLUMNS], dtype=np.float64)
