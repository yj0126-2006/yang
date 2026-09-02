# -*- coding: utf-8 -*-
"""
技术方向①：数字图像处理模块（计算机视觉 / OpenCV）
====================================================
承担工件表面图像的预处理与缺陷分割功能，是整套检测系统的算法基础。

包含功能：
  1. 图像预处理：灰度化、滤波去噪、对比度增强（CLAHE）
  2. 缺陷分割：边缘检测（Canny）、阈值分割（Otsu / 自适应）、形态学操作
  3. 缺陷定位：连通域分析，标记缺陷区域并返回其包围盒与掩码
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional

import cv2
import numpy as np


# --------------------------------------------------------------------------- #
# 数据结构
# --------------------------------------------------------------------------- #
@dataclass
class DefectRegion:
    """单个缺陷区域信息。"""
    x: int            # 包围盒左上角 x
    y: int            # 包围盒左上角 y
    w: int            # 包围盒宽度
    h: int            # 包围盒高度
    area: int         # 缺陷像素面积
    bbox_area: int    # 包围盒面积
    contour: Optional[np.ndarray] = field(default=None, repr=False)  # 轮廓点集

    @property
    def fill_ratio(self) -> float:
        """填充率 = 缺陷面积 / 包围盒面积。"""
        return self.area / self.bbox_area if self.bbox_area else 0.0

    @property
    def aspect_ratio(self) -> float:
        """长宽比。"""
        return self.w / self.h if self.h else 0.0


@dataclass
class SegmentationResult:
    """分割结果。"""
    binary_mask: np.ndarray        # 二值掩码（0/255）
    regions: List[DefectRegion]    # 缺陷区域列表
    defect_ratio: float            # 缺陷像素占比（0~1）
    method: str                    # 使用的方法描述


# --------------------------------------------------------------------------- #
# 1. 图像预处理
# --------------------------------------------------------------------------- #
def to_grayscale(image: np.ndarray) -> np.ndarray:
    """灰度化。若输入为彩色图则转为灰度，否则原样返回。"""
    if image.ndim == 3:
        return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    return image


def denoise(image: np.ndarray, method: str = "gaussian", ksize: int = 5) -> np.ndarray:
    """滤波去噪。
    method: gaussian 高斯滤波 / median 中值滤波 / bilateral 双边滤波
    """
    if method == "median":
        return cv2.medianBlur(image, ksize)
    if method == "bilateral":
        return cv2.bilateralFilter(image, d=9, sigmaColor=75, sigmaSpace=75)
    return cv2.GaussianBlur(image, (ksize, ksize), 0)


def enhance_contrast(image: np.ndarray, clip_limit: float = 2.0) -> np.ndarray:
    """对比度增强：CLAHE 自适应直方图均衡化，改善光照不均。"""
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(8, 8))
    return clahe.apply(image)


def preprocess(image: np.ndarray, denoise_method: str = "gaussian") -> np.ndarray:
    """标准预处理流水线：灰度化 -> 去噪 -> 对比度增强。"""
    gray = to_grayscale(image)
    denoised = denoise(gray, method=denoise_method)
    enhanced = enhance_contrast(denoised)
    return enhanced


# --------------------------------------------------------------------------- #
# 2. 缺陷分割
# --------------------------------------------------------------------------- #
def edge_detection(image: np.ndarray, low: int = 50, high: int = 150) -> np.ndarray:
    """Canny 边缘检测。"""
    return cv2.Canny(image, low, high)


def threshold_segmentation(
    image: np.ndarray,
    mode: str = "otsu",
    block_size: int = 31,
    c: int = 5,
) -> np.ndarray:
    """阈值分割。
    mode: otsu 全局 Otsu / adaptive 自适应阈值 / binary 固定阈值
    """
    if mode == "adaptive":
        binary = cv2.adaptiveThreshold(
            image, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY_INV, block_size, c,
        )
    elif mode == "binary":
        _, binary = cv2.threshold(image, 127, 255, cv2.THRESH_BINARY_INV)
    else:  # otsu
        _, binary = cv2.threshold(image, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    return binary


def morphological_cleanup(
    binary: np.ndarray,
    kernel_size: int = 3,
    iterations: int = 2,
) -> np.ndarray:
    """形态学操作：开运算去除小噪点 + 闭运算填充孔洞。"""
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
    opened = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel, iterations=iterations)
    closed = cv2.morphologyEx(opened, cv2.MORPH_CLOSE, kernel, iterations=iterations)
    return closed


def segment_defects(
    image: np.ndarray,
    min_area: int = 30,
    use_edges: bool = True,
    method: str = "hybrid",
) -> SegmentationResult:
    """缺陷分割主流程：组合边缘检测与阈值分割，经形态学清理后做连通域分析。

    method: hybrid 混合（边缘+阈值取并集） / threshold 仅阈值 / edge 仅边缘
    """
    processed = preprocess(image)
    h, w = processed.shape

    if method == "threshold":
        mask = threshold_segmentation(processed, mode="otsu")
        desc = "Otsu 阈值分割"
    elif method == "edge":
        mask = edge_detection(processed)
        desc = "Canny 边缘检测"
    else:  # hybrid
        thr = threshold_segmentation(processed, mode="adaptive")
        edges = edge_detection(processed)
        # 边缘膨胀后与阈值结果取并集
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
        edges_dilated = cv2.dilate(edges, kernel, iterations=1)
        mask = cv2.bitwise_or(thr, edges_dilated)
        desc = "自适应阈值 + Canny 边缘混合分割"

    mask = morphological_cleanup(mask)
    mask = np.where(mask > 0, 255, 0).astype(np.uint8)

    # 连通域分析
    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(mask, 8)
    regions: List[DefectRegion] = []
    for i in range(1, num_labels):  # 0 为背景
        area = int(stats[i, cv2.CC_STAT_AREA])
        if area < min_area:
            continue
        x = int(stats[i, cv2.CC_STAT_LEFT])
        y = int(stats[i, cv2.CC_STAT_TOP])
        bw = int(stats[i, cv2.CC_STAT_WIDTH])
        bh = int(stats[i, cv2.CC_STAT_HEIGHT])
        contour, _ = cv2.findContours(
            (labels == i).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        regions.append(
            DefectRegion(
                x=x, y=y, w=bw, h=bh,
                area=area, bbox_area=bw * bh,
                contour=contour[0] if contour else None,
            )
        )

    defect_ratio = float(np.count_nonzero(mask) / (h * w))
    return SegmentationResult(
        binary_mask=mask,
        regions=sorted(regions, key=lambda r: r.area, reverse=True),
        defect_ratio=defect_ratio,
        method=desc,
    )


# --------------------------------------------------------------------------- #
# 3. 结果可视化
# --------------------------------------------------------------------------- #
def draw_defect_boxes(
    image: np.ndarray,
    regions: List[DefectRegion],
    color: tuple = (0, 0, 255),
) -> np.ndarray:
    """在图像上绘制缺陷包围盒。输入可为灰度图，输出为 BGR 彩色图。"""
    if image.ndim == 2:
        vis = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    else:
        vis = image.copy()
    for r in regions:
        cv2.rectangle(vis, (r.x, r.y), (r.x + r.w, r.y + r.h), color, 2)
    return vis
