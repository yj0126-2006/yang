# -*- coding: utf-8 -*-
"""图像处理模块测试：预处理、分割、缺陷区域标记。"""
import numpy as np
import pytest

from app.algorithms import image_processing as ip


def make_synthetic_image(size: int = 200, add_defect: bool = True) -> np.ndarray:
    """生成合成灰度图：浅色背景 + 深色矩形缺陷。"""
    img = np.full((size, size), 180, dtype=np.uint8)
    if add_defect:
        img[60:100, 80:120] = 40  # 深色缺陷块
        img[140:150, 30:170] = 90  # 第二条缺陷带
    return img


class TestPreprocess:
    def test_to_grayscale_gray(self):
        gray = np.zeros((50, 50), dtype=np.uint8)
        assert ip.to_grayscale(gray).shape == (50, 50)

    def test_to_grayscale_color(self):
        color = np.zeros((50, 50, 3), dtype=np.uint8)
        assert ip.to_grayscale(color).shape == (50, 50)

    def test_denoise_methods(self):
        img = np.random.randint(0, 255, (100, 100), dtype=np.uint8)
        for m in ("gaussian", "median", "bilateral"):
            out = ip.denoise(img, method=m)
            assert out.shape == img.shape

    def test_preprocess_pipeline(self):
        img = make_synthetic_image()
        out = ip.preprocess(img)
        assert out.shape == img.shape
        assert out.dtype == np.uint8

    def test_enhance_contrast(self):
        img = make_synthetic_image()
        out = ip.enhance_contrast(img)
        assert out.shape == img.shape


class TestSegmentation:
    def test_segment_detects_defects(self):
        img = make_synthetic_image(add_defect=True)
        processed = ip.preprocess(img)
        seg = ip.segment_defects(processed)
        assert seg.defect_ratio > 0
        assert len(seg.regions) >= 1

    def test_segment_clean_image_no_defects(self):
        img = make_synthetic_image(add_defect=False)
        processed = ip.preprocess(img)
        seg = ip.segment_defects(processed, min_area=100)
        # 均匀背景应几乎检不出缺陷
        assert seg.defect_ratio < 0.01

    def test_segment_methods(self):
        img = make_synthetic_image()
        processed = ip.preprocess(img)
        for method in ("hybrid", "threshold", "edge"):
            seg = ip.segment_defects(processed, method=method)
            assert seg.binary_mask.shape == img.shape
            assert 0.0 <= seg.defect_ratio <= 1.0

    def test_region_properties(self):
        img = make_synthetic_image()
        processed = ip.preprocess(img)
        seg = ip.segment_defects(processed)
        if seg.regions:
            r = seg.regions[0]
            assert r.area > 0
            assert r.bbox_area >= r.area
            assert 0.0 <= r.fill_ratio <= 1.0


class TestVisualization:
    def test_draw_boxes(self):
        img = make_synthetic_image()
        processed = ip.preprocess(img)
        seg = ip.segment_defects(processed)
        vis = ip.draw_defect_boxes(img, seg.regions)
        assert vis.ndim == 3 and vis.shape[2] == 3
