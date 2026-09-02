# -*- coding: utf-8 -*-
"""分类器与特征提取模块测试。"""
import numpy as np
import pytest

from app.algorithms.classifier import DefectClassifier, severity_level
from app.algorithms.feature_extraction import (
    FEATURE_COLUMNS, extract_feature_vector, to_feature_row,
)
from app.algorithms.image_processing import segment_defects


class TestSeverity:
    def test_levels(self):
        assert severity_level(0.001, 1)[0] == "轻微"
        assert severity_level(0.05, 1)[0] == "中等"
        assert severity_level(0.15, 1)[0] == "严重"
        assert severity_level(0.0, 0)[0] == "合格"
        assert severity_level(0.001, 6)[0] == "严重"


class TestFeatureExtraction:
    def test_feature_vector_shape(self):
        # 合成缺陷图像
        img = np.full((200, 200), 180, dtype=np.uint8)
        img[60:100, 80:120] = 40
        processed = img
        seg = segment_defects(processed)
        feats = extract_feature_vector(processed, seg.regions)
        row = to_feature_row(feats)
        assert row.shape == (len(FEATURE_COLUMNS),)
        assert len(feats) >= len(FEATURE_COLUMNS)

    def test_feature_keys(self):
        img = np.full((200, 200), 180, dtype=np.uint8)
        img[50:90, 50:120] = 30
        seg = segment_defects(img)
        feats = extract_feature_vector(img, seg.regions)
        for col in FEATURE_COLUMNS:
            assert col in feats, f"缺失特征列 {col}"


class TestClassifier:
    def test_train_and_predict(self):
        # 构造两类可区分样本
        rng = np.random.RandomState(42)
        X = np.vstack([
            rng.normal(10, 2, (40, 5)),
            rng.normal(50, 2, (40, 5)),
        ])
        y = np.array([0] * 40 + [1] * 40)

        clf = DefectClassifier(model_type="svm")
        report = clf.train(X, y, ["class_a", "class_b"])
        assert 0.0 <= report["val_accuracy"] <= 1.0

        idx, name, conf = clf.predict(X[0])
        assert name in ("class_a", "class_b")
        assert 0.0 <= conf <= 1.0

    def test_save_load(self, tmp_path):
        rng = np.random.RandomState(1)
        X = np.vstack([rng.normal(0, 1, (20, 4)), rng.normal(5, 1, (20, 4))])
        y = np.array([0] * 20 + [1] * 20)
        clf = DefectClassifier(model_type="rf")
        clf.train(X, y, ["a", "b"])
        path = tmp_path / "model.joblib"
        clf.save(path)
        loaded = DefectClassifier.load(path)
        idx, name, conf = loaded.predict(X[0])
        assert name in ("a", "b")
