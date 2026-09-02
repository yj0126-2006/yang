# -*- coding: utf-8 -*-
"""
技术方向③：机器学习缺陷分类模块（Scikit-learn）
====================================================
基于提取的特征向量，使用 SVM 与随机森林两类分类器对缺陷类型进行自动识别，
并输出置信度与缺陷严重等级判定。

包含功能：
  1. 模型训练（SVM-RBF / 随机森林）
  2. 模型持久化（joblib 保存 / 加载）
  3. 单张图像缺陷分类 + 置信度
  4. 缺陷严重等级判定（基于缺陷面积占比与数量）
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import joblib
import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC

from .feature_extraction import FEATURE_COLUMNS, to_feature_row

# 6 类缺陷中文名（与数据预处理 class_labels.json 保持一致）
CLASS_NAMES_ZH = {
    "crazing": "开裂",
    "inclusion": "夹杂物",
    "patches": "斑块",
    "pitted_surface": "麻点",
    "rolled-in_scale": "轧制氧化皮",
    "scratches": "划痕",
}


# --------------------------------------------------------------------------- #
# 等级判定
# --------------------------------------------------------------------------- #
def severity_level(defect_ratio: float, defect_count: int) -> Tuple[str, str]:
    """根据缺陷面积占比与数量判定严重等级。

    :return: (等级名称, 等级说明)
    """
    if defect_ratio >= 0.08 or defect_count >= 5:
        return "严重", "缺陷面积占比大或数量多，建议返修"
    if defect_ratio >= 0.03 or defect_count >= 2:
        return "中等", "存在明显缺陷，建议复检"
    if defect_ratio > 0.001 or defect_count >= 1:
        return "轻微", "存在轻微缺陷，可观察"
    return "合格", "未检出明显缺陷"


# --------------------------------------------------------------------------- #
# 分类器封装
# --------------------------------------------------------------------------- #
class DefectClassifier:
    """缺陷类型分类器（支持 SVM 与随机森林）。"""

    def __init__(self, model_type: str = "svm", random_state: int = 42):
        self.model_type = model_type.lower()
        self.random_state = random_state
        self.model = self._build_model()
        self.classes_: Optional[np.ndarray] = None
        self.label_names_: List[str] = []

    def _build_model(self):
        if self.model_type == "rf":
            return RandomForestClassifier(
                n_estimators=200, max_depth=None,
                random_state=self.random_state, n_jobs=-1,
            )
        # 使用 CalibratedClassifierCV 提供概率/置信度输出，
        # 替代已弃用的 SVC(probability=True)
        base_svc = SVC(kernel="rbf", C=10.0, gamma="scale",
                       random_state=self.random_state)
        return CalibratedClassifierCV(base_svc, cv=3, ensemble=False)

    # ---- 训练 ----
    def train(self, X: np.ndarray, y: np.ndarray, labels: List[str]) -> dict:
        """训练并返回评估指标（内部做 80/20 划分）。"""
        X_train, X_val, y_train, y_val = train_test_split(
            X, y, test_size=0.2, random_state=self.random_state, stratify=y
        )
        self.model.fit(X_train, y_train)
        self.classes_ = self.model.classes_
        self.label_names_ = labels

        y_pred = self.model.predict(X_val)
        acc = float(accuracy_score(y_val, y_pred))
        report = classification_report(
            y_val, y_pred,
            target_names=[labels[int(c)] for c in self.classes_],
            output_dict=True, zero_division=0,
        )
        return {
            "model_type": self.model_type,
            "val_accuracy": round(acc, 4),
            "val_samples": int(len(y_val)),
            "classification_report": report,
        }

    # ---- 预测 ----
    def predict(self, X: np.ndarray) -> Tuple[int, str, float]:
        """预测单条样本，返回 (类别索引, 类别名, 置信度)。"""
        if self.model is None or self.classes_ is None:
            raise RuntimeError("模型尚未训练或加载")
        proba = self.model.predict_proba(X.reshape(1, -1))[0]
        idx = int(np.argmax(proba))
        confidence = float(proba[idx])
        cls_name = self.label_names_[int(self.classes_[idx])]
        return idx, cls_name, confidence

    def predict_batch(self, X: np.ndarray) -> np.ndarray:
        """批量预测，返回类别索引数组。"""
        return self.model.predict(X)

    # ---- 持久化 ----
    def save(self, path: Path):
        """保存模型与元信息。"""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(
            {
                "model": self.model,
                "model_type": self.model_type,
                "classes": self.classes_,
                "label_names": self.label_names_,
                "feature_columns": FEATURE_COLUMNS,
            },
            path,
        )

    @classmethod
    def load(cls, path: Path) -> "DefectClassifier":
        data = joblib.load(path)
        obj = cls(model_type=data["model_type"])
        obj.model = data["model"]
        obj.classes_ = data["classes"]
        obj.label_names_ = data["label_names"]
        return obj


# --------------------------------------------------------------------------- #
# 高层检测服务（供 API / UI 调用）
# --------------------------------------------------------------------------- #
class DetectionService:
    """缺陷检测服务：图像 -> 预处理 -> 分割 -> 特征 -> 分类 -> 等级判定。"""

    def __init__(self, model_path: Optional[Path] = None):
        self.classifier: Optional[DefectClassifier] = None
        if model_path is not None and Path(model_path).exists():
            self.classifier = DefectClassifier.load(model_path)

    def set_model(self, classifier: DefectClassifier):
        self.classifier = classifier

    def detect(self, gray: np.ndarray, regions, defect_ratio: float) -> Dict:
        """基于已分割结果做分类与等级判定。"""
        from .feature_extraction import extract_feature_vector
        feats = extract_feature_vector(gray, regions)
        row = to_feature_row(feats)

        result = {
            "features": feats,
            "defect_count": int(feats.get("defect_count", 0)),
            "defect_ratio": round(defect_ratio, 6),
        }

        if self.classifier is not None and feats.get("defect_count", 0) > 0:
            _, cls_name, confidence = self.classifier.predict(row)
            result["defect_type"] = cls_name
            result["defect_type_zh"] = CLASS_NAMES_ZH.get(cls_name, cls_name)
            result["confidence"] = round(confidence, 4)
        else:
            result["defect_type"] = "none"
            result["defect_type_zh"] = "无缺陷"
            result["confidence"] = 1.0

        level, note = severity_level(result["defect_ratio"], result["defect_count"])
        result["severity"] = level
        result["severity_note"] = note
        return result


def load_class_labels(path: Path) -> Dict[str, int]:
    """读取 data/processed/class_labels.json。"""
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)
