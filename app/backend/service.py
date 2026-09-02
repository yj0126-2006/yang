# -*- coding: utf-8 -*-
"""
业务服务层
==========
封装缺陷检测的完整业务流程，供 API 与前端 UI 共用：
  读取图像 -> 预处理 -> 缺陷分割 -> 特征提取 -> 机器学习分类 -> 等级判定
  -> 生成可视化结果 -> 持久化到数据库
"""

from __future__ import annotations

import base64
import io
from typing import Dict, Optional

import cv2
import numpy as np

from app.algorithms.classifier import DetectionService
from app.algorithms.feature_extraction import to_feature_row
from app.algorithms.image_processing import draw_defect_boxes, preprocess, segment_defects
from app.backend.database import Database
from app import config


class DefectInspectionService:
    """缺陷检测业务服务。"""

    def __init__(self, database: Optional[Database] = None):
        self.db = database or Database(
            backend=config.DB_CONFIG["backend"],
            sqlite_path=config.DB_CONFIG["sqlite_path"],
            mysql_config=config.DB_CONFIG["mysql"],
        )
        self.detector = DetectionService(model_path=config.MODEL_PATH)

    # ------------------------------------------------------------------ #
    def inspect_image(
        self,
        image_bytes: bytes,
        workpiece_id: str = "WP-001",
        save_record: bool = True,
    ) -> Dict:
        """执行完整检测流程。

        :param image_bytes: 图像二进制数据
        :param workpiece_id: 工件编号
        :param save_record: 是否将检测记录写入数据库
        :return: 检测结果 dict
        """
        # 1) 解码图像
        np_arr = np.frombuffer(image_bytes, np.uint8)
        image = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError("无法解析图像，请上传有效的图片文件")

        # 2) 预处理 + 缺陷分割
        processed = preprocess(image)
        seg = segment_defects(processed, min_area=config.MIN_DEFECT_AREA)

        # 3) 特征提取 + 分类 + 等级判定
        result = self.detector.detect(processed, seg.regions, seg.defect_ratio)

        # 4) 可视化：原图 + 缺陷包围盒
        vis = draw_defect_boxes(image, seg.regions, color=(0, 0, 255))
        _, vis_buf = cv2.imencode(".png", vis)
        vis_b64 = base64.b64encode(vis_buf.tobytes()).decode("utf-8")

        result.update(
            {
                "workpiece_id": workpiece_id,
                "image_width": int(image.shape[1]),
                "image_height": int(image.shape[0]),
                "num_regions": len(seg.regions),
                "segmentation_method": seg.method,
                "visualization_b64": vis_b64,
                "ok": result["severity"] == "合格",
            }
        )

        # 5) 入库
        if save_record:
            record_id = self.db.insert_record(
                workpiece_id=workpiece_id,
                image_name=result.get("image_name", ""),
                image_path=result.get("image_path", ""),
                defect_type=result.get("defect_type", "none"),
                defect_type_zh=result.get("defect_type_zh", "无缺陷"),
                severity=result.get("severity", "合格"),
                confidence=result.get("confidence", 1.0),
                defect_count=result.get("defect_count", 0),
                defect_ratio=result.get("defect_ratio", 0.0),
                features=result.get("features"),
            )
            result["record_id"] = record_id

        return result

    # ------------------------------------------------------------------ #
    def query_records(self, **filters) -> list:
        return self.db.query_records(**filters)

    def stats(self) -> dict:
        return self.db.get_stats()

    def close(self):
        self.db.close()
