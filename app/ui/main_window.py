# -*- coding: utf-8 -*-
"""
前端 UI：PyQt5 桌面端上位机
==========================
工件表面缺陷检测系统上位机界面：
  - 左侧：图像显示区（原图 / 缺陷标记结果）
  - 右侧：控制面板（选择图像、工件编号、开始检测）
  - 底部：检测结果信息 + 历史记录查询
"""

from __future__ import annotations

import base64
import io
import sys
from pathlib import Path

import requests
from PyQt5.QtCore import Qt
from PyQt5.QtGui import QPixmap, QImage
from PyQt5.QtWidgets import (
    QApplication, QMainWindow, QWidget, QLabel, QPushButton, QVBoxLayout,
    QHBoxLayout, QFileDialog, QLineEdit, QGroupBox, QFormLayout,
    QTableWidget, QTableWidgetItem, QHeaderView, QSplitter, QMessageBox,
    QTextEdit,
)

from app import config

API_BASE = f"http://{config.API_HOST}:{config.API_PORT}"


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("工件表面缺陷检测系统（上位机）")
        self.resize(1200, 760)
        self._image_bytes: bytes | None = None
        self._build_ui()

    # ------------------------------------------------------------------ #
    def _build_ui(self):
        central = QWidget()
        self.setCentralWidget(central)
        root = QVBoxLayout(central)

        splitter = QSplitter(Qt.Horizontal)

        # ---- 左侧：图像显示 ----
        left = QWidget()
        left_layout = QVBoxLayout(left)
        self.img_label = QLabel("请选择工件表面图像")
        self.img_label.setAlignment(Qt.AlignCenter)
        self.img_label.setStyleSheet("background:#222; color:#aaa; border:1px solid #555;")
        self.img_label.setMinimumSize(560, 480)
        left_layout.addWidget(self.img_label)

        # ---- 右侧：控制面板 ----
        right = QWidget()
        right_layout = QVBoxLayout(right)

        ctrl_box = QGroupBox("检测控制")
        form = QFormLayout(ctrl_box)
        self.workpiece_input = QLineEdit("WP-001")
        form.addRow("工件编号：", self.workpiece_input)
        right_layout.addWidget(ctrl_box)

        self.btn_open = QPushButton("1. 选择图像")
        self.btn_detect = QPushButton("2. 开始检测")
        self.btn_detect.setEnabled(False)
        self.btn_open.clicked.connect(self.open_image)
        self.btn_detect.clicked.connect(self.run_detect)
        right_layout.addWidget(self.btn_open)
        right_layout.addWidget(self.btn_detect)

        result_box = QGroupBox("检测结果")
        result_layout = QVBoxLayout(result_box)
        self.result_text = QTextEdit()
        self.result_text.setReadOnly(True)
        self.result_text.setMaximumHeight(180)
        result_layout.addWidget(self.result_text)
        right_layout.addWidget(result_box)

        query_box = QGroupBox("历史记录查询")
        query_layout = QVBoxLayout(query_box)
        self.btn_query = QPushButton("查询最近记录")
        self.btn_query.clicked.connect(self.query_records)
        query_layout.addWidget(self.btn_query)
        self.table = QTableWidget(0, 6)
        self.table.setHorizontalHeaderLabels(
            ["ID", "工件号", "缺陷类型", "等级", "置信度", "检测时间"]
        )
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        query_layout.addWidget(self.table)
        right_layout.addWidget(query_box)

        splitter.addWidget(left)
        splitter.addWidget(right)
        splitter.setSizes([620, 560])
        root.addWidget(splitter)

    # ------------------------------------------------------------------ #
    def open_image(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "选择图像", "", "图像文件 (*.png *.jpg *.jpeg *.bmp)"
        )
        if not path:
            return
        with open(path, "rb") as f:
            self._image_bytes = f.read()
        pixmap = QPixmap(path)
        self.img_label.setPixmap(
            pixmap.scaled(self.img_label.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation)
        )
        self.btn_detect.setEnabled(True)
        self.result_text.clear()
        self.result_text.append(f"已加载图像：{Path(path).name}")

    # ------------------------------------------------------------------ #
    def run_detect(self):
        if not self._image_bytes:
            QMessageBox.warning(self, "提示", "请先选择图像")
            return
        workpiece = self.workpiece_input.text().strip() or "WP-001"
        try:
            resp = requests.post(
                f"{API_BASE}/api/detect",
                files={"image": ("capture.png", self._image_bytes, "image/png")},
                data={"workpiece_id": workpiece},
                timeout=30,
            )
            resp.raise_for_status()
            payload = resp.json()
        except Exception as e:  # noqa: BLE001
            QMessageBox.critical(self, "检测失败", f"无法连接检测服务：{e}\n请确认后端 API 已启动。")
            return

        if not payload.get("success"):
            QMessageBox.critical(self, "检测失败", payload.get("error", "未知错误"))
            return

        data = payload["data"]
        # 显示可视化结果
        if data.get("visualization_b64"):
            img_bytes = base64.b64decode(data["visualization_b64"])
            qimg = QImage.fromData(img_bytes)
            self.img_label.setPixmap(
                QPixmap.fromImage(qimg).scaled(
                    self.img_label.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation
                )
            )

        lines = [
            f"工件编号：{data.get('workpiece_id')}",
            f"缺陷类型：{data.get('defect_type_zh')}（{data.get('defect_type')}）",
            f"严重等级：{data.get('severity')} —— {data.get('severity_note')}",
            f"置信度：{data.get('confidence')}",
            f"缺陷数量：{data.get('defect_count')}",
            f"缺陷面积占比：{data.get('defect_ratio')}",
            f"分割方法：{data.get('segmentation_method')}",
            f"记录ID：{data.get('record_id')}",
        ]
        self.result_text.clear()
        self.result_text.append("\n".join(lines))
        self.query_records()

    # ------------------------------------------------------------------ #
    def query_records(self):
        try:
            resp = requests.get(f"{API_BASE}/api/records", params={"limit": 20}, timeout=15)
            resp.raise_for_status()
            rows = resp.json().get("data", [])
        except Exception as e:  # noqa: BLE001
            self.result_text.append(f"[记录查询失败] {e}")
            return
        self.table.setRowCount(len(rows))
        for i, r in enumerate(rows):
            values = [
                str(r.get("id", "")), r.get("workpiece_id", ""),
                r.get("defect_type_zh", ""), r.get("severity", ""),
                str(r.get("confidence", "")), r.get("detect_time", ""),
            ]
            for j, v in enumerate(values):
                self.table.setItem(i, j, QTableWidgetItem(v))


def main():
    app = QApplication(sys.argv)
    win = MainWindow()
    win.show()
    sys.exit(app.exec_())


if __name__ == "__main__":
    main()
