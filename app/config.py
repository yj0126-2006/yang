# -*- coding: utf-8 -*-
"""系统配置。"""
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent  # 项目根目录

# 数据库配置
DB_CONFIG = {
    "backend": "sqlite",          # sqlite / mysql
    "sqlite_path": str(BASE_DIR / "data" / "defect_system.db"),
    "mysql": {                     # 安装 MySQL 后可按需启用
        "host": "localhost",
        "port": 3306,
        "user": "root",
        "password": "",
        "database": "defect_system",
    },
}

# 模型路径
MODEL_PATH = BASE_DIR / "models" / "defect_classifier.joblib"
CLASS_LABELS_PATH = BASE_DIR / "data" / "processed" / "class_labels.json"

# API 服务
API_HOST = "127.0.0.1"
API_PORT = 5000

# 检测参数
MIN_DEFECT_AREA = 30
