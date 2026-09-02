# -*- coding: utf-8 -*-
"""后端 API 测试（使用 Flask 测试客户端 + 内存/临时数据库）。"""
import io
import tempfile
from pathlib import Path

import numpy as np
import pytest

from app.backend.api import app, init_app
from app.backend.service import DefectInspectionService


@pytest.fixture()
def client():
    tmp = tempfile.TemporaryDirectory()
    db_path = str(Path(tmp.name) / "test_api.db")
    # 使用真实服务实例（模型文件不存在时自动降级为"无缺陷"判定），验证 API 链路
    from app.backend.database import Database
    service = DefectInspectionService(
        database=Database(backend="sqlite", sqlite_path=db_path)
    )
    init_app(service)
    app.config["TESTING"] = True
    with app.test_client() as c:
        yield c
    service.db.close()
    tmp.cleanup()


def make_png_bytes() -> bytes:
    import cv2
    img = np.full((200, 200), 180, dtype=np.uint8)
    img[60:100, 80:120] = 40
    ok, buf = cv2.imencode(".png", img)
    assert ok
    return buf.tobytes()


def test_health(client):
    resp = client.get("/api/health")
    assert resp.status_code == 200
    assert resp.get_json()["status"] == "ok"


def test_detect_missing_image(client):
    resp = client.post("/api/detect", data={})
    assert resp.status_code == 400


def test_detect_valid_image(client):
    data = {
        "image": (io.BytesIO(make_png_bytes()), "test.png"),
        "workpiece_id": "WP-API",
    }
    resp = client.post(
        "/api/detect",
        data=data,
        content_type="multipart/form-data",
    )
    assert resp.status_code == 200
    payload = resp.get_json()
    assert payload["success"] is True
    result = payload["data"]
    assert result["workpiece_id"] == "WP-API"
    assert "severity" in result
    assert "visualization_b64" in result


def test_records_and_stats(client):
    # 先写入一条记录
    client.post(
        "/api/detect",
        data={"image": (io.BytesIO(make_png_bytes()), "test.png"), "workpiece_id": "WP-X"},
        content_type="multipart/form-data",
    )
    resp = client.get("/api/records")
    assert resp.status_code == 200
    assert resp.get_json()["count"] >= 1

    resp = client.get("/api/stats")
    assert resp.status_code == 200
    assert "total_records" in resp.get_json()["data"]
