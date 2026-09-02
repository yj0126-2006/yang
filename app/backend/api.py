# -*- coding: utf-8 -*-
"""
后端服务：Flask REST API
=========================
承载系统业务逻辑，向客户端（PyQt5 桌面端 / Web 端）提供检测与数据管理接口。

接口列表：
  GET  /api/health            健康检查
  POST /api/detect            图像缺陷检测（multipart 上传图片）
  GET  /api/records           历史检测记录查询（支持按工件号/缺陷类型/日期过滤）
  GET  /api/stats             检测统计
"""

from __future__ import annotations

from flask import Flask, jsonify, request
from flask_cors import CORS

from app.backend.service import DefectInspectionService

app = Flask(__name__)
CORS(app)

service: DefectInspectionService = None  # type: ignore


def init_app(inspection_service: DefectInspectionService) -> Flask:
    global service
    service = inspection_service
    return app


@app.route("/api/health", methods=["GET"])
def health():
    return jsonify({"status": "ok", "service": "defect-inspection-system"})


@app.route("/api/detect", methods=["POST"])
def detect():
    """接收图像文件，返回检测结果与可视化图（base64）。"""
    if "image" not in request.files:
        return jsonify({"error": "缺少 image 文件字段"}), 400
    file = request.files["image"]
    workpiece_id = request.form.get("workpiece_id", "WP-001")
    data = file.read()
    if not data:
        return jsonify({"error": "上传的文件为空"}), 400
    try:
        result = service.inspect_image(data, workpiece_id=workpiece_id)
        # 去除过大的可视化数据可自行决定；默认保留以便前端展示
        return jsonify({"success": True, "data": result}), 200
    except ValueError as e:
        return jsonify({"error": str(e)}), 400
    except Exception as e:  # noqa: BLE001
        return jsonify({"error": f"检测失败：{e}"}), 500


@app.route("/api/records", methods=["GET"])
def records():
    limit = request.args.get("limit", 100, type=int)
    workpiece_id = request.args.get("workpiece_id", type=str)
    defect_type = request.args.get("defect_type", type=str)
    start_date = request.args.get("start_date", type=str)
    end_date = request.args.get("end_date", type=str)
    rows = service.query_records(
        limit=min(limit, 500),
        workpiece_id=workpiece_id,
        defect_type=defect_type,
        start_date=start_date,
        end_date=end_date,
    )
    return jsonify({"success": True, "data": rows, "count": len(rows)})


@app.route("/api/stats", methods=["GET"])
def stats():
    return jsonify({"success": True, "data": service.stats()})


def run_server(host: str = "127.0.0.1", port: int = 5000):
    app.run(host=host, port=port, debug=False)


if __name__ == "__main__":
    from app import config

    srv = DefectInspectionService()
    init_app(srv)
    run_server(config.API_HOST, config.API_PORT)
