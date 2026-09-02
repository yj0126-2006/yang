# -*- coding: utf-8 -*-
"""
后端服务启动入口
================
启动 Flask REST API 服务（默认 127.0.0.1:5000）。

用法：
  python run_server.py
"""
from app import config
from app.backend.api import init_app, run_server
from app.backend.service import DefectInspectionService

if __name__ == "__main__":
    service = DefectInspectionService()
    init_app(service)
    print(f"后端服务启动：http://{config.API_HOST}:{config.API_PORT}")
    run_server(config.API_HOST, config.API_PORT)
