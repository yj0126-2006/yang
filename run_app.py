# -*- coding: utf-8 -*-
"""
上位机前端启动入口（PyQt5 桌面端）
====================================
启动工件表面缺陷检测上位机界面。需先启动后端服务（run_server.py）。

用法：
  python run_app.py
"""
from app.ui.main_window import main

if __name__ == "__main__":
    main()
