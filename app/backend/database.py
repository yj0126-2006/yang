# -*- coding: utf-8 -*-
"""
数据库模块（数据管理）
======================
检测记录与统计数据的持久化存储。
- 默认使用 SQLite（零配置、开箱即用，便于课程演示）
- 支持通过配置切换到 MySQL（与方案设计中的 MySQL 8.0 保持一致）

线程安全说明：
  Flask 以多线程方式处理并发请求，而 SQLite 连接默认只能在其创建线程内使用。
  本模块使用 threading.local 为每个线程维护独立的数据库连接，避免跨线程使用
  连接导致的 "SQLite objects created in a thread can only be used in that same
  thread" 错误。

表结构：
  detection_records  检测记录表
"""

from __future__ import annotations

import json
import sqlite3
import threading
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional


# --------------------------------------------------------------------------- #
# SQL 定义
# --------------------------------------------------------------------------- #
CREATE_TABLE_SQL = """
CREATE TABLE IF NOT EXISTS detection_records (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    workpiece_id TEXT NOT NULL,
    image_name TEXT,
    image_path TEXT,
    defect_type TEXT,
    defect_type_zh TEXT,
    severity TEXT,
    confidence REAL,
    defect_count INTEGER,
    defect_ratio REAL,
    features TEXT,
    detect_time TEXT
);
"""

INSERT_SQL = """
INSERT INTO detection_records
(workpiece_id, image_name, image_path, defect_type, defect_type_zh,
 severity, confidence, defect_count, defect_ratio, features, detect_time)
VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
"""


# --------------------------------------------------------------------------- #
# 数据库封装（SQLite / MySQL 抽象）
# --------------------------------------------------------------------------- #
class Database:
    """检测记录数据库。默认 SQLite；backend='mysql' 时使用 MySQL。

    连接采用线程本地（threading.local）管理：每个线程首次访问时创建独立连接，
    保证 Flask 多线程请求下每个线程使用的连接都是其自身创建的。
    """

    def __init__(
        self,
        backend: str = "sqlite",
        sqlite_path: str = "data/defect_system.db",
        mysql_config: Optional[Dict[str, Any]] = None,
    ):
        self.backend = backend.lower()
        self.sqlite_path = sqlite_path
        self.mysql_config = mysql_config or {}
        self._local = threading.local()
        self._init_tables()

    # ---------------- 连接 ----------------
    def _get_conn(self):
        """获取当前线程的数据库连接（懒创建）。"""
        conn = getattr(self._local, "conn", None)
        if conn is None:
            if self.backend == "mysql":
                conn = self._connect_mysql()
            else:
                Path(self.sqlite_path).parent.mkdir(parents=True, exist_ok=True)
                conn = sqlite3.connect(self.sqlite_path)
                conn.row_factory = sqlite3.Row
            self._local.conn = conn
        return conn

    def _connect_mysql(self):
        import pymysql

        return pymysql.connect(
            host=self.mysql_config.get("host", "localhost"),
            port=self.mysql_config.get("port", 3306),
            user=self.mysql_config.get("user", "root"),
            password=self.mysql_config.get("password", ""),
            database=self.mysql_config.get("database", "defect_system"),
            charset="utf8mb4",
            cursorclass=pymysql.cursors.DictCursor,
        )

    def _init_tables(self):
        conn = self._get_conn()
        with conn:
            if self.backend == "mysql":
                cur = conn.cursor()
                cur.execute(CREATE_TABLE_SQL)
                cur.close()
            else:
                conn.execute(CREATE_TABLE_SQL)

    # ---------------- 写入 ----------------
    def insert_record(
        self,
        workpiece_id: str,
        image_name: str,
        image_path: str,
        defect_type: str,
        defect_type_zh: str,
        severity: str,
        confidence: float,
        defect_count: int,
        defect_ratio: float,
        features: Optional[Dict] = None,
        detect_time: Optional[str] = None,
    ) -> int:
        detect_time = detect_time or datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        params = (
            workpiece_id, image_name, image_path, defect_type, defect_type_zh,
            severity, float(confidence), int(defect_count), float(defect_ratio),
            json.dumps(features, ensure_ascii=False) if features else None,
            detect_time,
        )
        conn = self._get_conn()
        with conn:
            cur = conn.cursor()
            cur.execute(INSERT_SQL, params)
            new_id = int(cur.lastrowid)
            if self.backend != "mysql":
                cur.close()
            return new_id

    # ---------------- 查询 ----------------
    def query_records(
        self,
        limit: int = 100,
        workpiece_id: Optional[str] = None,
        defect_type: Optional[str] = None,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
    ) -> List[Dict]:
        sql = "SELECT * FROM detection_records WHERE 1=1"
        params: List = []
        if workpiece_id:
            sql += " AND workpiece_id = ?"
            params.append(workpiece_id)
        if defect_type:
            sql += " AND defect_type = ?"
            params.append(defect_type)
        if start_date:
            sql += " AND detect_time >= ?"
            params.append(start_date)
        if end_date:
            sql += " AND detect_time <= ?"
            params.append(end_date)
        sql += " ORDER BY id DESC LIMIT ?"
        params.append(int(limit))

        conn = self._get_conn()
        with conn:
            cur = conn.cursor()
            cur.execute(sql, params)
            rows = cur.fetchall()
            if self.backend != "mysql":
                rows = [dict(r) for r in rows]
                cur.close()
        for r in rows:
            if r.get("features"):
                try:
                    r["features"] = json.loads(r["features"])
                except (json.JSONDecodeError, TypeError):
                    r["features"] = None
        return rows

    def get_stats(self) -> Dict[str, Any]:
        """统计信息：总记录数、按缺陷类型分布、按等级分布。"""
        total = self._count("SELECT COUNT(*) AS c FROM detection_records")
        by_type = self._group("defect_type")
        by_severity = self._group("severity")
        return {
            "total_records": total,
            "by_defect_type": by_type,
            "by_severity": by_severity,
        }

    def _count(self, sql: str) -> int:
        conn = self._get_conn()
        with conn:
            cur = conn.cursor()
            cur.execute(sql)
            row = cur.fetchone()
            if self.backend != "mysql":
                cur.close()
            val = int(row["c"]) if row else 0
            return val

    def _group(self, column: str) -> Dict[str, int]:
        conn = self._get_conn()
        with conn:
            cur = conn.cursor()
            cur.execute(f"SELECT {column} AS k, COUNT(*) AS c FROM detection_records GROUP BY {column}")
            rows = cur.fetchall()
            if self.backend != "mysql":
                rows = [dict(r) for r in rows]
                cur.close()
        return {str(r["k"]): int(r["c"]) for r in rows if r["k"] is not None}

    # ---------------- 生命周期 ----------------
    def close(self):
        """关闭当前线程持有的数据库连接。"""
        conn = getattr(self._local, "conn", None)
        if conn is not None:
            try:
                conn.close()
            except Exception:  # noqa: BLE001
                pass
            self._local.conn = None

    def __del__(self):
        try:
            self.close()
        except Exception:  # noqa: BLE001
            pass
