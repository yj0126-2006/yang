# -*- coding: utf-8 -*-
"""数据库模块测试（使用临时 SQLite 数据库）。"""
from app.backend.database import Database


class TestDatabase:
    def setup_method(self):
        import tempfile
        from pathlib import Path
        self._tmp = tempfile.TemporaryDirectory()
        self.db = Database(backend="sqlite", sqlite_path=str(Path(self._tmp.name) / "test.db"))

    def teardown_method(self):
        self.db.close()
        self._tmp.cleanup()

    def test_insert_and_query(self):
        rid = self.db.insert_record(
            workpiece_id="WP-001", image_name="a.jpg", image_path="a.jpg",
            defect_type="scratches", defect_type_zh="划痕", severity="中等",
            confidence=0.92, defect_count=2, defect_ratio=0.04,
            features={"gray_mean": 120.0},
        )
        assert rid > 0

        rows = self.db.query_records()
        assert len(rows) == 1
        assert rows[0]["defect_type"] == "scratches"
        assert rows[0]["features"]["gray_mean"] == 120.0

    def test_query_filters(self):
        self.db.insert_record("WP-1", "a.jpg", "a", "crazing", "开裂", "轻微", 0.8, 1, 0.01)
        self.db.insert_record("WP-2", "b.jpg", "b", "scratches", "划痕", "严重", 0.9, 3, 0.1)
        assert len(self.db.query_records(workpiece_id="WP-1")) == 1
        assert len(self.db.query_records(defect_type="scratches")) == 1
        assert len(self.db.query_records()) == 2

    def test_stats(self):
        self.db.insert_record("WP-1", "a.jpg", "a", "crazing", "开裂", "轻微", 0.8, 1, 0.01)
        self.db.insert_record("WP-2", "b.jpg", "b", "scratches", "划痕", "严重", 0.9, 3, 0.1)
        stats = self.db.get_stats()
        assert stats["total_records"] == 2
        assert stats["by_defect_type"]["crazing"] == 1
        assert stats["by_severity"]["严重"] == 1
