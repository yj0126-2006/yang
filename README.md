# yang

课程设计项目：**基于机器视觉的工件表面缺陷检测系统设计与实现**

> 东北大学 NEU 表面缺陷数据集 | OpenCV + Scikit-learn + PyQt5 + SQLite/MySQL

## 项目简介

本项目设计并实现一套基于机器视觉的工件表面缺陷自动检测系统，替代传统人工目检方式，
实现对金属工件表面划痕、凹坑、锈斑、裂纹等常见缺陷的自动识别与分类。

- 检测准确率（验证集）：**94.17%**（随机森林，超过 90% 目标）
- 单张图像处理时间：亚秒级

系统采用 **C/S 架构**：PyQt5 上位机（前端 UI）+ Flask REST API（后端服务）
+ SQLite/MySQL（数据库）+ 图像处理/特征提取/机器学习（≥3 个算法模块），
覆盖"图像上传 → 缺陷分割 → 特征提取 → 类型分类 → 等级判定 → 数据入库 → 历史追溯"完整业务闭环。

## 项目结构

```
yang/
├── README.md              项目说明（本文件）
├── 选题说明.md            选题说明（题目、目标、技术方向、概述）
├── 方案设计.md            方案设计（需求分析、方案对比、技术栈、UI 与算法方案）
├── 学习笔记.md            阶段学习笔记（AI 工具、测试 harness、Git 等）
├── run_server.py          后端服务启动入口（Flask）
├── run_app.py             上位机前端启动入口（PyQt5）
├── requirements.txt       依赖清单
├── app/                   系统源码
│   ├── config.py          系统配置（数据库、模型、API）
│   ├── algorithms/        算法模块（①图像处理 ②特征提取 ③机器学习分类）
│   ├── backend/           后端（Flask API、业务服务层、数据库访问层）
│   └── ui/                PyQt5 上位机界面
├── scripts/
│   ├── convert_yolo_to_class_dirs.py  数据格式转换（GitCode YOLO 版 → 分类目录）
│   ├── preprocess.py      数据预处理程序
│   └── train_model.py     模型训练程序
├── tests/                 pytest 自动化测试
├── models/                训练好的模型与训练报告
├── docs/architecture.md   系统架构说明
├── data/                  数据目录
│   ├── README.md          数据说明（来源链接、下载方式、目录结构、预处理说明）
│   ├── download_data.py   数据下载脚本
│   ├── raw/               原始数据
│   │   ├── NEU-DET/       【按脚本下载】完整原始数据（1800 张，不入库）
│   │   └── samples/       各类别样例图（每类 1 张）
│   └── processed/         预处理后的数据与索引
│       ├── dataset_index.csv   全量图像索引（含 label 标签）
│       ├── class_labels.json   类别 -> 数值标签 映射
│       ├── dataset_stats.json  数据集统计信息
│       └── augmented_samples/  样例图增强演示
└── prompt/                AI 工具使用提示词追溯记录（JSON）
```

## 数据来源

本项目采用 **NEU surface defect database**（东北大学表面缺陷数据库）作为核心公开数据集，
包含 6 类典型表面缺陷、共 1800 张 200×200 灰度图像（每类 300 张）。

**已验证可用的下载链接：**

| 来源 | 链接 |
|------|------|
| 官方主页（东北大学） | http://faculty.neu.edu.cn/songkechen/zh_CN/zdylm/263270/list/index.htm |
| Kaggle 镜像 | https://www.kaggle.com/datasets/kaustubhdikshit/neu-surface-defect-database |
| GitCode 镜像（本项目实际使用） | https://gitcode.com/open-source-toolkit/fa031 |
| 官方备用地址 | http://faculty.neu.edu.cn/yunhyan/NEU_surface_defect_database.html |

**下载方式（GitCode 国内镜像，速度快）：**
```bash
git clone --depth 1 https://gitcode.com/open-source-toolkit/fa031.git data/raw/gitcode_neu
tar -xf data/raw/gitcode_neu/NEU-DET.zip -C data/raw/
python scripts/convert_yolo_to_class_dirs.py   # YOLO 格式 -> 分类目录结构
python scripts/preprocess.py                   # 生成索引与统计
```

完整原始数据（约 27 MB）体积较大，不随仓库分发，请按上述脚本下载；仓库内
`data/raw/samples/` 保留了每类 1 张样例图用于快速预览。详细说明见 [data/README.md](data/README.md)。

## 数据预处理

预处理程序位于 `scripts/preprocess.py`，处理流程：

1. **灰度化**：统一转为灰度图；
2. **尺寸统一**：resize 至 200×200；
3. **像素归一化**：[0, 255] → [0, 1]；
4. **图像增强**：旋转、水平翻转、亮度调整、高斯噪声（提升模型泛化能力，固定随机种子保证可复现）。

预处理输出：
- `data/processed/dataset_index.csv`：全量图像索引，含 `label` 标签，可直接用于机器学习分类；
- `data/processed/class_labels.json`：类别映射；
- `data/processed/dataset_stats.json`：数据集统计信息。

## 系统运行

```bash
# 1. 安装依赖
pip install -r requirements.txt

# 2. 训练模型（仓库已提供训练好的模型，可跳过）
python scripts/train_model.py

# 3. 启动后端服务（终端 1）
python run_server.py        # 监听 http://127.0.0.1:5000

# 4. 启动上位机（终端 2）
python run_app.py

# 5. 运行自动化测试
python -m pytest tests
```

REST API 接口：

| 接口 | 说明 |
|------|------|
| `POST /api/detect` | 上传图像进行缺陷检测，返回缺陷类型/置信度/等级/可视化图 |
| `GET /api/records` | 查询历史检测记录（支持工件号/缺陷类型/日期过滤） |
| `GET /api/stats` | 检测统计（总数/按类型分布/按等级分布） |
| `GET /api/health` | 健康检查 |

详细架构见 [docs/architecture.md](docs/architecture.md)。

## 环境依赖

- Python 3.9+
- OpenCV（opencv-python）
- NumPy、Pandas
- Scikit-learn（SVM + 随机森林）
- Flask、Flask-CORS（后端服务）
- PyQt5（上位机界面）
- SQLite（内置，默认）/ MySQL 8.0（可选）

```bash
pip install -r requirements.txt
```

## 文档索引

| 文档 | 说明 |
|------|------|
| [选题说明.md](选题说明.md) | 选题背景、目标、技术方向与项目概述 |
| [方案设计.md](方案设计.md) | 需求分析、方案对比与选择、技术栈、UI 与算法方案 |
| [学习笔记.md](学习笔记.md) | 阶段学习记录 |
| [docs/architecture.md](docs/architecture.md) | 系统架构、技术方向映射、运行方式 |
| [data/README.md](data/README.md) | 数据来源与预处理详细说明 |
| prompt/ | AI 工具使用提示词追溯记录 |

## 进度

- [x] 选题说明
- [x] 方案设计
- [x] 数据来源整理（NEU 公开数据集，GitCode 镜像实际下载）
- [x] 数据预处理（索引、统计、增强演示）
- [x] 缺陷检测算法开发（图像处理 / 特征提取 / 机器学习分类）
- [x] 机器学习分类模型训练（随机森林验证精度 94.17%）
- [x] 上位机界面开发（PyQt5）
- [x] 数据库集成与系统联调（SQLite 线程安全、端到端 API 验证通过）
- [ ] 设计报告
- [ ] 演示视频
- [ ] 答辩 PPT
