# yang

课程设计项目：**基于机器视觉的工件表面缺陷检测系统设计与实现**

> 东北大学 NEU 表面缺陷数据集 | OpenCV + Scikit-learn + PyQt5 + MySQL

## 项目简介

本项目设计并实现一套基于机器视觉的工件表面缺陷自动检测系统，替代传统人工目检方式，
实现对金属工件表面划痕、凹坑、锈斑、裂纹等常见缺陷的自动识别与分类。

- 检测准确率目标：≥ 90%
- 单张图像处理时间目标：≤ 500ms

## 项目结构

```
yang/
├── README.md              项目说明（本文件）
├── 选题说明.md            选题说明（题目、目标、技术方向、概述）
├── 方案设计.md            方案设计（需求分析、方案对比、技术栈、UI 与算法方案）
├── 学习笔记.md            阶段学习笔记（AI 工具、测试 harness、Git 等）
├── data/                  数据目录
│   ├── README.md          数据说明（来源链接、下载方式、目录结构、预处理说明）
│   ├── download_data.py   数据下载脚本（Kaggle 匿名直链）
│   ├── raw/               原始数据
│   │   ├── NEU-DET/       【按脚本下载】完整原始数据（1800 张，不入库）
│   │   └── samples/       各类别样例图（每类 1 张）
│   └── processed/         预处理后的数据与索引
│       ├── dataset_index.csv   全量图像索引（含 label 标签）
│       ├── class_labels.json   类别 -> 数值标签 映射
│       ├── dataset_stats.json  数据集统计信息
│       └── augmented_samples/  样例图增强演示
├── scripts/
│   └── preprocess.py      数据预处理程序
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
| 官方备用地址 | http://faculty.neu.edu.cn/yunhyan/NEU_surface_defect_database.html |

**下载方式：**
```bash
python data/download_data.py        # 一键下载并解压到 data/raw/NEU-DET/
```

完整原始数据（约 27 MB）体积较大，不随仓库分发，请按上述脚本下载；仓库内
`data/raw/samples/` 保留了每类 1 张样例图用于快速预览。详细说明见 [data/README.md](data/README.md)。

## 数据预处理

预处理程序位于 `scripts/preprocess.py`，处理流程：

1. **灰度化**：统一转为灰度图；
2. **尺寸统一**：resize 至 200×200；
3. **像素归一化**：[0, 255] → [0, 1]；
4. **图像增强**：旋转、水平翻转、亮度调整、高斯噪声（提升模型泛化能力）。

运行方式：
```bash
python scripts/preprocess.py            # 生成索引、统计与样例增强演示
python scripts/preprocess.py --augment  # 对全量数据做增强并输出增强索引
```

预处理输出：
- `data/processed/dataset_index.csv`：全量图像索引，含 `label` 标签，可直接用于机器学习分类；
- `data/processed/class_labels.json`：类别映射；
- `data/processed/dataset_stats.json`：数据集统计信息。

## 环境依赖

- Python 3.9+
- OpenCV（opencv-python / opencv-python-headless）
- NumPy、Pandas
- Scikit-learn（分类模型，后续阶段）
- PyQt5（上位机界面，后续阶段）
- MySQL 8.0（数据管理，后续阶段）

```bash
pip install numpy opencv-python-headless pandas scikit-learn PyQt5
```

## 文档索引

| 文档 | 说明 |
|------|------|
| [选题说明.md](选题说明.md) | 选题背景、目标、技术方向与项目概述 |
| [方案设计.md](方案设计.md) | 需求分析、方案对比与选择、技术栈、UI 与算法方案 |
| [学习笔记.md](学习笔记.md) | 阶段学习记录 |
| [data/README.md](data/README.md) | 数据来源与预处理详细说明 |

## 进度

- [x] 选题说明
- [x] 方案设计
- [x] 数据来源整理（NEU 公开数据集）
- [x] 数据预处理（索引、统计、增强演示）
- [ ] 缺陷检测算法开发
- [ ] 机器学习分类模型训练
- [ ] 上位机界面开发
- [ ] 数据库集成与系统联调
