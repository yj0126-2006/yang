# 数据说明（Data）

本目录存放课程设计《基于机器视觉的工件表面缺陷检测系统设计与实现》所需的数据文件与说明。

## 一、数据集简介

本项目采用 **NEU surface defect database**（东北大学表面缺陷数据库）作为核心公开数据集，
由东北大学宋克臣（Kechen Song）与闫云辉（Yunhui Yan）团队发布。

该数据集采集了热轧钢带表面的 **6 类典型缺陷**，每类 300 张，共 **1800 张 200×200 灰度图像**：

| 类别名称 | 中文含义 | 类别标签 |
|---------|---------|:-------:|
| crazing | 开裂 | 0 |
| inclusion | 夹杂物 | 1 |
| patches | 斑块 | 2 |
| pitted_surface | 麻点/点蚀 | 3 |
| rolled-in_scale | 轧制氧化皮 | 4 |
| scratches | 划痕 | 5 |

本项目使用其中的 **NEU-DET**（带标注框版本），已按 train（1440 张）/ validation（360 张）划分，
每类 train 240 张、validation 60 张。

## 二、数据来源（已验证链接）

| 来源 | 链接 | 说明 |
|------|------|------|
| 官方主页（东北大学） | http://faculty.neu.edu.cn/songkechen/zh_CN/zdylm/263270/list/index.htm | 数据集官方发布页，含 Google Drive / 百度网盘下载 |
| Kaggle 镜像 | https://www.kaggle.com/datasets/kaustubhdikshit/neu-surface-defect-database | 可通过 API 匿名下载 |
| GitCode 镜像（本项目实际使用） | https://gitcode.com/open-source-toolkit/fa031 | NEU-DET 完整数据集（YOLO 标注格式，1800 张），国内网络下载快 |
| 官方备用地址 | http://faculty.neu.edu.cn/yunhyan/NEU_surface_defect_database.html | 官方备用入口 |

> 说明：GitCode 镜像内容与官方/Kaggle 一致，均为 6 类 1800 张图像。因国内网络下 GitCode
> 下载速度远快于 Kaggle，本项目**实际下载使用 GitCode 镜像**（YOLO 格式），并通过
> `scripts/convert_yolo_to_class_dirs.py` 转换为分类友好目录结构。以上链接均在 2026-09-02 验证有效。

## 三、下载方式

方式一（推荐，GitCode 国内镜像，速度快）：
```bash
git clone --depth 1 https://gitcode.com/open-source-toolkit/fa031.git data/raw/gitcode_neu
tar -xf data/raw/gitcode_neu/NEU-DET.zip -C data/raw/
python scripts/convert_yolo_to_class_dirs.py      # 转换为分类目录结构
```

方式二（Kaggle 匿名直链）：
```bash
curl -L -o data/raw/neu.zip https://www.kaggle.com/api/v1/datasets/download/kaustubhdikshit/neu-surface-defect-database
tar -xf data/raw/neu.zip -C data/raw/
```

方式三（一键脚本，默认 Kaggle 源）：
```bash
python data/download_data.py
```

完整原始数据（约 27 MB，1800 张）体积较大，**不随仓库直接分发**，请按上述方式下载到
`data/raw/NEU-DET/`。仓库内仅保留每类 1 张样例图（`data/raw/samples/`）供快速预览。

## 四、目录结构

```
data/
├── README.md                本说明文件
├── download_data.py         数据下载脚本
├── raw/
│   ├── NEU-DET/             【按脚本下载后生成】原始数据（不入库）
│   │   ├── train/images/<类别>/    训练图像（每类 240 张）
│   │   ├── train/annotations/      训练标注 XML
│   │   ├── validation/images/<类别>/ 验证图像（每类 60 张）
│   │   └── validation/annotations/  验证标注 XML
│   └── samples/             各类别样例图（每类 1 张，入库）
└── processed/               【预处理程序生成】预处理后的数据与索引
    ├── dataset_index.csv     全量图像索引（split, class, filename, relative_path, label）
    ├── class_labels.json     类别名称 -> 数值标签 映射
    ├── dataset_stats.json    数据集统计信息（数量、像素均值/标准差、图像尺寸等）
    └── augmented_samples/    样例图增强演示（旋转/翻转/亮度/噪声）
```

## 五、预处理说明

预处理程序位于 `scripts/preprocess.py`，处理流程：

1. **灰度化**：原图即灰度图，统一转为灰度确保一致性；
2. **尺寸统一**：resize 至 200×200（与原图一致）；
3. **像素归一化**：像素值由 [0, 255] 归一化到 [0, 1]；
4. **图像增强**：支持旋转 90°、水平翻转、亮度调整（×0.8 / ×1.2）、高斯噪声，
   用于扩充数据集、提升模型泛化能力。

运行方式：
```bash
python scripts/preprocess.py                 # 默认模式：生成索引/统计/样例增强演示
python scripts/preprocess.py --augment       # 增强模式：对全量数据做增强并输出增强索引
```

预处理输出索引中的 `label` 字段可直接作为机器学习分类模型的标签。

## 六、引用方式

使用该数据集进行学术研究或课程设计时，建议引用原始文献：

```bibtex
@article{song2021vision,
  title={Vision-based steel surface defect detection: A survey},
  author={Song, Kechen and Yan, Yunhui},
  year={2021}
}
```

> 补充说明：方案设计中还提到使用实验室自建数据集补充真实场景图像，并进行数据增强。
> 自建数据涉及实验室现场采集，需后续按计划补充，本仓库暂以公开数据集为主。
