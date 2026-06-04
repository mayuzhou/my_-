# 豆瓣电影评分与评论情感分析

基于豆瓣 Top250 电影和 212 万条短评数据，结合 Pandas 可视化与 NLP 情感分析，探索电影评分、国家、年代、题材与用户评论情感之间的关联。

---

## 数据集下载

本项目依赖两个 Kaggle 数据集，请自行下载后放入 `data/` 目录：

### 数据集一：豆瓣电影信息

- **下载地址**：https://www.kaggle.com/datasets/utmhikari/doubanmovies
- **所需文件**：`douban_top250_movies.csv`
- **放置路径**：`data/douban_top250_movies.csv`

### 数据集二：豆瓣短评情感数据（DMSC）

- **下载地址**：https://www.kaggle.com/datasets/utmhikari/doubanmovies（同上数据集，`archive/` 子目录下）
- **所需文件**：`DMSC.csv`（约 380MB，212 万条评论）
- **放置路径**：`data/DMSC.csv`

> **注意**：数据集较大（DMSC.csv 约 380MB），仓库不包含数据文件。`.gitignore` 已忽略 `*.csv` 和 `*.png` 文件。

---

## 项目结构

```
IMDB_bighomework/
│
├── README.md                  # 本文件
├── requirements.txt           # Python 依赖
├── 项目技术报告.md              # 详细技术报告
│
├── low_load_data.py           # 【模块一】可视化分析：Top250 电影的国家/年代/题材评分分布
├── high_loaddata.py           # 【模块二】SnowNLP 情感分析 + 相关系数
├── high_loaddataGPU.py        # 【模块三】BERT GPU 情感分析 + 相关系数
├── jisuan_R.py                # 【公共模块】皮尔逊相关系数计算（可复用）
├── sample_dmsc.py             # 【工具】从 DMSC 随机抽样 50 万行
├── jianhua_dmsc.py            # 【工具】DMSC 精简抽样（同 sample_dmsc）
│
└── data/                      # 数据与输出目录
    ├── douban_top250_movies.csv    # ← 需下载
    ├── DMSC.csv                    # ← 需下载（212万条）
    ├── DMSC_50w.csv                # 抽样生成（50万条）
    ├── low_guojia.png              # 输出：国家 vs 平均评分
    ├── low_niandai.png             # 输出：年代 vs 平均评分
    └── low_ticai.png               # 输出：题材 vs 平均评分
```

---

## 环境配置

### 系统要求

- Python 3.8+
- Windows / macOS / Linux
- （可选）NVIDIA GPU + CUDA，用于 BERT 模型加速

### 安装依赖

```bash
pip install -r requirements.txt
```

### 依赖清单

| 库 | 版本 | 用途 |
|---|---|---|
| pandas | ≥1.5.0 | 数据处理与分组聚合 |
| matplotlib | ≥3.5.0 | 图表绘制 |
| numpy | ≥1.20.0 | 数值计算 |
| snownlp | ≥0.12.0 | 中文情感极性分析 |
| tqdm | ≥4.60.0 | 进度条可视化 |
| scipy | ≥1.7.0 | 皮尔逊相关系数（pearsonr） |
| jieba | ≥0.42.0 | 中文分词辅助 |

### BERT 模型下载（仅 GPU 版本需要）

`high_loaddataGPU.py` 使用 `nlptown/bert-base-multilingual-uncased-sentiment` 模型，首次运行需联网下载（约 700MB），之后可离线使用。

---

## 使用说明

### 第一步：准备数据

1. 从 Kaggle 下载数据集，放入 `data/` 目录
2. 运行抽样脚本，从 212 万条中抽取 50 万条：

```bash
python sample_dmsc.py
```

输出：`data/DMSC_50w.csv`

### 第二步：运行分析

#### 路径 A：可视化分析（轻量，秒级完成）

```bash
python low_load_data.py
```

从国家、年代、题材三个维度展示豆瓣 Top250 评分分布，生成 3 张柱状图。

#### 路径 B：情感分析 — SnowNLP 版（CPU，推荐）

```bash
python high_loaddata.py
```

对 50 万条短评逐条计算情感极性（0~1），输出用户评分与评论情感的皮尔逊相关系数。

- **预期结果**：r ≈ 0.366，p ≈ 0.000，呈中等正相关

#### 路径 C：情感分析 — BERT GPU 版（需 GPU）

```bash
python high_loaddataGPU.py
```

使用 BERT 多语言模型进行更精准的情感推断，输出预测星等（1~5），计算相关系数。

> **注意**：RTX 5070 Laptop GPU（sm_120）可能不被当前 PyTorch 版本支持，会自动降级为 CPU 运行。

---

## 输出说明

### 图表（`low_load_data.py`）

| 图片 | 内容 |
|---|---|
| `data/low_guojia.png` | 不同国家电影平均评分 Top10（水平柱状图） |
| `data/low_niandai.png` | 1930s~2020s 各年代平均评分（垂直柱状图） |
| `data/low_ticai.png` | 不同题材平均评分 Top10（水平柱状图） |

### 相关系数（`high_loaddata.py` / `high_loaddataGPU.py`）

| 分析维度 | 方法 | 结论 |
|---|---|---|
| 评分 vs 评价人数 | 皮尔逊相关系数 | r ≈ 0.302，弱~中等正相关 |
| 用户评分 vs 评论情感 | SnowNLP + 皮尔逊 | r ≈ 0.366，中等正相关，极显著 |

---

## 关键技术点

- **Pandas Split-Apply-Combine**：`groupby().mean().sort_values()` 一条链式调用完成分组聚合排序
- **SnowNLP 中文情感分析**：纯 Python 实现，无需 GPU
- **BERT 批量推理**：batch_size=64，比逐条处理快 50 倍以上
- **内存优化**：`pd.read_csv(usecols=[...])` 仅加载必要列
- **中文图表渲染**：`plt.rcParams['font.sans-serif']` 配置 SimHei 黑体

---

## 注意事项

1. **中文字体**：Windows 通常自带 SimHei（黑体），Linux/macOS 需安装中文字体包或修改 `rcParams` 字体名
2. **SnowNLP 首次运行**：会自动下载分词词典，约需 1~2 分钟
3. **DMSC.csv 较大**：运行 `high_loaddata.py` 前建议先用 `sample_dmsc.py` 抽样

---

## 参考资料

- Kaggle 数据集：https://www.kaggle.com/datasets/utmhikari/doubanmovies
- SnowNLP：https://github.com/isnowfy/snownlp
- HuggingFace Transformers：https://huggingface.co/docs/transformers
- 详细技术报告见：`项目技术报告.md`
