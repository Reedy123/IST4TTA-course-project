# extensions/asta — CLIP 上的 ASTA 探索（组员二提交）

本目录是《Improved Self-Training for Test-Time Adaptation》(IST, CVPR 2024) 复现工程中，
**CLIP 线上 test-time adaptation 的 ASTA 探索**部分的完整可独立运行工程。
由组员二独立开发，包含自定义的 CLIP 基线、IST 忠实复现、ASTA 三个改进模块，
以及全部运行入口、源码、配置、依赖、README 和结果汇总表。

> 本目录是一个**独立开发的完整工程**，不是原仓库某个文件的补丁。
> 保留了自己的目录层级和运行入口，未改动 `release/paper-final` 的任何公共文件。

---

## 1. 目录结构

```
extensions/asta/
├── README.md              本文件（提交说明）
├── README_original.md     原始工程 README（完整理论/部署/复现细节，作附录）
├── requirements.txt       依赖
├── asta/                  核心模块（14 个 .py）
│   ├── clip_model.py      CLIP 封装、prompt 文本头、文本锚
│   ├── data.py            四数据集加载（Cars/CIFAR-10/100/Food101）
│   ├── graph.py           构图：IST L2 图 / ASTA 锚定图
│   ├── propagate.py       标签传播：P1 无锚 / P2 锚定 / 官方 PLCA 复现
│   ├── memory.py          记忆库（FIFO / 时效感知）
│   ├── aggregate.py       NMS 极值聚合（IST）/ log-prob 软聚合（M2）
│   ├── losses.py          双向 CE（IST）/ 类先验软蒸馏（M3）
│   ├── pma.py             参数滑动平均（固定/自适应/分层）
│   ├── metrics.py         top-1 / ECE / NLL / 伪标签错误率
│   ├── trainer.py         在线 TTA 主循环（配置、传播、评测口径）
│   ├── backends.py / transforms.py / utils.py
├── experiments/
│   ├── run_main.py        标准 i.i.d. 主实验入口（本次结果来源）
│   ├── run_realistic.py   现实协议（少类/分块/OOD）
│   ├── run_mechanism.py / run_ablation.py
├── scripts/               一键运行 + 汇总脚本（16 个）
├── tests/                 单元测试（数学断言 + 端到端，149 项）
└── metrics/               结果汇总表（本次提交的新增数据）
    ├── results_main.csv             四数据集×四方法×三 seed 主表
    ├── results_ablation.csv         5 配置匹配对照
    ├── results_official_style.csv   官方视图入队触发复现
    ├── summary.json                 机器可读汇总
    └── raw/                         对应原始 JSON（可追溯）
        ├── main/ (32) / matched_ablation/ (8) / official_style/ (4)
```

---

## 2. 环境与依赖

运行目录：**`extensions/asta/` 的项目根**（命令均在此目录下执行）。

```bash
cd extensions/asta
conda create -n asta python=3.10 -y && conda activate asta
pip install -r requirements.txt
# CLIP 权重（自动下载，或离线放入 HF 缓存）
pip install git+https://github.com/openai/CLIP.git
```

- 依赖 torch / torchvision / faiss / numpy / datasets / scipy / scikit-learn 等，见 `requirements.txt`。
- CLIP 主干为 **ViT-B/16**，加载 OpenAI 原始权重（与 OpenCLIP 数值等价，支持 `--clip-backend open_clip`）。
- faiss 不可用时自动回退纯 torch kNN，不阻塞运行。完整部署/多机细节见 `README_original.md`。

### 数据与权重获取

- CIFAR-10 / CIFAR-100 / Food101 / Stanford Cars 均由 `datasets` 库按数据集名自动下载并缓存；
- Stanford Cars 额外支持本地 parquet 直读；ImageNet 需自行准备并（可选）用 `--classname-file` 指定类别名；
- 缓存目录可用 `--cache-dir` 指定；本次实验的 `hf_cache/`（14G）未随包提交（含权重/数据，非源码）。

---

## 3. 如何分别运行 CLIP 基线与 ASTA

四种 `method` 的口径（这是理解结果的关键）：

| method | 含义 | 是否训练 | 是否传播 |
|---|---|---|---|
| `zeroshot` | **CLIP 零样本基线**：纯 prompt 分类，无视图聚合 | 否 | 否 |
| `simpaug` | SimpAug 极值聚合基线（IST 论文的 Ours-SimpAug 档） | 否 | 否 |
| `ist` | IST 忠实复现：FIFO 库 / L2 图 / NMS 硬标签 / 双向 CE | 是 | 是 |
| `asta` | **本次探索**：M1 语义锚 + M2 软聚合 + M3 类先验（可逐模块关闭） | 是 | 是 |

### 3.1 CLIP 零样本基线

```bash
python experiments/run_main.py --dataset cifar10 --arch ViT-B/16 --method zeroshot --seed 0
```

### 3.2 SimpAug 聚合基线

```bash
python experiments/run_main.py --dataset cifar10 --arch ViT-B/16 --method simpaug --seed 0
```

### 3.3 ASTA 完整方法

```bash
python experiments/run_main.py --dataset cifar10 --arch ViT-B/16 --method asta \
    --batch-size 64 --micro-batch 4 --lr 1e-6 --pi 0.9 --seed 0
```

### 3.4 IST 忠实复现（对照）

```bash
python experiments/run_main.py --dataset cifar10 --arch ViT-B/16 --method ist \
    --batch-size 64 --micro-batch 4 --seed 0
```

### 3.5 一键跑四数据集三 seed（本次主表来源）

`scripts/run_three_seeds.sh` 带断点续跑（已有 JSON 自动跳过）、conda 容错：

```bash
bash scripts/run_three_seeds.sh
# 输出：results/main/{dataset}_ViT-B-16_{method}_seed{0,1,2}.json
```

> 显存不足时统一加 `--micro-batch 4`，不要降低 `--batch-size`/`--n-views`（会改变口径）。

---

## 4. 实际启用的模块

ASTA 在 IST 自训练回路上加了三个模块，均为**可切换开关**：

| 模块 | 作用 | 关闭方式（消融） |
|---|---|---|
| **M1 语义锚定传播** | 把 CLIP 文本锚作为外部语义显式注入传播，打破 IST 的信息封闭 | `--no-anchor` |
| **M2 极值校正软聚合** | 用 log-prob 软聚合替代 IST 的 NMS 硬标签 | `--no-soft-agg` |
| **M3 类先验软蒸馏** | 用类别先验构造软目标做蒸馏 | `--class-prior-strength 0` |

补充的匹配对照（`results_ablation.csv`）在**统一训练配置**（lr=1e-6 / π=0.9 / plca_min_bank=0 / bank_entries=all）下逐个关闭模块，
确保差值只来自模块本身，而非训练配置差异。配置定义见 `scripts/run_matched_ablation.sh`。

> M2 的附加项「类级去基线」由 `--bias-strength` 控制，**默认 0（已关闭）**——Cars 上该附加项有害，故不启用。

---

## 5. 记忆库计数单位 & 传播触发条件

这两点是复现 IST 时最容易踩坑、也最影响结论的设定，务必注意：

### 5.1 记忆库计数单位 `--bank-entries`

| 取值 | 含义 | 满库速度 | 说明 |
|---|---|---|---|
| `orig`（我方默认） | 每张**原图**入队 1 条特征 | 64 条/批，约 157 批满库（10K） | 本工程历史主表默认值 |
| `all`（官方行为） | 每张图的 **n_views=8 个视图**全部入队 | 512 条/批，约 20 批满库 | 复现官方触发时用此值 |

**官方 IST 用的是 `all`**（512 条/批），这与我方历史默认的 `orig` 是不同口径。
`results_official_style.csv` 就是在 `all` 下重跑、验证「是否复现官方传播触发」的结果。

### 5.2 传播触发条件 `--plca-min-bank`

记忆库少于该值时不做传播，默认：

- **IST = `bank_size`（10000）**：等库满才传播；在 `orig` 单位下在线短流几乎不触发（这就是「传播休眠」现象的来源）。
- **ASTA = `0`**：从第一批就传播。

在 `all` 单位下，IST 于第 **19** 步满库并开始传播（`results_official_style.csv` 中 `first_prop_step=19`），
说明「传播休眠」只在 `orig` 单原图入队设定下成立，**不是官方固有属性**。

### 5.3 评测口径（务必区分两列）

| 指标 | 含义 |
|---|---|
| `top1` | 视图聚合后的**分类准确率**（主指标） |
| `corrected_top1` | 标签**传播后的伪标签正确率**（并非测试精度） |

两者不可混用。本项目一个重要实证发现就是：**伪标签质量与测试精度脱钩**（见第 6 节）。

---

## 6. 结果汇总

所有数字来自 `metrics/raw/` 中的原始 JSON，`metrics/*.csv` 为可直接读取的表格。
`top1` = 分类准确率，`corrected` = 传播后伪标签正确率；**未提升的结果如实保留**。

### 6.1 主表：四数据集 top1（%，三 seed 均值 ± 标准差）

| 方法 | Cars | CIFAR-10 | CIFAR-100 | Food-101 | 平均 |
|---|---|---|---|---|---|
| zero-shot | 63.74 | 90.09 | 68.40 | 88.24 | 77.62 |
| SimpAug | 63.80 | 90.26 | 69.37 | 88.23 | 77.92 |
| IST | 63.21±0.23 | 91.56±0.10 | 72.26±0.07 | 88.36±0.02 | **78.85** |
| ASTA | 63.98±0.09 | 89.48±0.03 | 68.26±0.13 | 88.29±0.03 | 77.50 |

### 6.2 主表：ASTA 的 corrected（伪标签正确率，%）与 IST 对照

| 方法 | Cars | CIFAR-10 | CIFAR-100 | Food-101 | 平均 |
|---|---|---|---|---|---|
| IST | 63.21 | 91.56 | 72.28 | 86.52 | 78.39 |
| ASTA | 46.17 | 92.29 | 70.09 | 64.37 | 68.23 |

**脱钩铁证**：ASTA 的 corrected 平均比 IST 低 **10.16 点**，但 top1 只低 1.35 点。
最极端 Food-101：corrected 崩到 64.37，top1 却稳在 88.29（三 seed 一致）。
→ 伪标签被传播改坏，但测试判决几乎不受影响。

### 6.3 匹配对照：5 配置（Cars / CIFAR-10，seed0，统一训练配置）

| 配置 | Cars top1 | Cars corrected | C10 top1 | C10 corrected |
|---|---|---|---|---|
| matched_base（三模块全关） | 63.81 | 63.80 | 90.25 | 90.25 |
| no_M1 | 64.03 | 41.59 | 89.50 | 91.24 |
| no_M2 | 63.81 | 25.81 | 90.25 | 90.25 |
| no_M3 | 64.05 | 64.71 | 89.50 | 90.52 |
| asta_full（三模块全开） | 64.01 | 22.93 | 89.51 | 91.93 |

- top1 跨度 Cars 仅 0.24 点、CIFAR-10 仅 0.75 点；corrected 跨度 Cars 高达 41.78 点。
- Cars 的 corrected 崩塌主因是 **M3 类先验**（去掉后从 22.93 恢复到 64.71）。
- 三个模块在统一设置下**均未带来稳定的 top1 提升**。

### 6.4 官方视图入队触发复现（`bank_entries=all`）

| 数据集 | 方法 | top1 | corrected | 首传播步 | 传播次数 |
|---|---|---|---|---|---|
| cars | IST | 63.71 | 56.21 | **19** | 107 |
| cars | ASTA | 64.01 | 22.93 | 0 | 126 |
| cifar10 | IST | 91.75 | 93.04 | **19** | 138 |
| cifar10 | ASTA | 89.51 | 91.93 | 0 | 157 |

`entries_per_batch=512`、IST `first_prop_step=19`，成功复现官方「约 20 批满库并触发传播」。

---

## 7. 结论与已知限制（如实报告）

1. **ASTA 未超越 IST**：四数据集平均 top1 77.50 vs 78.85，在已测试配置下未观察到整体收益；收益依赖数据集（Cars +0.77、CIFAR-10 −2.08、CIFAR-100 −4.00、Food-101 −0.07）。
2. **伪标签质量 ≠ 测试精度**：这是本项目最稳健的实证发现，在主表、匹配对照、官方触发三组实验中一致成立。
3. **「传播休眠」论点需限定**：仅在我方 `orig` 单原图入队设定下成立，官方 `all` 单位下 IST 第 19 步即触发传播。
4. **同质性不是可靠性信号**：ICG 反向门控 probe 全量实验显示 gate 全关，未能区分传播好坏（负面证据，代码保留在 `propagate.py`）。
5. **训练时点差异**：本工程为在线协议（每批更新，`first_update_step=0`），官方为库满后才训练，匹配对照已统一训练配置但与此点不同，已在文档注明。

> 本项目定位为**实证分析/负面结果**，以上未提升结果均为真实实验输出，未做选择性报告。
> 更完整的论证见 `README_original.md` 及工程内的实证短文文档。

---

## 8. 复现命令速查

```bash
cd extensions/asta
bash scripts/smoke_test.sh                 # 数学断言 + 端到端测试
python experiments/run_main.py --dataset cifar10 --method zeroshot   # CLIP 基线
python experiments/run_main.py --dataset cifar10 --method asta       # ASTA
bash scripts/run_three_seeds.sh            # 四数据集三 seed 主表
python scripts/summarize_main_table.py --metric top1
python scripts/summarize_main_table.py --metric corrected_top1
```
