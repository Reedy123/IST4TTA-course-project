# extensions/asta — CLIP 上的 ASTA 探索（组员二提交）

本目录是《Improved Self-Training for Test-Time Adaptation》(IST, CVPR 2024) 复现工程中，
**CLIP 线上 test-time adaptation 的 ASTA 探索**部分的独立工程。
由组员二独立开发，包含 CLIP 零样本基线、基于 CLIP 的自定义 IST 基线、ASTA 三个改进模块，
以及全部运行入口、源码、配置、依赖、README 和结果汇总表。

> 本目录是一个**独立开发的完整工程**，不是原仓库某个文件的补丁。
> 保留了自己的目录层级和运行入口，未改动 `release/paper-final` 的任何公共文件。
>
> 本文及归档中的 `ist` / IST 均指**基于 CLIP 的自定义 IST 基线**，不是直接运行官方代码的结果，
> 也不是课程主工程 WRN/CIFAR-10-C 复现的同协议对照。首次传播、参数更新及评测时点的差异见第 5 节。

---

## 1. 目录结构

```
extensions/asta/
├── README.md              本文件（提交说明）
├── README_original.md     历史开发说明（含旧部署路径及旧表述，以本文件和代码为准）
├── requirements.txt       依赖
├── asta/                  核心模块（14 个 .py）
│   ├── clip_model.py      CLIP 封装、prompt 文本头、文本锚
│   ├── data.py            四数据集加载（Cars/CIFAR-10/100/Food101）
│   ├── graph.py           构图：IST L2 图 / ASTA 锚定图
│   ├── propagate.py       标签传播：P1 无锚 / P2 锚定 / 自定义 PLCA 实现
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
├── tests/                 数学断言及端到端测试（本次修复不重跑训练）
└── metrics/               结果汇总表（本次提交的新增数据）
    ├── results_main.csv             四数据集主表（IST/ASTA三seed，其余方法seed0）
    ├── results_ablation.csv         5 配置匹配对照
    ├── results_official_style.csv   自定义基线的视图级入队对照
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
# 先安装与本机 CUDA/CPU 匹配的 torch 和 torchvision；requirements.txt 未自动安装这两项。
pip install -r requirements.txt
# CLIP 权重（自动下载，或离线放入 HF 缓存）
pip install git+https://github.com/openai/CLIP.git
```

- 依赖 torch / torchvision / faiss / numpy / datasets / scipy / scikit-learn 等，见 `requirements.txt`。
- CLIP 主干为 **ViT-B/16**，默认优先 OpenAI CLIP，也支持 `--clip-backend open_clip` 并请求 `pretrained="openai"`。
  相同权重来源不等于后端数值等价；本归档未证明两者逐位一致，复现时应固定后端和依赖版本。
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
| `simpaug` | 本工程的 SimpAug 极值聚合基线，借鉴论文的增强聚合思路 | 否 | 否 |
| `ist` | 基于 CLIP 的自定义 IST 基线：FIFO 库 / L2 图 / NMS 硬标签 / 双向 CE | 是 | 达到本工程阈值后 |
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

### 3.4 基于 CLIP 的自定义 IST 基线（对照）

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

### 3.6 匹配消融：运行方式与依赖准备

先激活名为 `asta` 的环境并准备 Cars、CIFAR-10 数据和 ViT-B/16 权重。脚本支持从仓库根目录运行：

```bash
conda activate asta
bash extensions/asta/scripts/run_matched_ablation.sh
```

也可以在 `extensions/asta/` 下运行 `bash scripts/run_matched_ablation.sh`，或从任意工作目录传入脚本的绝对路径。
脚本根据自身位置定位 `extensions/asta/`，不依赖个人服务器路径，目录名含空格也可使用。

该命令会实际运行四个消融配置 × 两个数据集，共 **8 次新适应**；五配置中的 ASTA full 复用以下结果，不重跑：

- `results/official_style/cars_ViT-B-16_asta_seed0.json`
- `results/official_style/cifar10_ViT-B-16_asta_seed0.json`

启动前，脚本先检查两个依赖：目标文件已存在则保留原样；缺失时从同名的
`metrics/raw/official_style/` 文件补齐，只复制这两个所需 JSON，**不覆盖已有结果**。
目标与归档均缺失时，在启动任何适应前报错并给出两个路径；非文件目标也会报错。
已有本地结果会优先用于汇总，因此自行替换结果时须确认协议与本次消融一致。

新消融结果写入 `results/matched_ablation/{matched_base,no_M1,no_M2,no_M3}/`；
末尾调用 `scripts/summarize_matched.py` 汇总五配置的 `top1`、`corrected_top1` 和相对匹配基线的差值。
脚本使用 `pipefail`，适应命令失败时不会被末尾的 `tail` 掩盖并继续显示成功汇总。

**只查看归档结果无需训练、GPU、数据集或模型权重。** 在 `extensions/asta/` 下执行以下命令：

```bash
# 直接从归档读取主表，不创建新实验结果。
python scripts/summarize_main_table.py --dir metrics/raw/main --metric top1
python scripts/summarize_main_table.py --dir metrics/raw/main --metric corrected_top1
```

匹配消融的十条汇总记录（含两个复用的 ASTA full）已在 `metrics/results_ablation.csv`；
主表32份、匹配消融8份、视图级入队对照4份原始 JSON 分别保存在 `metrics/raw/` 对应子目录。
`summarize_matched.py` 本身读取的是 `results/`，不会自动从 `metrics/raw/matched_ablation/` 恢复旧消融结果；
若只核对历史消融，可直接查看该 CSV，避免误运行会启动8次适应的脚本。

---

## 4. 实际启用的模块

ASTA 在 IST 自训练回路上加了三个模块，均为**可切换开关**：

| 模块 | 作用 | 关闭方式（消融） |
|---|---|---|
| **M1 语义锚定传播** | 将 CLIP 文本锚接入图传播；是否改善伪标签需由实验判断 | `--no-anchor` |
| **M2 极值校正软聚合** | 用 log-prob 软聚合替代 IST 的 NMS 硬标签 | `--no-soft-agg` |
| **M3 类先验软蒸馏** | 用类别先验构造软目标做蒸馏 | `--class-prior-strength 0` |

补充的匹配对照（`results_ablation.csv`）在**统一训练配置**（lr=1e-6 / π=0.9 / plca_min_bank=0 / bank_entries=all）下逐个关闭模块，
固定显式训练参数后比较模块开关；这是本工程 ASTA 引擎内部的单种子对照，
不能据此声称与官方 IST 等价或证明稳定的因果收益。配置定义见 `scripts/run_matched_ablation.sh`。

> M2 的附加项「类级去基线」由 `--bias-strength` 控制，**默认 0（已关闭）**——Cars 上该附加项有害，故不启用。

---

## 5. 记忆库计数单位 & 传播触发条件

以下对照针对官方 **CLIP 入口 `online_clip.py`**，不是 WRN 入口 `online.py`。
官方原始复现版本可查阅[固定提交的 CLIP 训练循环](https://github.com/JingInAI/IST4TTA/blob/03ba8e716f9bb6e0a586718f8836362b7090692b/online_clip.py)。
本工程实现见 `asta/trainer.py` 的 `TTAConfig.__post_init__`、`_correct`、`run` 和 `_update_micro`。

### 5.1 记忆库计数单位 `--bank-entries`

| 取值 | 含义 | 满库速度 | 说明 |
|---|---|---|---|
| `orig`（我方默认） | 每张**原图**入队 1 条特征 | 64 条/批，约 157 批满库（10K） | 本工程历史主表默认值 |
| `all`（视图级入队） | 每张图的 **n_views=8 个视图**全部入队 | 512 条/批，约 20 批满库 | 入队计数单位与官方 CLIP 相同，执行时点仍不同 |

**官方 IST 用的是 `all`**（512 条/批），这与我方历史默认的 `orig` 是不同口径。
`results_official_style.csv` 记录本工程改用 `all` 的对照；文件名是历史命名，不表示官方代码结果。

### 5.2 传播触发条件 `--plca-min-bank`

记忆库少于该值时不做传播，默认：

- **自定义 IST = `bank_size`（10000）**：当前批先入库，再检查是否满库；在 `orig` 单位下，本次短流可能全程不传播。
- **ASTA = `0`**：从第一批就传播。

**时点差异不能只看满库速度。** 以批大小64、每图8视图、容量10000、从0计步为例：

| 实现 / 配置 | 首次传播 | 首次参数更新 | 判断顺序 |
|---|---:|---:|---|
| 官方 CLIP `online_clip.py` | 第20步 | 第19步 | 入库前决定 `repeat`，入库后决定是否训练 |
| 本工程自定义 IST，`all`、阈值10000 | 第19步 | 第0步 | 先入库再判断传播；更新不受满库条件限制 |
| 本工程 ASTA，`all`、阈值0 | 第0步 | 第0步 | 首批入库后即传播并更新 |

官方第19步开始时只有9728条，因此仍以 `repeat=0` 生成标签；该批入库后达到10000条并开始训练，
下一批才执行首次 PLCA。自定义基线在第19步入库后立即传播，且此前已持续更新模型。
归档中的 `first_prop_step=19`、`first_update_step=0` 因而是**自定义实现**的结果，不能称为官方触发复现。
`orig` 下短流不满库的现象，也不能推广为官方方法的固有缺陷。

### 5.3 评测口径（务必区分两列）

| 指标 | 含义 |
|---|---|
| `top1` | 每批更新前的分类准确率累计；`zeroshot`用原图，其余方法用该批多视图聚合（主指标） |
| `corrected_top1` | 标签**传播后的伪标签正确率**（并非测试精度） |

两者不可混用。本工程采用 **test-then-adapt 的在线累计指标**，不是官方适应结束后再遍历数据的最终评估。
当前批的 `top1` 不直接使用传播后标签，但此前批次的更新会影响之后的预测；
两列变化不同不能证明错误伪标签对后续精度无影响。

---

## 6. 结果汇总

所有数字来自 `metrics/raw/` 中的原始 JSON，`metrics/*.csv` 为可直接读取的表格。
`top1` = 分类准确率，`corrected` = 传播后伪标签正确率；**未提升的结果如实保留**。

### 6.1 主表：四数据集 top1

单位为%。IST/ASTA为三seed均值 ± **总体标准差（ddof=0）**；zero-shot与SimpAug只运行seed0。
下表保留归档口径；`summarize_main_table.py` 使用样本标准差（ddof=1），其打印的标准差会不同，均值不变。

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

本组记录中，ASTA的 corrected 均值比自定义 IST 低 **10.16 个百分点**，top1低1.35个百分点。
Food-101的 corrected 为64.37%，top1为88.29%。这说明两个指标不能互相替代，
不构成“伪标签错误不会影响训练或后续预测”的因果证据。

### 6.3 匹配对照：5 配置（Cars / CIFAR-10，seed0，统一训练配置）

| 配置 | Cars top1 | Cars corrected | C10 top1 | C10 corrected |
|---|---|---|---|---|
| matched_base（三模块全关） | 63.81 | 63.80 | 90.25 | 90.25 |
| no_M1 | 64.03 | 41.59 | 89.50 | 91.24 |
| no_M2 | 63.81 | 25.81 | 90.25 | 90.25 |
| no_M3 | 64.05 | 64.71 | 89.50 | 90.52 |
| asta_full（三模块全开） | 64.01 | 22.93 | 89.51 | 91.93 |

- top1 跨度 Cars 仅 0.24 点、CIFAR-10 仅 0.75 点；corrected 跨度 Cars 高达 41.78 点。
- 本次Cars单种子对照中，关闭M3后corrected由22.93升至64.71；不能据此断言M3是所有设置下的唯一原因。
- 这两数据集的单种子结果**不支持三个模块具有跨数据集一致的 top1 收益**，也不足以判断多种子稳定性。

### 6.4 自定义基线的视图级入队对照（`bank_entries=all`）

| 数据集 | 方法 | top1 | corrected | 首传播步 | 传播次数 |
|---|---|---|---|---|---|
| cars | IST | 63.71 | 56.21 | **19** | 107 |
| cars | ASTA | 64.01 | 22.93 | 0 | 126 |
| cifar10 | IST | 91.75 | 93.04 | **19** | 138 |
| cifar10 | ASTA | 89.51 | 91.93 | 0 | 157 |

`entries_per_batch=512`只核对了入队计数单位；IST的`first_prop_step=19`符合本工程“先入库、再检查”的实现，
不等同于官方CLIP的首次传播时点。两方法的归档均记录`first_update_step=0`。

---

## 7. 结论与已知限制（如实报告）

1. **ASTA未超过自定义IST基线的整体均值**：四数据集平均top1为77.50%对78.85%；本次差值为Cars +0.77、CIFAR-10 −2.08、CIFAR-100 −4.00、Food-101 −0.07个百分点，不能外推为对官方IST的比较。
2. **指标需要分别报告**：主表、匹配消融、视图级入队对照中，corrected与top1的变化幅度不同，不应只用伪标签正确率推断分类收益。
3. **“传播休眠”限于本工程配置和流长度**：`orig`下可能未满库；`all`下自定义IST第19步传播，官方CLIP在上述例子中第20步传播。
4. **ICG证据边界**：代码保留了ICG接口，但`metrics/raw/`未归档独立的ICG全量probe结果，本README不据此断言同质性信号普遍无效。
5. **协议差异**：本工程从第0步更新并累计更新前预测；官方CLIP等库满才更新，并在适应后评估。内部匹配消融没有消除与官方协议的这些差异。
6. **复现材料边界**：归档JSON未完整记录所有有效配置、依赖版本和权重摘要；本次仅核对文件与统计，未重新训练，也未验证跨后端等价性。`requirements.txt`提到的`setup_server.sh`未随本目录提供，需按第2节手动准备环境。

> 本项目定位为**实证分析/负面结果**，以上未提升结果均为真实实验输出，未做选择性报告。
> `README_original.md`保留为历史开发笔记，含旧的“忠实复现”、部署路径等表述；当前复现边界以本文件和实际代码为准。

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
bash scripts/run_matched_ablation.sh       # 实际启动8次适应；先自动补齐两个ASTA full依赖
# 仅查看归档主表，不启动适应：
python scripts/summarize_main_table.py --dir metrics/raw/main --metric top1
```
