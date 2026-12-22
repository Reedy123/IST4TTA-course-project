# IST 测试时自适应：复现与改进

当测试图像出现噪声、模糊或雾霾时，模型能否在没有人工标注的情况下改善分类结果？我们基于 Jing Ma 的 [IST 官方代码](https://github.com/JingInAI/IST4TTA)，复现了 WRN-40-2 在 CIFAR-10-C 上的图像分类实验，并分别考察伪标签纠错、模型更新和计算开销。

原论文：[Improved Self-Training for Test-Time Adaptation, CVPR 2024](https://openaccess.thecvf.com/content/CVPR2024/html/Ma_Improved_Self-Training_for_Test-Time_Adaptation_CVPR_2024_paper.html)。原作者版权及 [MIT 许可](LICENSE)保留。

## 三组实验

| 问题 | 实验设计 | 主要结果 |
| --- | --- | --- |
| 伪标签更准，分类表现也会更好吗？ | [ASTA](extensions/asta/README.md) 在 CLIP 上引入语义锚、软聚合与类别先验 | 四个数据集的平均分类准确率为 77.50%，低于自定义 IST 基线的 78.85%。Cars 单种子消融中，去掉类别先验后伪标签正确率明显提高，分类准确率仅增加约 0.04 个百分点。 |
| 动态调整更新幅度有帮助吗？ | [WRN 更新实验](extensions/dynamic_pma/README.md) 比较冲突降权、固定动量与动态动量 | 在四种扰动、单个种子下，动态动量和固定 0.86 的平均准确率相同，部分图片的预测不同。 |
| 图传播能否更快？ | [效率实验](#效率实验) 分别调整传播节点和 GPU 资源分配 | 两项改动合用，平均适应耗时减少 31.92%，八视图准确率下降 0.032 个百分点。 |

各组使用各自的对照。CLIP 实验使用自定义 IST 基线，WRN 更新实验只覆盖四种扰动。下表仅比较 WRN 的四种效率配置。

## 效率实验

我们对 CIFAR-10-C 的 15 种扰动分别从同一份 AugMix 权重开始适应，扰动强度为 5。适应期间不使用人工标签，结束后固定模型，在同一批图像上用八个视图重新评测。这里的准确率与原论文逐批在线评测的数值不能直接比较。

- **当前批次传播**：只让当前批次的八视图参与图传播。历史特征仍写入记忆库，但不参与检索。
- **GPU 资源复用**：在同一进程中复用 FAISS 的 `StandardGpuResources`。每批重建空的 Flat L2 索引，避免带入上一批的检索结果。

| 方法 | 历史读取 | GPU资源复用 | 固定八视图准确率/% | 适应耗时/s |
|---|---|---|---:|---:|
| Original | 是 | 否 | 89.861±0.011 | 180.58±5.61 |
| Original-Reuse | 是 | 是 | 89.861±0.011 | 159.77±4.00 |
| No-history | 否 | 否 | 89.829±0.015 | 141.68±5.86 |
| Ours | 否 | 是 | 89.829±0.015 | 123.01±10.35 |

实验使用单张 RTX 3080 10 GB。4 种配置 × 15 种扰动 × 3 个随机种子（42、43、44），共 180 组。表中先对每个种子的 15 种扰动取平均，再报告三个种子的均值和样本标准差。

每个种子的耗时降幅按 `1 − Ours 耗时 / Original 耗时` 计算，三个降幅的平均值为 **31.92% ± 4.59%**。计时仅包括适应阶段。启用资源复用后，同一历史读取配置下的预测保持一致。

另选 4 种扰动，固定种子 42，对 Original 和 Ours 各重复计时 3 次，共 24 组。12 对中有 11 对更快，平均耗时降幅为 33.95% ± 23.19%。高斯噪声第 2 次从 151.15 秒增加到 187.83 秒。复测沿用核对过权重和轨迹的正式评测结果，单独统计耗时。

## 代码与数据

- [适应入口](online_complete.py) 和 [四种配置](experiments/final_protocol.py) 对应上述表格。交叉熵使用纠正后的硬标签，KL 散度约束当前预测与纠正前的软概率，两项权重均为 1。两项改动分别见 [历史节点选择](experiments/history.py) 和 [资源管理](experiments/faiss_runtime.py)。
- [实验记录](reproduction/README.md)包含结果摘要、环境和版本信息。[其他探索](docs/EXPLORATION.md)单独列出。
- [ASTA](extensions/asta/) 和 [动态 PMA](extensions/dynamic_pma/) 各有独立的运行说明。下列命令用于 WRN 效率实验。

## 实验分工

按仓库中的提交署名列出各实验的主要贡献者。

| 实验 | 主要贡献者 | 相关提交 |
| --- | --- | --- |
| WRN 复现与效率优化 | Reedy123 | [4de2a66](https://github.com/Reedy123/IST4TTA-course-project/commit/4de2a66) |
| WRN 样本降权与动态动量 | handsomeG-hhh | [8b8092c](https://github.com/Reedy123/IST4TTA-course-project/commit/8b8092c) |
| CLIP 基线与 ASTA | Maanni | [2cc389d](https://github.com/Reedy123/IST4TTA-course-project/commit/2cc389d) |

## 环境配置与运行

请从 `release/paper-final` 分支运行复现工具。`setup` 会在独立目录检出实验标签 `paper-experiments-180-24-locked`（`4de2a66`），以匹配原始源码校验清单。详见[复现步骤](docs/REPRODUCTION.md)和[版本记录](reproduction/manifests/provenance.json)。

### 1. 准备环境

以下命令适用于已安装 Conda 的 Linux x86_64 主机。已有兼容环境时，可跳过安装步骤。

```bash
git -c core.autocrlf=false clone --branch release/paper-final https://github.com/Reedy123/IST4TTA-course-project.git ist-course
cd ist-course
# 预览依赖，选择尚不存在的安装目录。
python3 reproduce.py install --prefix ../ist-env
# 安装并激活环境。
python3 reproduce.py install --prefix ../ist-env --apply
conda activate "$(cd ../ist-env && pwd)"
```

实验环境为 Python 3.10.13、PyTorch 1.13.1+cu117、torchvision 0.14.1+cu117、FAISS GPU 1.7.4、MKL 2021.4.0、NumPy 1.23.5 和 SciPy 1.10.1。详见[依赖版本说明](reproduction/environment/README.md)。

### 2. 准备公开数据与权重

按[数据准备说明](docs/REPRODUCTION.md#2-公开数据与权重)下载并校验数据。在仓库外的 `../ist-data/` 中放入 `cifar-10-batches-py/` 和 `CIFAR-10-C/`，保留每种扰动的全部五个强度等级。

```bash
python reproduce.py weights --data-dir ../ist-data
python reproduce.py setup --data-dir ../ist-data
python reproduce.py inputs --corruptions gaussian_noise
python reproduce.py check
```

`weights` 从 Git 历史提取并校验 AugMix 预训练权重，`setup` 准备实验源码并链接数据。下载 ZIP 或浅克隆可能缺少权重所需的历史记录，建议完整克隆仓库。

### 3. 小规模测试

以下三条命令任选一条。去掉 `--execute` 可预览计划。实际运行需要可用的 NVIDIA GPU。

```bash
python reproduce.py run --mode Original --smoke --output ../smoke-original --execute
python reproduce.py run --mode Ours --smoke --output ../smoke-ours --execute
# 默认四模式；一次检查Original、Original-Reuse、No-history和Ours。
python reproduce.py run --smoke --output ../smoke-2x2 --execute
```

每种配置用 256 张图片适应，更新前后各评估 128 张。小规模测试用于检查运行流程，结果不计入正式统计。

### 4. 完整运行与结果

```bash
# 去掉--smoke即完整10000张适应及评估，可只选一种模式。
python reproduce.py run --mode Original --output ../full-original --execute
python reproduce.py run --mode Ours --output ../full-ours --execute
# 同一扰动/种子的完整四模式消融。
python reproduce.py run --output ../full-2x2 --execute
# 仅生成180组计划；不会执行180组。
python reproduce.py run --all-180 --output ../new-180-plan
# 对新运行做CPU汇总，输出必须是另一个全新目录。
python reproduce.py summary --root ../smoke-2x2 --output ../smoke-2x2-summary
```

可用 `--corruptions`、`--seeds` 和 `--device` 指定扰动、随机种子和 GPU。程序在启动前检查设备占用情况。比较耗时时，请保持硬件和运行条件一致。

每次运行使用新的输出目录。`plan.json` 记录配置，`complete.json` 或 `failure.json` 记录运行状态。汇总后的 `summary.csv` 包含准确率、适应耗时和 FAISS 耗时。

适应耗时包含 FAISS 计算，不含最终评估。

## 复现工具的测试范围

[四种配置的测试记录](docs/GPU_SMOKE_ACCEPTANCE.md)来自原实验环境，使用高斯噪声、强度 5 和种子 42。尚未在全新环境中用该入口重跑完整实验。

## 用 CPU 核验统计结果

在仓库根目录运行。若尚未通过 `setup` 准备实验源码，先执行下面的命令创建独立目录。已有该目录时请跳过。

```bash
git worktree add --detach ../ist-experiment-locked paper-experiments-180-24-locked
```

以下命令从归档指标重新计算统计量并运行单元测试，无需下载数据集或模型。

```bash
python reproduce.py stats --locked-repo ../ist-experiment-locked \
  --formal-results reproduction/reference-results/formal-results.json \
  --efficiency-results reproduction/reference-results/efficiency24-results.json \
  --output ../original-statistics-new
python3 -m unittest discover -s release_tools/tests -v
```
