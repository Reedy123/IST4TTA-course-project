# ASTA — Anchored Self-Training for Test-time Adaptation

> 早期开发记录，包含旧目录和部署示例。当前运行方式和自定义 IST 基线的差异见[实验说明](README.md)。

- **研究假设**：如果相邻图片都被错分为同一类，仅靠邻居投票可能难以纠错。我们尝试引入类别文本特征作为额外参考。
- **两个可证命题**：
  - **P1** 无锚传播 `Y* = F·Y(0)`，`F=(1−α)(I−αS)⁻¹` 只由视觉图决定，不含独立语义项。
  - **P2** 钳制文本锚 `Y_u* = (I−αS_uu)⁻¹[(1−α)Y0 + α·w·S_ul·Y_l]`，粗体项与初始信念独立，是外部注入信息量的显式表达式。
- **三个修复模块**：M1 语义锚定传播 / M2 极值校正软聚合 / M3 类先验感知软蒸馏。

---

## 一、目录结构

```
asta_project/
├── asta/
│   ├── clip_model.py    CLIP 封装、prompt 构造、文本分类头与文本锚
│   ├── transforms.py    SimpAug 多视图生成（含 PLPD 打乱视图）
│   ├── data.py          数据集加载 + 现实协议数据流
│   ├── backends.py      kNN 后端（faiss-gpu → faiss-cpu → torch 三级回退）
│   ├── graph.py         构图（IST 原始 L2 / ASTA 归一化+互近邻+CSLS）
│   ├── propagate.py     P1 无锚传播 / P2 锚定传播 / 自定义 IST 基线中的 PLCA
│   ├── memory.py        FIFO 记忆库（IST）/ 时效感知记忆库（ASTA）
│   ├── aggregate.py     NMS 极值聚合（IST）/ 极值校正软聚合（M2）
│   ├── losses.py        双向 CE（IST）/ 类先验感知软蒸馏（M3）
│   ├── pma.py           固定 / 自适应 / 分层参数滑动平均
│   ├── metrics.py       top-1 / ECE / NLL / OOD-AUC / 伪标签错误率 / 吞吐
│   ├── trainer.py       在线 TTA 主循环（test-then-adapt）
│   └── utils.py         种子、计时、日志、JSON 落盘
├── experiments/
│   ├── run_main.py        标准 i.i.d. 协议主实验
│   ├── run_realistic.py   现实协议（少类 / 时间相关 / 分块 / OOD）
│   ├── run_mechanism.py   机理验证（三条曲线）
│   └── run_ablation.py    消融实验
├── scripts/
│   ├── run_main.sh / run_realistic.sh / run_mechanism.sh / run_ablation.sh
│   ├── smoke_test.sh      语法检查 + 单元测试
│   ├── check_resources.sh 多项目共存自检（环境隔离 / 显存 / 磁盘 / 缓存）
│   └── summarize.py       结果汇总成表
├── setup_server.sh        4090D 镜像一键部署（传整个文件夹后跑这一个脚本）
├── setup_reuse_env.sh     复用机器上已有的 conda 环境（如 PyTorch 2.7.1 + OpenCLIP）
├── DEPLOY.md              服务器部署说明（上传 / 硬盘 / 数据下载 / 多项目共存 / 复用环境）
├── tests/                 单元测试（含 P1/P2 的数学断言）
└── requirements.txt
```

---

## 二、环境

`setup_server.sh` 会**先读 GPU 的 compute capability，再看驱动版本**，据此选对应的 PyTorch：

| 机器 | 架构 / 算力 | 自动安装 |
|---|---|---|
| RTX 4090D 24GB | Ada, sm_89 | `torch 2.1.2 + cu118` |
| vGPU 48GB（A40 / L40S 等） | sm_86 / sm_89，驱动 13.0 | `torch 2.7.1 + cu126` |
| **RTX 5090 32GB** | **Blackwell, sm_120** | **`torch 2.7.1 + cu128`** |

> Blackwell 必须用 cu128：cu118 / cu126 不含 sm_120 kernel，
> `torch.cuda.is_available()` 会是 True，但一跑算子就报
> `no kernel image is available`。脚本装完会做 conv + matmul 真实算子自检来兜住这个坑。

**把整个 `asta_project` 文件夹传上服务器，然后在项目根目录执行：**

```bash
bash setup_server.sh          # 自动选 torch 版本 + 装 CLIP / 依赖 + 验收
conda activate asta
bash scripts/smoke_test.sh    # 145 个测试全绿才算环境没问题
```

上传方式、数据盘规划、ImageNet 授权、CLIP 权重离线准备、多项目共存、复用已有
PyTorch 2.7.1 / OpenCLIP 环境、**CUDA 13 驱动 / vGPU 机型选型**、按量计费提醒，
当前部署步骤见[实验说明](README.md)第 2 节。

> 机器上已有别的项目装好了 `PyTorch 2.7.1 + OpenCLIP 2.32.0`？
> 用 `bash setup_reuse_env.sh <环境名>` 补装依赖，运行加 `--clip-backend open_clip`。
> 本项目支持 `clip` / `open_clip` 双后端，使用相同来源的 OpenAI 权重，跨后端数值一致性未验证。

手动安装时的命令（以 CUDA 11.8 的 4090D 为例，与脚本等价）：

```bash
conda create -n asta python=3.10 -y && conda activate asta
conda install pytorch==2.1.2 torchvision==0.16.2 pytorch-cuda=11.8 -c pytorch -c nvidia -y
pip install faiss-gpu-cu11
pip install "numpy<2" "datasets==2.19.2" "timm<1.0" tqdm scipy scikit-learn pillow ftfy regex
pip install git+https://github.com/openai/CLIP.git
```

**版本选择依据**：
- 不用 PyTorch 1.13.1+cu117：cu117 对 sm_89 只靠 PTX JIT，4090D 上性能与稳定性都差。
- CUDA 13.0 驱动上不用 cu118：跨两个 major version，NVIDIA 只保证同 major 内向后兼容，改用 cu126。
- RTX 5090（sm_120）不用 cu118 / cu126：两者都不含 sm_120 kernel，必须 cu128；PyTorch 从 2.7.0 起提供 Blackwell 支持。
- PyTorch ≥2.6 会让 `clip.load()` 因 `weights_only=True` 失败：本项目加载 CLIP 前自动打补丁，无需手动处理。
- faiss 不可用时，`KNNBackend` 会自动回退到纯 torch 分块实现，**不阻塞运行**。

验收：

```bash
python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available())"
python -c "from asta.backends import KNNBackend; print(KNNBackend())"
python -c "import clip; m,_=clip.load('ViT-B/16', device='cpu'); print('clip ok')"
```

---

## 三、先跑测试

数学正确性是整个项目的地基，**动实验之前先确认测试全绿**：

```bash
bash scripts/smoke_test.sh
```

测试覆盖的关键断言：

| 测试 | 验证内容 |
|---|---|
| `test_p1_solution_is_linear_in_Y0` | P1：解对 Y0 严格线性（齐次 + 可加） |
| `test_p1_zero_input_gives_zero_output` | P1 推论：Y0=0 → Y*=0，无锚传播无法凭空产生语义 |
| `test_p2_injection_is_nonzero_and_independent` | P2：注入项非零且与 Y0 无关（两次不同 Y0 得到同一注入项） |
| `test_p2_zero_Y0_gives_pure_injection` | P1 输出 0 而 P2 输出非零——两者最干净的区别 |
| `test_nms_equals_reshape_argmax_formula` | 论文式(2) 与官方 `argmax(reshape(m*C))%C` 等价 |
| `test_bank_last_indices_after_wrap` | 环形缓冲满库后的当前批行号（否则复现会静默出错） |
| `test_roc_auc_against_sklearn_formula` | 手写 AUC 与 Mann-Whitney U 一致 |
| `test_trainer_runs_end_to_end` | 四种方法都能跑通完整循环（用假模型，不依赖 CLIP） |

---

## 四、运行

### 4.1 主实验（标准 i.i.d. 协议）

```bash
# 单个
python experiments/run_main.py --dataset cifar10 --arch ViT-B/16 --method asta

# 五个数据集 × 四种方法
bash scripts/run_main.sh ViT-B/16 0
python scripts/summarize.py --dir results/main
```

四种方法的口径：

| method | 含义 |
|---|---|
| `zeroshot` | 纯 CLIP 零样本，不聚合、不更新 |
| `simpaug` | 只做 SimpAug 极值聚合，不训练（论文 Ours(SimpAug) 档） |
| `ist` | 自定义 IST 基线：FIFO 库 / L2 图 / NMS / 双向 CE / 固定 PMA / fp16 |
| `asta` | M1 + M2 + M3 |

### 4.2 现实协议（论文的关键卖点）

```bash
# 少类：每批 1-4 类（StatA 的 Very Low 档）
python experiments/run_realistic.py --dataset imagenet --arch ViT-B/16 \
    --method ist --protocol few_class --n-class-per-batch 4

# 时间相关流 / 类别分块流
python experiments/run_realistic.py --dataset imagenet --protocol correlated
python experiments/run_realistic.py --dataset imagenet --protocol blocked

# 混入 50% OOD（报告 OOD-AUC）
python experiments/run_realistic.py --dataset cifar10 --ood-dataset cifar100 \
    --protocol ood --ood-ratio 0.5

# 全部
bash scripts/run_realistic.sh ViT-B/16 0
```

### 4.3 机理验证（三条曲线）

```bash
bash scripts/run_mechanism.sh ViT-B/16
```

| 实验 | 横轴 → 纵轴 | IST 预期 | ASTA 预期 | 依据 |
|---|---|---|---|---|
| `injection` | 离开无锚子空间的距离 d → 增益 | d≡0 | 正相关 | P2 |
| `class_density` | 批内类分布熵 → 退化量 | 单调下降 | 接近水平 | 推论 1.2 |
| `views` | 视图数 m → top-1 / ECE | top-1↑、ECE↑ | ECE 平坦 | P3 |

**方向正确即构成理论背书，不要求强显著。** 若 `views` 实验不支持 P3，删掉 P3 不影响主线。

### 4.4 消融

```bash
# 模块消融
python experiments/run_ablation.py --dataset cars --method asta --ablation no_anchor
python experiments/run_ablation.py --dataset cars --method asta --ablation no_soft
python experiments/run_ablation.py --dataset cars --method asta --ablation no_prior

# 复核官方未披露的实现细节
python experiments/run_ablation.py --dataset cars --method ist --ablation gamma      # 1,2,3,5
python experiments/run_ablation.py --dataset cars --method ist --ablation precision  # fp16/fp32
python experiments/run_ablation.py --dataset cars --method ist --ablation solver     # cg/iterative/scipy
```

---

## 四·补、细粒度数据集（Cars）稳定性修复（2026-12）

Cars（Stanford Cars，196 个细粒度类）上线后 ASTA 一度崩到 52.10（低于 zero-shot 63.74），
经 diagA–diagG 七组对照定位到三个独立 bug，均已修复：

| # | 根因 | 诊断铁证 | 修复 |
|---|---|---|---|
| A | 文本锚与视觉节点混在同一 top-k 竞争，CLIP 图像-文本 cosine(0.2–0.3) 远低于图像-图像(0.5–0.9)，锚进不了邻域 → `S_ul_nnz=0`，M1 注入恒为 0 | `S_ul_nnz=0`, `inj_rownorm=0`, `self_only==corrected` 逐位相同 | `build_anchored_affinity(anchor_topk=8)` 显式按 cosine 每视觉节点连最近 8 个锚，绕过 top-k 竞争 |
| B | ASTA 旧图 `ip+normalize+csls+gamma³` 在真实 CLIP 特征上把非自环边权压到 ~0.002，图退化 → 传播把聚合 65.7 打到 48.4 | diagG：换 l2 图后 `self_only` 0.484→**0.586**（+10 点） | `default_graph_config("asta")` 改稳健 `l2/unnorm/mutual=False/csls=False` |
| C | M2 去类级基线在长尾 196 类上量纲耦合，把聚合拉低；M3 类先验除近零长尾类放大上千倍劫持 argmax | diagA：`bias=0` 聚合 0.524→**0.657**；diagD：关类先验 corrected 0.387→0.484 | `bias_strength` 默认 0；`apply_class_prior` 加先验下界 `1%×均匀` |

关键点：
- 这三项是 **bug 修复，不是超参调优**——CIFAR-10（10 类、类间差异小）无法暴露，只有细粒度 196 类才会触发。
- `--bias-strength` / `--class-prior-strength` / `--no-view-weight` 保留为诊断开关，默认走稳健配置。
- `--diag-propagate` 可在一次运行内输出 `self_only` / `inj_only` / `ist_graph` / `hard_y0` / `norm_y0` 五个传播变体，以及 `graph_diag` 图统计，用于机理验证。
- 修复后 Cars ASTA 预期：`top1`（聚合）≈ 0.65，`corrected_top1`（传播）不低于 zero-shot 63.74，与"信息封闭"论点一致。

---

## 五、论文未披露但代码里有的细节（复现发现）

下表记录早期实现的参数选择。当前基线的入队与更新时点见[实验说明](README.md)第 5 节。

| 项 | 官方代码行为 | 参数位置 | 论文是否披露 |
|---|---|---|---|
| 亲和幂次锐化 | `relation ** gamma`，默认 `gamma=3` | `GraphConfig.gamma` | ✗ |
| 精度 | 图 / 标签 / 传播结果全 `float16` | `GraphConfig.precision` | ✗ |
| 建图度量 | **未归一化**特征 + L2 距离 | `GraphConfig.normalize/metric` | ✗（论文只说"相似度"） |
| 损失 | 双向 CE：`log_softmax(dim=0)` 与 `dim=1` 平均 | `losses.ist_criterion` | ✗（只说"与训练阶段相同"） |
| KL 锚定 | `π>0` 时额外加 KL(原始软标签‖输出) | `TTAConfig.kl_weight` | ✗ |
| 批大小 | `batch_size < 32` 被强制改成 32 | `TTAConfig.pad_batch_to` | ✗（表 10 的 batch=1 实为 1 图×32 视图） |
| PLCA 时机 | 记忆库未满 10K 时不做 PLCA | `TTAConfig.plca_min_bank` | ✗ |
| 文本特征 | 每步重新编码全部类别 prompt | `CLIPWrapper.prompt_cache=True` 可关闭 | ✗ |
| 报告精度 | 含 8 视图增强 | `TTAConfig.n_views` | ✗（与单视图基线不可直接比较） |

**口径警告**：IST 报告的精度含 8 视图增强，而 TDA/BATCLIP 等报单视图。对比时必须拆两列并同时报出视图数与吞吐，否则对比无效。

### 已确认的论文超参

- prompt 统一 `"a photo of a {class}"`（单模板，非集成）
- 学习率：ResNet `1e-6`，ViT `1e-5`；优化器 vanilla SGD（论文结论：带动量的优化器会持续退化）
- batch size 64；记忆队列 10K；传播系数 α=0.99；KNN K=50
- 冻结文本编码器与**所有归一化层**（避免小批量统计漂移）
- PMA π：论文表 7 显示 RN-50/101 在 π=0.9 最好，ViT-B/32 与 ViT-B/16 在 π=0 最好

**本项目在线 ASTA 的默认超参不同**：论文参数属于 offline 协议；在本项目的在线 test-then-adapt 协议下，`ViT + lr=1e-5 + π=0` 会在全量 CIFAR-10 上持续退化（原图准确率降至 57%）。经全量控制实验验证，ASTA 在线默认改为 **`lr=1e-6, π=0.9`**：原图 90.09%、聚合 91.07%、传播后 92.79%、伪标签错误率 8.93%。IST 仍保留论文参数，且所有脚本都可用 `--lr` / `--pi` 覆盖。

---

## 六、Go / No-Go 判据

**Go（够投稿）**——三条同时成立：

1. 标准协议五集平均相对 IST Online **≥ +2.0**（基准预估 +2.4）
2. 少类（Very Low）协议下**不退化**（相对零样本 ≥ 0），而 IST 明显退化
3. 三条机理曲线**方向与理论预测一致**

**No-Go（重新考虑选题）**：

- `class_density` 实验测不出 IST 退化 → 核心论断失效
- 文本锚的增益在标准协议和高方差协议下都测不到 → P2 空转

**ECE 预估是最高方差的部分**（CLIP logit scale=100 本身很尖锐，软目标收益可能被打折）。若 ECE 不降，删掉 P3/M2，主线不受影响。

---

## 七、结果格式

每个实验落一个 JSON：

```json
{
  "top1": 0.7163,
  "ece": 0.0412,
  "nll": 1.2843,
  "pseudo_err": 0.2104,
  "n": 50000,
  "img_per_s": 41.2,
  "peak_mem_mb": 9834.5,
  "method": "asta",
  "dataset": "cars",
  "arch": "ViT-B/16",
  "seed": 0
}
```

OOD 协议下额外含 `ood_auc`；消融结果含 `ablation` 与 `value` 字段。

---

## 八、常见问题

**Q：faiss 装不上？**
不用管。`KNNBackend` 会回退到纯 torch 分块实现，语义完全一致（`metric='l2'` 返回平方欧氏距离，与 `faiss.IndexFlatL2` 对齐），只是慢一些。

**Q：ImageNet 类别名从哪来？**
`--classname-file` 指定一个每行一个类名的文本文件；不给时依次尝试 `clip.imagenet_classes`、`open_clip.IMAGENET_CLASSNAMES`。

**Q：显存不够？**
正式实验优先使用 `--batch-size 64 --micro-batch 8`：DataLoader 和伪标签/图传播仍按有效 batch 64 计算，CLIP 反向分成 8 个样本的微批，每个有效 batch 只更新一次参数。随机视图只生成一次并在伪标签前向与反向之间复用。不要为了正式主表直接降低 `--batch-size` 或 `--n-views`，那会改变实验口径。

**Q：跑太慢？**
`--resolve-every 5`（每 5 批重解一次传播）+ CG 热启动。官方 IST 每批对全库重解 C 次 CG（ImageNet 即 1000 次），占墙钟 80~95%，这是主要瓶颈。
