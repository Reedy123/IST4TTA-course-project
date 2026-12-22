# WRN 自训练改进与混合视图评测

我们在 WRN-40-2 上比较了冲突样本降权、动量调整和评测视图对分类结果的影响。基于 release/paper-final 的 a9065bd1a37228e2d06ce23d6fb44d3f4fdf2d1d，沿用根目录 MIT 许可。所有命令在仓库根目录执行。无需旧实验结果、旧检查点或另一份仓库。

## 环境和数据

Linux x86_64、单张 NVIDIA GPU。历史实测 RTX 3080 Ti 12 GB、Python 3.10.13、PyTorch 1.13.1+cu117、FAISS GPU 1.7.4。依赖沿用根目录 reproduction/environment/linux-64.explicit.txt 和 pip-runtime.txt，不新增依赖。已有环境与数据可跳过安装和下载。

```bash
source "$(conda info --base)/etc/profile.d/conda.sh"
python3 reproduce.py install --prefix "$HOME/ist-env" --apply
conda activate "$HOME/ist-env"
bash deploy/00_fetch_weights.sh
python deploy/04_prepare_data.py --base . --download
tar -xf downloads/CIFAR-10-C.tar -C data/ CIFAR-10-C/motion_blur.npy CIFAR-10-C/fog.npy CIFAR-10-C/jpeg_compression.npy
```

若已有压缩包，放在 downloads/ 并省略 --download。仓库脚本只提取高斯噪声、标签和干净数据，最后一步补提其余三种。需要 data/cifar-10-batches-py/、data/CIFAR-10-C/ 和 data/ModelZoo/Hendrycks2020AugMixWRN.pt。运行器按 experiments/final_protocol.py 的 SOURCE_SHA 核对 AugMix 源权重。

## 验证和运行

```bash
export CUDA_VISIBLE_DEVICES=0
python extensions/dynamic_pma/test_v4.py
python extensions/dynamic_pma/run_v4.py --variant pma --cases gaussian_noise --smoke --dry-run
python extensions/dynamic_pma/run_v4.py --variant pma --cases gaussian_noise --smoke
```

--dry-run 只打印命令。--smoke 适应一个外层批次，评测前 16 张，预期生成 smoke=true、n=16 的 metrics.json。只检查流程，不能作为正式准确率。

分别运行三个正式方案。每条命令默认串行执行四种扰动，均从源权重独立开始。

```bash
python extensions/dynamic_pma/run_v4.py --variant caal
python extensions/dynamic_pma/run_v4.py --variant pma
python extensions/dynamic_pma/run_v4.py --variant both
```

可用 --cases fog 仅跑雾。control 为原效率方案，fixed086 为固定动量对照（第一批 0.9，之后 0.86）。使用 --out 指定输出根目录。每次创建新目录，不覆盖历史记录。

## 方法与复现配置

config.json 固定开发种子 42 和场景列表。适应命令复用 experiments/complete_protocol.py，模型 WRN-40-2，强度 5，批量 128，扩展 8 倍，学习率 0.001，迭代 1 次，记忆库 10000，加载进程 2。online_v4.py 复用当前批图传播、FAISS 资源复用和原 MomentumUpdate。policy_v4.py 实现以下策略。

- caal 在图校正改变类别时将该视图交叉熵乘以 1 − 0.8 × 原预测峰值，否则权重为 1。按视图数取均值，KL 项不变。
- pma 首批沿用 0.9。之后 r 为归一化熵的补数、同图多数票占比和冲突率的补数三者均值，动量为 0.85 + 0.14 × (1 − r)。
- both 同时启用两项。真实标签仅用于诊断与计分。

同一模型适应结束后冻结权重和 BN，按图片索引 i 使用 42+i 生成八个随机视图。Legacy 取八视图最大概率对应类别。Mixed 保留前六个，另用完整原图和水平翻转，判决规则相同。共计算十个视图，每个判决使用八个。已有可信检查点可直接回放，例如执行正式 pma 后运行以下命令。

```bash
ck=$(find results_dynamic_pma/full/pma/fog -name '*_adapt.pth' | sort | head -1)
test -f "$ck" && python extensions/dynamic_pma/run_v4.py --variant pma --cases fog --checkpoint "$ck"
```

若有多次运行，请手动指定所需检查点。回放的方案名和扰动须与权重相符。输出位于 results_dynamic_pma/{smoke,full}/方案/扰动/run_*/。paired.csv 含索引、真值与两个预测，metrics.json 含准确率、差值和联合评测时间。适应任务另有 adapt/ 下的配置、批次策略日志与权重。

## 归档结果

[逐扰动及均值](metrics/summary.csv) · [配对比较](metrics/paired.csv) · [回放核验](metrics/replay_audit.csv) · [改判明细](metrics/differences.csv)

Original 和 Ours 的回放使用历史 V2 权重。control 对应 Ours。可将历史模型路径传入 --checkpoint，在 --variant control 下评测，输出的标识为 control，请另行记录权重来源。历史 Original 的适应入口为根目录 online_complete.py 的 Original 模式。其余四个配置使用本扩展对应的实验实现。表内记录来自原实验归档，未在重新整理目录后重跑。summary.csv 的 adapt_s 为历史适应区间，paired.csv 的 mean 行次数为四场景合计。


## 主要结果

四种扰动等权平均，强度 5，种子 42，WRN-40-2。每种扰动 10,000 张，四种扰动共享底图。Original 和 Ours 使用本轮回放，其余采用各自适应后的联合评测。准确率单位为 %，差值为百分点。

|适应配置|Legacy|Mixed|Mixed 减 Legacy|
|---|---:|---:|---:|
|Original|89.3150|89.3350|+0.0200|
|Ours 固定 0.9|89.2775|89.2900|+0.0125|
|CAAL|89.2550|89.2175|−0.0375|
|固定 0.86|89.2950|89.3450|+0.0500|
|动态 PMA|89.2950|89.3450|+0.0500|
|CAAL + 动态 PMA|89.3075|89.3175|+0.0100|

## 训练和评测分别贡献多少

动态 PMA 搭配 Mixed 比 Original 搭配 Legacy 高 0.0300 个百分点，净多判对 12 次。沿同一条比较路径，先只把 Original 的视图换成 Mixed，净增加 8 次。再保持 Mixed，将 Original 换成包含效率优化的动态 PMA，纠正 81 次、新错 77 次，净增 4 次。后一差值为 +0.0100 个百分点，按底图配对的近似 95% 区间为 [−0.0524, +0.0724]。区间以每张底图四种扰动的正确性差值均值为观测，按均值加减 1.96 个标准误计算，未覆盖重新适应和跨种子波动。

|扰动|Original Mixed|固定 0.86 Mixed|动态 PMA Mixed|动态减 Original（百分点）|
|---|---:|---:|---:|---:|
|高斯噪声|87.30|87.31|87.30|0.00|
|运动模糊|92.61|92.65|92.65|+0.04|
|雾|90.19|90.28|90.28|+0.09|
|JPEG 压缩|87.24|87.14|87.15|−0.09|

在相同的效率方案上，动态 PMA 相对固定 0.9 的 Legacy 和 Mixed 分别提高 0.0175 和 0.0550 个百分点。相对固定 0.86，两者均值差均为零。Legacy 改判 11 次，其中纠正 4 次、新错 4 次。Mixed 改判 7 次，其中纠正 3 次、新错 3 次。不能据此证明动态调节有额外收益，也不能证明两种策略等效。若以当前准确率和实现复杂度选型，优先保留固定 0.86 加 Mixed 作为简化候选。

CAAL 单独使用时两列均低于 Ours。联合方案相比单独动态 PMA，Legacy 上升 0.0125 个百分点，Mixed 下降 0.0275 个百分点。没有一致增益。

## 核验记录与限制

从 supplement-audit.zip 复算 24 组逐图记录共 240,000 行，核对 105 行配对统计及 16 组共 1,264 批动量。固定组输入轨迹与历史 Ours 一致。原 V4 归档仅保留策略日志，无法独立复核旧输入轨迹。完整历史模型回放 8 组共 80,000 次，Legacy 有 4 次预测改变。

|模型与扰动|索引|真值|历史 → 回放|
|---|---:|---:|---|
|Ours 高斯噪声|1370|9|1 → 9|
|Original 雾|1299|7|0 → 7|
|Original 雾|6750|4|3 → 6|
|Original 雾|8788|5|5 → 3|

Original 的回放均值未变。Ours 的 Legacy 从 89.2750% 变为 89.2775%。本轮 Ours Mixed 为 89.2900%，历史 V3 日志为 89.2950%，两轮分开记录。改判原因尚未确定。

固定组和本轮回放使用 RTX 4090，动态组使用 RTX 3080 Ti。适应区间不含联合评测。主实验中 31.92% 的耗时降幅来自当前批次图传播和 FAISS 资源复用。这里仅测试了一个随机种子和四种扰动，动态 PMA 相对固定 0.86 的平均准确率没有提高。
