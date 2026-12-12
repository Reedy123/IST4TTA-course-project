# 共享GPU探索计划

首轮固定：4指定扰动、severity5、适应seed42、WRN-40-2、八视图、batch128、lr.001、iters1；残差与普通协方差统一λ=.5、谱范围[.1,10]及迹归一化。没有参数扫描。

共享五组：Original、Ours（原L2）、Ours-Prototype、Ours-Residual、Ours-Covariance。共20次适应及20次共享八视图评估；每个场景的Original/Ours只跑一次，供两个新方向比较。原型配置保持前一版本不变。所有输出进入新目录，不复用未经核验的旧准确率，也不覆盖正式结果。

```bash
python scripts/stage2_shared_experiments.py --phase dev --data /absolute/data --output /absolute/new-plan
python scripts/stage2_shared_experiments.py --phase dev --data /absolute/data --output /absolute/new-run --execute
```

DATA同时包含CIFAR-10-C和清洁CIFAR测试数据；源权重仍在仓库data/ModelZoo固定路径。部署环境沿用deploy/，脚本预检CUDA、FAISS GPU、扰动和源权重摘要。未提供数据不会启动正式训练。已生成计划的目录不能再次作为执行目录，需新路径。

脚本保留原型版的独立共享评估，评估增强种子42＋原索引；完整适应时间包含矩阵统计、分解、特征变换及原日志开销，评估在计时外。独立进程重置模型、随机种子、原型及统计。A*不叠加原型，不实现B*。

开发比较：残差vs欧氏判断是否有收益；残差vs普通协方差判断组内机制贡献；与Original同时比较准确率及耗时。需要额外记录邻居集合变化和GPU显存峰值，作为GPU接入验收，不可由CPU测试代替。没有证据前不继续调参。

--phase holdout生成11未调参扰动×43/44×5=110组；--phase full生成15×3×5=225组，仅在开发有效并冻结配置后执行。完整计划含开发集，不冒充独立验证。正式汇总按适应种子先平均场景再计算配对差值及时间减少比例，不把89.861%当本轮无需重跑的常数。

先跑2批GPU兼容性与关闭等价验收，再执行20组；本脚本默认计划完整运行，短程验收可从plan.json命令加--max_batches 2，短程结果必须独立目录且不得进入正式准确率表。
