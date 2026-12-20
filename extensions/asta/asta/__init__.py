"""ASTA: Anchored Self-Training for Test-time Adaptation.

实现「信息封闭」诊断与语义锚定修复：
  - clip_model : CLIP 封装、prompt 构造、文本分类头与文本锚
  - transforms : SimpAug 多视图生成（含 PLPD 打乱视图）
  - data       : 数据集加载与现实协议数据流（少类 / 时间相关 / 分块 / OOD 混入）
  - graph      : 构图（IST 原始 L2 / ASTA 归一化 + 互近邻 + CSLS）
  - propagate  : 无锚传播（复现 PLCA）与带钳制文本锚的传播（P1 / P2）
  - memory     : FIFO 记忆库（IST）与时效感知记忆库（ASTA）
  - aggregate  : NMS 极值聚合（IST）与极值校正软聚合（M2）
  - losses     : 双向 CE（IST）与类先验感知软蒸馏（M3）
  - pma        : 固定 / 自适应参数滑动平均
  - metrics    : ECE / NLL / OOD-AUC / 伪标签错误率 / 吞吐
  - trainer    : 在线 TTA 主循环
"""

__version__ = "0.1.0"

from .utils import set_seed, AverageMeter, Logger, save_json, get_device

__all__ = ["set_seed", "AverageMeter", "Logger", "save_json", "get_device"]
