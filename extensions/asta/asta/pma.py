"""参数滑动平均（PMA）：固定 π 与漂移自适应 π。

官方实现（utils/self_training.py 的 MomentumUpdate）对 state_dict 的**全部条目**
做统一 EMA，π 默认 0.9。论文表 7 显示最优 π 随骨干变化
（RN-50/101 在 π=0.9 最好，ViT-B/32 与 ViT-B/16 在 π=0 最好），
说明固定值必然次优——这正是「漂移自适应」的动机。
"""

import torch
import torch.nn as nn


class PMA:
    """参数滑动平均。

    mode:
        'fixed'      —— π 恒定（复现官方）
        'adaptive'   —— π_t = π_max - (π_max - π_min) · s_t，s_t∈[0,1] 为漂移证据
        'layerwise'  —— 浅层用大 π（保通用），深层用小 π（快适应）

    只对浮点张量做 EMA；整型 / 布尔缓冲区（如 BN 的 num_batches_tracked）
    直接取当前值，避免类型错误。
    """

    def __init__(self, model: nn.Module, pi: float = 0.9, mode: str = "fixed",
                 pi_min: float = 0.0, pi_max: float = 0.99):
        self.mode = mode
        self.pi = float(pi)
        self.pi_min = float(pi_min)
        self.pi_max = float(pi_max)
        self.params = {
            k: v.detach().clone() for k, v in model.state_dict().items()
        }
        self.history = []

    # ------------------------------------------------------------------ #
    def _pi_for(self, name: str, drift: float, total_layers: int, depth: int) -> float:
        if self.mode == "fixed":
            return self.pi
        if self.mode == "adaptive":
            s = min(max(float(drift), 0.0), 1.0)
            return self.pi_max - (self.pi_max - self.pi_min) * s
        if self.mode == "layerwise":
            # 浅层 depth 小 → π 大；深层 depth 大 → π 小
            frac = depth / max(total_layers - 1, 1)
            return self.pi_max - (self.pi_max - self.pi_min) * frac
        raise ValueError(f"未知 mode: {self.mode}")

    def step(self, model: nn.Module, drift: float = 0.0) -> float:
        """用当前模型参数更新滑动平均并写回模型。

        Args:
            drift: 漂移证据 s_t∈[0,1]，越大表示目标域偏离越大，应少保留源知识。
        Returns:
            本步实际使用的 π（adaptive / fixed 模式下的代表值）
        """
        sd = model.state_dict()
        names = list(sd.keys())
        total = len(names)
        new_params = {}
        pi_used = self.pi
        for depth, name in enumerate(names):
            cur = sd[name]
            if not torch.is_floating_point(cur):
                new_params[name] = cur.detach().clone()
                continue
            pi = self._pi_for(name, drift, total, depth)
            if self.mode != "layerwise":
                pi_used = pi
            new_params[name] = pi * self.params[name] + (1.0 - pi) * cur.detach().clone()
        self.params = new_params
        model.load_state_dict(new_params)
        self.history.append(float(pi_used))
        return float(pi_used)


def drift_from_flip_rate(flip_rate: float, scale: float = 0.5) -> float:
    """把「伪标签翻转率」映射成漂移证据 s∈[0,1]。

    flip_rate: 当前批传播后的标签与上一轮模型预测不一致的比例。
    """
    return min(max(flip_rate / max(scale, 1e-6), 0.0), 1.0)


def drift_from_feature_shift(cur_mean: torch.Tensor, src_mean: torch.Tensor) -> float:
    """用目标域特征均值与源域初始均值的余弦距离作为漂移证据，裁剪到 [0,1]。

    注意：源域均值只需在 t=0 用**当前模型**估计一次，不访问源数据，
    因此仍然满足 fully TTA 约束（这里用的是模型在零样本状态下的输出统计，
    而非源域真实统计）。
    """
    a = cur_mean / (cur_mean.norm() + 1e-12)
    b = src_mean / (src_mean.norm() + 1e-12)
    return float((1.0 - (a @ b)).clamp(0.0, 1.0).item())
