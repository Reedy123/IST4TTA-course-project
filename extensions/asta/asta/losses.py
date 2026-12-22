"""训练目标：IST 的双向 CE（官方实现）与 ASTA 的类先验感知软蒸馏（M3）。"""

import torch
import torch.nn.functional as F


def ist_criterion(outputs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    """沿用官方 online_clip.py 中 criterion 的双向交叉熵计算方式。

    沿**样本轴**与**类别轴**各做一次 softmax 后取平均：

        loss_i = -targets * log_softmax(outputs, dim=0)   # 跨样本归一化
        loss_t = -targets * log_softmax(outputs, dim=1)   # 跨类别归一化
        loss   = (loss_i + loss_t) / 2

    论文只说「采用与训练阶段相同的损失函数」，未披露 dim=0 这一项。
    该项要求批大小 ≥ 2（否则跨样本 softmax 退化），这正是官方代码里
    `batch_size < 32 → 32` 强制补齐的原因。

    Args:
        outputs: (B, C) logits
        targets: (B, C) one-hot 硬标签
    """
    loss_i = -targets * torch.log_softmax(outputs, dim=0)
    loss_t = -targets * torch.log_softmax(outputs, dim=1)
    loss = (loss_i + loss_t) / 2.0
    return loss.sum(dim=-1).mean()


def soft_ce(outputs, soft_targets, weights=None, label_smoothing=0.0):
    """M3：软目标交叉熵（等价于 KL(Y* ‖ p) 去掉常数项）。

    与 IST 的 argmax 硬标签相比，保留了传播后验的完整分布信息，
    这是抑制确认偏差与改善校准的主要来源。

    Args:
        outputs      : (B, C) logits
        soft_targets : (B, C) 目标分布（行和为 1）
        weights      : (B,) 逐样本权重；按权重和归一（加权平均），
                       全 1 时与普通均值一致
        label_smoothing: 目标平滑系数
    """
    logp = torch.log_softmax(outputs, dim=-1)
    if label_smoothing > 0:
        C = outputs.shape[-1]
        soft_targets = (1.0 - label_smoothing) * soft_targets + label_smoothing / C
    loss = -(soft_targets * logp).sum(dim=-1)
    if weights is None:
        return loss.mean()
    w = weights.to(loss.dtype)
    return (loss * w).sum() / (w.sum() + 1e-12)


def kl_anchor(outputs: torch.Tensor, soft_labels: torch.Tensor) -> torch.Tensor:
    """官方在 π>0 时额外加入的锚定项：KL(原始软标签 ‖ 当前输出)。

    论文只讲了 PMA，未披露这一项。它用**修正前**的软标签做自蒸馏锚，
    与 PMA 共同构成两套防遗忘机制。
    """
    return F.kl_div(
        torch.log_softmax(outputs, dim=-1), soft_labels, reduction="batchmean"
    )


def entropy_loss(outputs: torch.Tensor) -> torch.Tensor:
    """预测熵（Tent / SAR 等基线用）。"""
    p = torch.softmax(outputs, dim=-1)
    return -(p * torch.log(p.clamp_min(1e-12))).sum(dim=-1).mean()


def info_max_loss(outputs: torch.Tensor) -> torch.Tensor:
    """信息最大化（SHOT 用）：条件熵最小化 + 边际熵最大化。"""
    p = torch.softmax(outputs, dim=-1)
    cond = -(p * torch.log(p.clamp_min(1e-12))).sum(dim=-1).mean()
    mean_p = p.mean(dim=0)
    marg = -(mean_p * torch.log(mean_p.clamp_min(1e-12))).sum()
    return cond - marg


def build_loss(name: str):
    """按名字取损失函数，便于实验脚本切换。"""
    table = {
        "ist_bidirectional": ist_criterion,
        "soft_ce": soft_ce,
        "entropy": entropy_loss,
        "info_max": info_max_loss,
    }
    if name not in table:
        raise ValueError(f"未知损失 {name}，可选 {list(table)}")
    return table[name]
