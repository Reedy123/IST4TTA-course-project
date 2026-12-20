"""多视图聚合：IST 的 NMS 极值聚合（式 2）与 ASTA 的极值校正软聚合（M2）。"""

import torch


def nms_select(view_probs: torch.Tensor) -> torch.Tensor:
    """IST 式(2)：取所有视图中概率最高的类别。

    论文写作 argmax_c {p_c(x̃_j)}_{j=1..m}，官方代码写作
    argmax(reshape(m*C)) % C，二者等价（全局最大值的类别即各类最大值的 argmax）。

    Args:
        view_probs: (m, C) 同一张图 m 个视图的预测概率
    Returns:
        (C,) one-hot 硬标签
    """
    cls = int(view_probs.max(dim=0).values.argmax())
    out = torch.zeros_like(view_probs[0])
    out[cls] = 1.0
    return out


def _trimmed_mean(x: torch.Tensor, trim: float) -> torch.Tensor:
    """沿第 0 维做截尾均值（去掉最高与最低各 trim 比例）。"""
    m = x.shape[0]
    lo = int(m * trim)
    hi = m - lo
    if hi - lo < 1:
        lo, hi = 0, m
    s, _ = torch.sort(x, dim=0)
    return s[lo:hi].mean(dim=0)


def soft_aggregate(
    view_probs: torch.Tensor,
    view_weights: torch.Tensor | None = None,
    trim: float = 0.25,
    class_bias: torch.Tensor | None = None,
    bias_strength: float = 1.0,
    temperature: float = 1.0,
) -> torch.Tensor:
    """M2：极值校正的软聚合。

    对比 IST 的 max-confidence 聚合（取 m×C 个概率的最大值，置信度系统性上偏，
    且偏向 logit 基线高的类），这里：
        1. 在对数概率域按类做稳健聚合（截尾均值或加权均值），而非取最大值
        2. 减去类级 logit 基线 bias_c，抵消 prediction-level hubness
        3. 温度缩放后归一化，输出**分布**而非硬标签

    Args:
        view_probs  : (m, C) 各视图预测概率
        view_weights: (m,) 视图可靠性权重（保真度 × 一致性 × PLPD）
        trim        : 截尾比例（view_weights 给定时忽略）
        class_bias  : (C,) 类级 logit 基线，通常取记忆库统计的类平均 logit
        bias_strength: 去基线强度 λ
        temperature : 输出温度
    """
    lp = torch.log(view_probs.clamp_min(1e-12))          # (m, C)

    if view_weights is not None:
        w = view_weights.clamp_min(0)
        w = w / (w.sum() + 1e-12)
        agg = (lp * w.unsqueeze(1)).sum(dim=0)
    else:
        agg = _trimmed_mean(lp, trim)

    if class_bias is not None and bias_strength > 0:
        agg = agg - bias_strength * class_bias.to(agg.dtype)

    return torch.softmax(agg / max(temperature, 1e-6), dim=-1)


def view_reliability(
    view_feats: torch.Tensor,
    orig_feat: torch.Tensor,
    view_probs: torch.Tensor,
    graph_probs: torch.Tensor | None = None,
    use_plpd: bool = False,
    plpd: torch.Tensor | None = None,
    eps: float = 1e-12,
) -> torch.Tensor:
    """视图可靠性权重 = 保真度 × 一致性 × 形状敏感性。

        保真度 : 该视图特征与原图特征的余弦相似度（DiffTPT 的过滤思想）
        一致性 : 该视图预测与图传播标签的吻合度（KL 的补）
        形状敏感性: PLPD，打乱 patch 前后的伪标签概率差（DeYO）

    Args:
        view_feats : (m, d) 各视图特征（未归一化即可）
        orig_feat  : (d,) 原图特征
        view_probs : (m, C)
        graph_probs: (C,) 图传播后的分布；None 时该项置 1
        plpd       : (m,) 各视图的 PLPD 值
    """
    vf = view_feats / (view_feats.norm(dim=-1, keepdim=True) + eps)
    of = orig_feat / (orig_feat.norm() + eps)
    fidelity = (vf @ of).clamp(0.0, 1.0)                    # (m,)

    if graph_probs is not None:
        gp = graph_probs.clamp_min(eps)
        kl = (view_probs.clamp_min(eps) * (
            torch.log(view_probs.clamp_min(eps)) - torch.log(gp).unsqueeze(0)
        )).sum(dim=-1)
        consistency = torch.exp(-kl)                        # (m,)
    else:
        consistency = torch.ones_like(fidelity)

    w = fidelity * consistency
    if use_plpd and plpd is not None:
        w = w * (plpd.clamp_min(0.0) + eps)
    return w / (w.mean() + eps)                             # 归一化到均值 1


def compute_class_bias(logits: torch.Tensor, hard_labels: torch.Tensor, n_class: int,
                       ema: float = 0.9, state: torch.Tensor | None = None):
    """由记忆库统计类级 logit 基线 b_c（用于去 hubness）。

    Args:
        logits     : (n, C) 记忆库中样本的 logit
        hard_labels: (n, C) one-hot 或软标签
        state      : 上一次的 b_c，用于滑动平均
    Returns:
        (b_c, 新 state)
    """
    mass = hard_labels.sum(0)
    b = (logits * hard_labels).sum(0) / (mass + 1e-8)
    b = torch.where(mass > 0, b, torch.zeros_like(b))
    if state is None:
        return b, b
    new = ema * state + (1.0 - ema) * b
    return new, new
