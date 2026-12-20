"""视图聚合、损失与 PMA 的单元测试。

对应论文的 C2（极值置信偏置）、C3（硬标签 + dim=0 双向 CE + 隐式类质量拉平）
以及修复模块 M2 / M3。
"""

import os
import sys

import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from asta.aggregate import (compute_class_bias, nms_select, soft_aggregate,
                            view_reliability)
from asta.losses import (entropy_loss, info_max_loss, ist_criterion, kl_anchor,
                         soft_ce)
from asta.pma import PMA, drift_from_feature_shift, drift_from_flip_rate


@pytest.fixture(autouse=True)
def _seed():
    torch.manual_seed(0)


# --------------------------------------------------------------------------- #
# NMS 极值聚合（IST 式 2）
# --------------------------------------------------------------------------- #
def test_nms_select_takes_global_max_class():
    probs = torch.tensor([
        [0.1, 0.9, 0.0],
        [0.2, 0.3, 0.5],
        [0.8, 0.1, 0.1],
    ])
    out = nms_select(probs)
    assert out.shape == (3,)
    assert out.argmax().item() == 1          # 0.9 是全局最大
    assert torch.allclose(out.sum(), torch.tensor(1.0))


def test_nms_equals_reshape_argmax_formula():
    """论文式(2) 与官方代码 argmax(reshape(m*C)) % C 必须等价。"""
    for _ in range(20):
        probs = torch.rand(5, 7)
        a = nms_select(probs).argmax().item()
        b = int(probs.reshape(-1).argmax().item()) % 7
        assert a == b


def test_nms_bias_favours_high_baseline_class():
    """C2 的可观测形式：极值聚合系统性偏向基线概率高的类。"""
    m, C = 8, 4
    # 类 0 的基线高一点点，其余类噪声相同
    base = torch.full((C,), 0.2)
    base[0] = 0.26
    counts = torch.zeros(C)
    for _ in range(500):
        noise = torch.rand(m, C) * 0.1
        probs = (base.unsqueeze(0) + noise)
        probs = probs / probs.sum(-1, keepdim=True)
        counts[nms_select(probs).argmax()] += 1
    assert counts[0] > counts[1:].mean()


# --------------------------------------------------------------------------- #
# M2：极值校正软聚合
# --------------------------------------------------------------------------- #
def test_soft_aggregate_outputs_distribution():
    probs = torch.rand(8, 10)
    probs = probs / probs.sum(-1, keepdim=True)
    out = soft_aggregate(probs)
    assert out.shape == (10,)
    assert torch.allclose(out.sum(), torch.tensor(1.0), atol=1e-5)
    assert (out >= 0).all()


def test_soft_aggregate_less_overconfident_than_nms():
    """M2 的核心收益：输出分布而非 one-hot，置信度不应系统性上偏。"""
    m, C = 8, 20
    over = []
    for _ in range(200):
        probs = torch.softmax(torch.randn(m, C) * 0.5, dim=-1)
        nms_conf = probs.max().item()
        soft_conf = soft_aggregate(probs).max().item()
        over.append(nms_conf - soft_conf)
    assert sum(over) / len(over) > 0


def test_soft_aggregate_respects_view_weights():
    probs = torch.tensor([
        [0.9, 0.1],
        [0.1, 0.9],
    ])
    w = torch.tensor([10.0, 1.0])
    out = soft_aggregate(probs, view_weights=w)
    assert out[0] > out[1]


def test_soft_aggregate_class_bias_removes_hubness():
    """减去类级 logit 基线后，高基线类不应再被系统性偏好。"""
    m, C = 8, 4
    bias = torch.tensor([2.0, 0.0, 0.0, 0.0])
    wins_raw, wins_debiased = 0, 0
    for _ in range(300):
        logits = torch.randn(m, C) * 0.3 + bias.unsqueeze(0)
        probs = torch.softmax(logits, dim=-1)
        if soft_aggregate(probs).argmax().item() == 0:
            wins_raw += 1
        if soft_aggregate(probs, class_bias=bias, bias_strength=1.0).argmax().item() == 0:
            wins_debiased += 1
    assert wins_raw > wins_debiased


def test_soft_aggregate_temperature_flattens():
    probs = torch.softmax(torch.randn(8, 10), dim=-1)
    sharp = soft_aggregate(probs, temperature=0.5)
    flat = soft_aggregate(probs, temperature=2.0)
    assert sharp.max() > flat.max()


def test_view_reliability_prefers_faithful_view():
    orig = torch.randn(16)
    good = orig.clone() + 0.01 * torch.randn(16)
    bad = torch.randn(16)
    feats = torch.stack([good, bad])
    probs = torch.softmax(torch.randn(2, 5), dim=-1)
    w = view_reliability(feats, orig, probs)
    assert w[0] > w[1]


def test_view_reliability_consistency_term():
    orig = torch.randn(8)
    feats = orig.unsqueeze(0).repeat(2, 1)
    p = torch.softmax(torch.randn(2, 5), dim=-1)
    graph = torch.softmax(torch.randn(5), dim=-1)
    w = view_reliability(feats, orig, p, graph_probs=graph)
    assert w.shape == (2,)
    assert (w > 0).all()


def test_compute_class_bias_matches_manual():
    logits = torch.randn(20, 4)
    labels = torch.eye(4)[torch.randint(0, 4, (20,))]
    b, _ = compute_class_bias(logits, labels, 4)
    for c in range(4):
        m = labels[:, c] > 0
        if m.any():
            assert torch.allclose(b[c], logits[m, c].mean(), atol=1e-5)


def test_compute_class_bias_ema():
    logits = torch.randn(10, 3)
    labels = torch.eye(3)[torch.randint(0, 3, (10,))]
    b1, s1 = compute_class_bias(logits, labels, 3, ema=0.9, state=None)
    logits2 = torch.randn(10, 3)
    b2, _ = compute_class_bias(logits2, labels, 3, ema=0.9, state=s1)
    assert not torch.allclose(b2, b1)
    assert torch.allclose(b2, 0.9 * s1 + 0.1 * compute_class_bias(logits2, labels, 3)[0],
                          atol=1e-5)


# --------------------------------------------------------------------------- #
# 损失
# --------------------------------------------------------------------------- #
def test_ist_criterion_shape_and_positivity():
    out = torch.randn(8, 5)
    tgt = torch.eye(5)[torch.randint(0, 5, (8,))]
    loss = ist_criterion(out, tgt)
    assert loss.ndim == 0
    assert loss.item() > 0


def test_ist_criterion_uses_dim0():
    """官方损失依赖跨样本 softmax（dim=0）：批内样本互相影响。"""
    tgt = torch.eye(3)[torch.tensor([0, 1, 2])]
    a = torch.randn(3, 3)
    b = a.clone()
    b[2] = torch.randn(3)          # 只改第三个样本
    la = ist_criterion(a, tgt)
    lb = ist_criterion(b, tgt)
    # 逐样本独立损失不会因其它样本改变而变化
    assert not torch.allclose(la, lb)


def test_ist_criterion_degenerate_batch_of_one():
    """batch=1 时 dim=0 项退化——这正是官方强制补到 32 的原因。"""
    out = torch.randn(1, 5)
    tgt = torch.eye(5)[torch.tensor([2])]
    loss = ist_criterion(out, tgt)
    assert torch.isfinite(loss)


def test_soft_ce_equals_kl_up_to_constant():
    out = torch.randn(6, 5)
    tgt = torch.softmax(torch.randn(6, 5), dim=-1)
    ce = soft_ce(out, tgt)
    logp = torch.log_softmax(out, dim=-1)
    ent = -(tgt * torch.log(tgt.clamp_min(1e-12))).sum(-1).mean()
    kl = (tgt * (torch.log(tgt.clamp_min(1e-12)) - logp)).sum(-1).mean()
    assert torch.allclose(ce, kl + ent, atol=1e-5)


def test_soft_ce_weights():
    """权重按和归一（加权平均）：只给第一个样本权重时等于单样本损失。"""
    out = torch.randn(4, 3)
    tgt = torch.softmax(torch.randn(4, 3), dim=-1)
    w = torch.tensor([1.0, 0.0, 0.0, 0.0])
    loss_w = soft_ce(out, tgt, weights=w)
    loss_0 = soft_ce(out[:1], tgt[:1])
    assert torch.allclose(loss_w, loss_0, atol=1e-5)
    # 全 1 权重等价于普通均值
    ones = torch.ones(4)
    assert torch.allclose(soft_ce(out, tgt, weights=ones), soft_ce(out, tgt), atol=1e-5)


def test_soft_ce_label_smoothing_flattens_target():
    out = torch.randn(4, 5)
    tgt = torch.eye(5)[torch.tensor([0, 1, 2, 3])]
    hard = soft_ce(out, tgt)
    smooth = soft_ce(out, tgt, label_smoothing=0.5)
    assert not torch.allclose(hard, smooth)


def test_soft_ce_vs_hard_ce_on_onehot():
    out = torch.randn(4, 5)
    tgt = torch.eye(5)[torch.tensor([0, 1, 2, 3])]
    ce = soft_ce(out, tgt)
    ref = torch.nn.functional.cross_entropy(out, tgt.argmax(-1))
    assert torch.allclose(ce, ref, atol=1e-5)


def test_kl_anchor_zero_when_matched():
    p = torch.softmax(torch.randn(4, 5), dim=-1)
    loss = kl_anchor(torch.log(p + 1e-12), p)
    assert loss.abs().item() < 1e-4


def test_entropy_and_info_max():
    out = torch.randn(8, 5)
    assert entropy_loss(out).item() > 0
    # info_max = 条件熵 - 边际熵，可为负
    assert torch.isfinite(info_max_loss(out))


def test_info_max_prefers_diverse_confident():
    """信息最大化：既 confident 又类均衡时取值更低。"""
    confident_balanced = torch.eye(4) * 20.0
    collapsed = torch.zeros(4, 4)
    collapsed[:, 0] = 20.0
    assert info_max_loss(confident_balanced) < info_max_loss(collapsed)


# --------------------------------------------------------------------------- #
# PMA
# --------------------------------------------------------------------------- #
class _Toy(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.lin = torch.nn.Linear(4, 4)
        self.bn = torch.nn.BatchNorm1d(4)

    def forward(self, x):
        return self.bn(self.lin(x))


def test_pma_fixed_blends_parameters():
    m = _Toy()
    pma = PMA(m, pi=0.9, mode="fixed")
    init = m.lin.weight.detach().clone()
    with torch.no_grad():
        m.lin.weight.add_(1.0)
    new = m.lin.weight.detach().clone()
    pma.step(m)
    expected = 0.9 * init + 0.1 * new
    assert torch.allclose(m.lin.weight, expected, atol=1e-5)


def test_pma_skips_integer_buffers():
    """BN 的 num_batches_tracked 是整型，不能做 EMA。"""
    m = _Toy()
    pma = PMA(m, pi=0.5, mode="fixed")
    m(torch.randn(4, 4))          # 推进 num_batches_tracked
    pma.step(m)
    assert torch.is_floating_point(m.state_dict()["bn.num_batches_tracked"]) is False


def test_pma_adaptive_pi_decreases_with_drift():
    m = _Toy()
    pma = PMA(m, pi=0.9, mode="adaptive", pi_min=0.0, pi_max=0.99)
    pi_low = pma.step(m, drift=0.0)
    pi_high = pma.step(m, drift=1.0)
    assert pi_low > pi_high
    assert pi_high == pytest.approx(0.0, abs=1e-6)


def test_pma_layerwise_monotone():
    m = _Toy()
    pma = PMA(m, mode="layerwise", pi_min=0.0, pi_max=0.99)
    pma.step(m)
    assert len(pma.history) == 1


def test_drift_from_flip_rate_bounds():
    assert drift_from_flip_rate(0.0) == 0.0
    assert drift_from_flip_rate(1.0) == 1.0
    assert 0.0 <= drift_from_flip_rate(0.25, scale=0.5) <= 1.0


def test_drift_from_feature_shift():
    a = torch.randn(16)
    assert drift_from_feature_shift(a, a) < 1e-5
    # 反向均值 → 余弦距离 2，被裁剪到 [0,1]
    assert drift_from_feature_shift(a, -a) == pytest.approx(1.0)
    # 无关方向落在中间
    v = drift_from_feature_shift(a, torch.randn(16))
    assert 0.0 <= v <= 1.0
