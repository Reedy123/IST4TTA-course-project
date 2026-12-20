"""记忆库与评测指标的单元测试。

重点：环形缓冲的「当前批物理行号」必须正确，否则传播后取错行，
整个 IST 复现会静默出错。
"""

import os
import sys

import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from asta.memory import AnchoredMemoryBank, MemoryBank
from asta.metrics import (MetricTracker, ThroughputMeter, accuracy, ece, nll,
                          ood_scores, pseudo_label_error_rate, roc_auc)


@pytest.fixture(autouse=True)
def _seed():
    torch.manual_seed(0)


# --------------------------------------------------------------------------- #
# 记忆库
# --------------------------------------------------------------------------- #
def test_bank_fifo_before_full():
    b = MemoryBank(10, 4, 3, device="cpu")
    f = torch.randn(4, 4)
    l = torch.rand(4, 3)
    b.update(f, l, step=1)
    assert len(b) == 4
    assert not b.is_full
    gf, gl, gs, _ = b.get()
    assert torch.allclose(gf, f)
    assert torch.allclose(gl, l)
    assert (gs == 1).all()


def test_bank_fifo_overwrite_oldest():
    b = MemoryBank(6, 4, 3, device="cpu")
    for step in range(4):
        b.update(torch.full((2, 4), float(step)),
                 torch.full((2, 3), float(step)), step=step)
    assert len(b) == 6 and b.is_full
    f, _, _, _ = b.get()
    vals = set(f[:, 0].tolist())
    assert vals == {1.0, 2.0, 3.0}        # step 0 的两个条目已被覆盖


def test_bank_last_indices_before_full():
    b = MemoryBank(10, 4, 3, device="cpu")
    b.update(torch.randn(4, 4), torch.rand(4, 3), step=0)
    idx = b.last_indices(2)
    assert idx.tolist() == [2, 3]


def test_bank_last_indices_after_wrap():
    """满库后物理顺序错乱，last_indices 必须回到正确的物理行。"""
    b = MemoryBank(6, 2, 2, device="cpu")
    for step in range(5):
        b.update(torch.full((2, 2), float(step)), torch.zeros(2, 2), step=step)
    # 写入总量 10，容量 6 → ptr = 10 % 6 = 4，最后一批落在行 2,3
    idx = b.last_indices(2)
    f, _, _, _ = b.get()
    for i in idx.tolist():
        assert torch.allclose(f[i], torch.full((2,), 4.0))


def test_bank_last_indices_matches_written_rows():
    b = MemoryBank(8, 3, 2, device="cpu")
    for step in range(7):
        feat = torch.full((3, 3), float(step))
        b.update(feat, torch.zeros(3, 2), step=step)
        idx = b.last_indices(3)
        f, _, _, _ = b.get()
        for i in idx.tolist():
            assert torch.allclose(f[i], torch.full((3,), float(step)))


def test_bank_update_larger_than_capacity():
    b = MemoryBank(5, 3, 2, device="cpu")
    b.update(torch.randn(9, 3), torch.rand(9, 2), step=0)
    assert len(b) == 5 and b.is_full


def test_bank_empty_update():
    b = MemoryBank(5, 3, 2, device="cpu")
    b.update(torch.zeros(0, 3), torch.zeros(0, 2), step=0)
    assert len(b) == 0


def test_anchored_bank_entropy_filter():
    b = AnchoredMemoryBank(10, 3, 2, device="cpu", max_ent=0.5)
    feat = torch.randn(4, 3)
    lab = torch.rand(4, 2)
    ent = torch.tensor([0.1, 0.9, 0.2, 2.0])
    b.update(feat, lab, step=0, ent=ent)
    assert len(b) == 2          # 只留下 0.1 和 0.2


def test_anchored_bank_evicts_stale_high_entropy():
    """淘汰策略：熵高且陈旧的条目先被替换。"""
    b = AnchoredMemoryBank(4, 3, 2, device="cpu", tau=10.0)
    b.update(torch.zeros(4, 3), torch.zeros(4, 2), step=0,
             ent=torch.tensor([0.0, 0.0, 0.0, 5.0]))
    assert len(b) == 4
    new = torch.ones(1, 3)
    b.update(new, torch.zeros(1, 2), step=100, ent=torch.zeros(1))
    f, _, _, _ = b.get()
    # 唯一被替换的应是那个高熵条目
    replaced = (f.abs().sum(-1) == 3.0).nonzero().flatten().tolist()
    assert replaced == [3]


def test_anchored_bank_records_step():
    b = AnchoredMemoryBank(8, 3, 2, device="cpu")
    b.update(torch.randn(3, 3), torch.rand(3, 2), step=7)
    _, _, s, _ = b.get()
    assert (s == 7).all()


def test_anchored_bank_last_indices_points_at_written_rows():
    """回归：满库后按打分淘汰，写入行与 ptr 无关。

    继承父类按 ptr 推算的 last_indices 会取到别人的行，
    传播结果张冠李戴，表现为 corrected_top1 无故暴跌。
    """
    b = AnchoredMemoryBank(6, 2, 2, device="cpu", tau=10.0)
    for step in range(5):
        b.update(torch.full((2, 2), float(step)), torch.zeros(2, 2), step=step)
    idx = b.last_indices(2)
    f, _, _, _ = b.get()
    assert idx.numel() == 2
    for i in idx.tolist():
        assert torch.allclose(f[i], torch.full((2,), 4.0))


def test_anchored_bank_last_indices_partial_request():
    b = AnchoredMemoryBank(10, 2, 2, device="cpu")
    b.update(torch.full((4, 2), 7.0), torch.zeros(4, 2), step=0)
    idx = b.last_indices(2)
    f, _, _, _ = b.get()
    assert idx.tolist() == [2, 3]
    for i in idx.tolist():
        assert torch.allclose(f[i], torch.full((2,), 7.0))


def test_anchored_bank_last_indices_empty_after_no_write():
    b = AnchoredMemoryBank(10, 2, 2, device="cpu", max_ent=0.5)
    b.update(torch.randn(2, 2), torch.zeros(2, 2), step=0,
             ent=torch.tensor([9.0, 9.0]))
    assert b.last_indices(2).numel() == 0


# --------------------------------------------------------------------------- #
# 指标
# --------------------------------------------------------------------------- #
def test_accuracy():
    p = torch.tensor([[0.9, 0.1], [0.2, 0.8], [0.7, 0.3]])
    l = torch.tensor([0, 1, 1])
    assert accuracy(p, l) == pytest.approx(2 / 3)


def test_ece_perfect_calibration_is_zero():
    """置信度 = 准确率的每个 bin 里 ECE 为 0。"""
    n = 1000
    conf = torch.full((n,), 0.7)
    probs = torch.stack([conf, 1 - conf], dim=-1)
    labels = torch.zeros(n, dtype=torch.long)
    labels[: int(n * 0.7)] = 0
    labels[int(n * 0.7):] = 1
    # 预测全为 0，准确率 0.7，置信度 0.7 → ECE 接近 0
    assert ece(probs, labels) < 0.05


def test_ece_overconfident_is_positive():
    n = 500
    probs = torch.zeros(n, 2)
    probs[:, 0] = 0.99
    probs[:, 1] = 0.01
    labels = torch.zeros(n, dtype=torch.long)
    labels[: n // 2] = 1            # 一半是错的
    assert ece(probs, labels) > 0.4


def test_ece_in_range():
    probs = torch.softmax(torch.randn(200, 10), dim=-1)
    labels = torch.randint(0, 10, (200,))
    v = ece(probs, labels)
    assert 0.0 <= v <= 1.0


def test_nll_matches_manual():
    probs = torch.tensor([[0.7, 0.3], [0.4, 0.6]])
    labels = torch.tensor([0, 1])
    expected = -(torch.log(torch.tensor([0.7, 0.6]))).mean().item()
    assert nll(probs, labels) == pytest.approx(expected, abs=1e-5)


def test_roc_auc_perfect_and_random():
    id_scores = torch.ones(50)
    ood_scores_ = torch.zeros(50)
    assert roc_auc(id_scores, ood_scores_) == pytest.approx(1.0)
    assert roc_auc(ood_scores_, id_scores) == pytest.approx(0.0)


def test_roc_auc_against_sklearn_formula():
    torch.manual_seed(1)
    a = torch.randn(80)
    b = torch.randn(60)
    auc = roc_auc(a, b)
    # 暴力计算 Mann-Whitney U
    gt = sum(float(x > y) + 0.5 * float(x == y) for x in a for y in b)
    expected = gt / (len(a) * len(b))
    assert auc == pytest.approx(expected, abs=1e-4)


def test_ood_scores_msp_and_entropy():
    probs = torch.tensor([[0.9, 0.1], [0.5, 0.5]])
    msp = ood_scores(probs, "msp")
    assert torch.allclose(msp, torch.tensor([0.9, 0.5]))
    neg_ent = ood_scores(probs, "neg_entropy")
    assert neg_ent[0] > neg_ent[1]      # 越确定分数越高


def test_ood_scores_invalid_kind():
    with pytest.raises(ValueError):
        ood_scores(torch.rand(2, 2), "bad")


def test_pseudo_label_error_rate():
    pseudo = torch.tensor([[1.0, 0.0], [0.0, 1.0], [1.0, 0.0]])
    labels = torch.tensor([0, 0, 0])
    assert pseudo_label_error_rate(pseudo, labels) == pytest.approx(1 / 3)


def test_metric_tracker_aggregates():
    t = MetricTracker(3, device="cpu")
    for _ in range(3):
        p = torch.softmax(torch.randn(8, 3), dim=-1)
        l = torch.randint(0, 3, (8,))
        t.add(p, l, pseudo=p)
    out = t.compute()
    assert out["n"] == 24
    assert 0.0 <= out["top1"] <= 1.0
    assert "ece" in out and "nll" in out and "pseudo_err" in out


def test_metric_tracker_empty():
    assert MetricTracker(3, device="cpu").compute() == {}


def test_metric_tracker_ood():
    t = MetricTracker(3, device="cpu", ood=True)
    p_id = torch.tensor([[0.9, 0.1], [0.8, 0.2]])
    p_ood = torch.tensor([[0.5, 0.5], [0.45, 0.55]])
    t.add(p_id, torch.tensor([0, 0]), is_ood=torch.tensor([False, False]))
    t.add(p_ood, torch.tensor([0, 0]), is_ood=torch.tensor([True, True]))
    out = t.compute()
    assert "ood_auc" in out
    assert out["ood_auc"] > 0.5


def test_throughput_meter():
    m = ThroughputMeter()
    m.add(64, 2.0, 100.0)
    m.add(64, 2.0, 200.0)
    s = m.summary()
    assert s["img_per_s"] == pytest.approx(32.0)
    assert s["peak_mem_mb"] == 200.0
    assert s["total_images"] == 128
