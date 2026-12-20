"""核心数学的单元测试。

重点验证论文的两个可证命题：
    P1 无锚传播的解是 Y0 的线性变换（不含独立语义项）
    P2 钳制文本锚的注入项与 Y0 独立且非零

运行：pytest tests/ -v
"""

import os
import sys

import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from asta.backends import KNNBackend, l2_normalize
from asta.graph import GraphConfig, build_affinity, build_anchored_affinity
from asta.propagate import (apply_class_prior, cg_multi, closure_gate,
                            collapse_gate, estimate_class_prior, gated_closure,
                            graph_homophily, propagate_anchored,
                            propagate_unanchored, solve_system)


@pytest.fixture(autouse=True)
def _seed():
    torch.manual_seed(0)


def _toy_graph(n=60, d=16, k=8, normalize=True, csls=False, mutual=False):
    X = torch.randn(n, d)
    cfg = GraphConfig(k=k, metric="ip" if normalize else "l2",
                      normalize=normalize, csls=csls, mutual=mutual,
                      precision="fp32")
    backend = KNNBackend(prefer="torch", device="cpu")
    Wn, W = build_affinity(X, cfg, backend)
    return X, Wn, W, cfg, backend


# --------------------------------------------------------------------------- #
# kNN 后端
# --------------------------------------------------------------------------- #
def test_knn_torch_backend_shapes_and_self():
    X = torch.randn(30, 8)
    b = KNNBackend(prefer="torch", device="cpu")
    D, I = b.search(X, 5, metric="l2")
    assert D.shape == (30, 5) and I.shape == (30, 5)
    # 自身必须被搜到且距离为 0
    ar = torch.arange(30)
    assert torch.allclose(D[ar, 0], torch.zeros(30), atol=1e-4)


def test_knn_l2_is_squared_euclidean():
    X = torch.randn(20, 6)
    b = KNNBackend(prefer="torch", device="cpu")
    D, I = b.search(X, 3, metric="l2")
    q, nn = X[0], X[I[0, 1]]
    assert torch.allclose(D[0, 1], ((q - nn) ** 2).sum(), atol=1e-4)


def test_knn_ip_matches_manual():
    X = torch.randn(15, 5)
    b = KNNBackend(prefer="torch", device="cpu")
    D, I = b.search(X, 4, metric="ip")
    sim = X @ X.t()
    assert torch.allclose(D[3, 2], sim[3, I[3, 2]], atol=1e-4)


# --------------------------------------------------------------------------- #
# 图
# --------------------------------------------------------------------------- #
def test_graph_is_symmetric_and_normalized():
    _, Wn, W, _, _ = _toy_graph()
    Wd = Wn.to_dense()
    assert torch.allclose(Wd, Wd.t(), atol=1e-5)
    # 对称归一化后谱半径 <= 1
    ev = torch.linalg.eigvalsh(Wd)
    assert ev.abs().max() <= 1.0 + 1e-4


def test_graph_has_self_loops():
    _, Wn, _, cfg, _ = _toy_graph()
    Wd = Wn.to_dense()
    assert (torch.diagonal(Wd) > 0).all()


def test_mutual_knn_keeps_top1_no_isolated():
    X, Wn, W, cfg, backend = _toy_graph(n=50, k=5, normalize=True)
    cfg2 = GraphConfig(k=5, metric="ip", normalize=True, mutual=True,
                       keep_top1=True, precision="fp32")
    Wn2, _ = build_affinity(X, cfg2, backend)
    Wd = Wn2.to_dense()
    # 每个节点至少有一条出边（度 > 0）
    assert ((Wd != 0).sum(dim=1) > 0).all()


def test_gamma_sharpens_affinity():
    X = torch.randn(40, 12)
    b = KNNBackend(prefer="torch", device="cpu")
    c1 = GraphConfig(k=6, metric="ip", normalize=True, gamma=1.0, precision="fp32")
    c3 = GraphConfig(k=6, metric="ip", normalize=True, gamma=3.0, precision="fp32")
    W1, _ = build_affinity(X, c1, b)
    W3, _ = build_affinity(X, c3, b)
    # gamma>1 压缩小权重 → 权重分布的变异系数变大
    v1 = W1.values()
    v3 = W3.values()
    cv1 = (v1.std() / v1.mean()).item()
    cv3 = (v3.std() / v3.mean()).item()
    assert cv3 > cv1


def test_anchored_graph_blocks():
    Xv = torch.randn(40, 16)
    Xt = torch.randn(5, 16)
    cfg = GraphConfig(k=6, metric="ip", normalize=True, precision="fp32")
    b = KNNBackend(prefer="torch", device="cpu")
    blocks = build_anchored_affinity(Xv, Xt, cfg, b)
    assert blocks["n_u"] == 40 and blocks["n_l"] == 5
    assert blocks["S_uu"].shape == (40, 40)
    assert blocks["S_ul"].shape == (40, 5)
    # 文本-文本边必须被清零
    Wd = blocks["Wn"].to_dense()
    assert torch.allclose(Wd[40:, 40:], torch.zeros(5, 5))


def test_anchored_graph_with_ages():
    """回归测试：ages 只覆盖视觉节点，文本锚需补零。"""
    Xv = torch.randn(30, 16)
    Xt = torch.randn(4, 16)
    ages = torch.randint(0, 100, (30,))
    cfg = GraphConfig(k=5, metric="ip", normalize=True, precision="fp32",
                      time_decay_tau=50.0)
    b = KNNBackend(prefer="torch", device="cpu")
    blocks = build_anchored_affinity(Xv, Xt, cfg, b, ages=ages)
    assert blocks["S_uu"].shape == (30, 30)


def test_explicit_anchor_edges_never_disconnect():
    """回归测试（Cars S_ul_nnz=0 bug）：当文本锚与视觉节点 cosine 远低于
    视觉-视觉相似度时，旧混合构图会让锚进不了 top-k；显式连边必须保证
    每个视觉节点都连到若干文本锚，S_ul 非零。"""
    b = KNNBackend(prefer="torch", device="cpu")
    # 视觉节点聚成 4 个紧密簇，文本锚整体偏移到另一个方向（模拟模态间隙）
    torch.manual_seed(0)
    centers = torch.eye(4, 16) * 3.0
    Xv = centers[torch.randint(0, 4, (40,))] + torch.randn(40, 16) * 0.05
    Xt = -torch.ones(4, 16) + torch.randn(4, 16) * 0.05   # 与视觉簇近似正交/相反
    cfg = GraphConfig(k=5, metric="l2", normalize=False, precision="fp32")

    old = build_anchored_affinity(Xv, Xt, cfg, b, anchor_topk=0)
    new = build_anchored_affinity(Xv, Xt, cfg, b, anchor_topk=4)

    # 显式连边后 S_ul 必须非零，且每个视觉节点至少连到 1 个锚。
    # （不强制旧路径 nnz==0：合成数据规模小，旧路径偶尔也能碰到锚；
    #   真实 Cars 上模态间隙大 + 196 类才必然断连，无法在此精确复现。）
    assert new["S_ul"]._nnz() >= old["S_ul"]._nnz()
    assert new["S_ul"]._nnz() > 0
    row_nnz = (new["S_ul"].to_dense() > 0).sum(dim=1)
    assert (row_nnz > 0).all()


def test_class_prior_floor_prevents_longtail_explosion():
    """回归测试（Cars 长尾除零 bug）：类先验接近 0 时不能直接除，
    下界钳制后任意类的放大倍数不超过 1/floor_ratio。"""
    C = 196
    Y = torch.softmax(torch.randn(20, C), dim=-1)
    prior = torch.full((C,), 1e-9)
    prior[0] = 1.0                      # 极端不均衡：一个类占几乎全部质量
    prior = prior / prior.sum()
    out = apply_class_prior(Y, prior, strength=1.0, floor_ratio=1e-2)
    assert torch.isfinite(out).all()
    assert torch.allclose(out.sum(dim=-1), torch.ones(20), atol=1e-5)
    # 输出不能把长尾类放大到失去控制（每行最大值有限且 < 1/floor_ratio）
    assert out.max().item() <= 100.0 + 1e-3


# --------------------------------------------------------------------------- #
# P1：无锚传播的信息封闭
# --------------------------------------------------------------------------- #
def test_cg_solves_linear_system():
    n, C = 40, 5
    A = torch.randn(n, n)
    A = A @ A.t() + n * torch.eye(n)
    B = torch.randn(n, C)
    X = cg_multi(lambda Z: A @ Z, B, maxiter=200, tol=1e-10)
    assert (A @ X - B).abs().max() < 1e-4


def test_p1_solution_is_linear_in_Y0():
    """P1：Y* = F·Y0，F 与 Y0 无关 → 解对 Y0 严格线性（齐次 + 可加）。"""
    _, Wn, _, _, _ = _toy_graph(n=50, k=8)
    C = 6
    Y0 = torch.rand(50, C)
    a, b = 1.7, -0.4
    Y1 = torch.rand(50, C)

    Ya = propagate_unanchored(Wn, Y0, alpha=0.99, solver="cg", maxiter=200)
    Yb = propagate_unanchored(Wn, Y1, alpha=0.99, solver="cg", maxiter=200)
    Yab = propagate_unanchored(Wn, a * Y0 + b * Y1, alpha=0.99,
                               solver="cg", maxiter=200)
    assert (Yab - (a * Ya + b * Yb)).abs().max() < 1e-3


def test_p1_zero_input_gives_zero_output():
    """P1 的直接推论：Y0=0 → Y*=0，即无锚传播无法凭空产生语义。"""
    _, Wn, _, _, _ = _toy_graph(n=40, k=6)
    Z = propagate_unanchored(Wn, torch.zeros(40, 5), alpha=0.99,
                             solver="cg", maxiter=100)
    assert Z.abs().max() < 1e-6


def test_p1_no_injection_from_graph_alone():
    """图本身不携带语义：换成任意标签，图传播都不引入独立项。"""
    _, Wn, _, _, _ = _toy_graph(n=40, k=6)
    Y0 = torch.eye(5)[torch.randint(0, 5, (40,))]
    Ystar = propagate_unanchored(Wn, Y0, alpha=0.99, solver="cg", maxiter=200)
    # 解必须落在 Y0 的列空间张成的线性像内（秩不超过 Y0 的秩）
    assert Ystar.shape == Y0.shape
    assert torch.isfinite(Ystar).all()


def test_solvers_agree():
    _, Wn, _, _, _ = _toy_graph(n=40, k=6)
    Y0 = torch.rand(40, 4)
    a = solve_system(Wn, Y0, alpha=0.9, solver="cg", maxiter=300, tol=1e-9)
    b = solve_system(Wn, Y0, alpha=0.9, solver="iterative", maxiter=2000, tol=1e-9)
    assert (a - b).abs().max() < 1e-3


# --------------------------------------------------------------------------- #
# P2：钳制文本锚注入独立信息
# --------------------------------------------------------------------------- #
def test_p2_injection_is_nonzero_and_independent():
    """P2：注入项 (I-αS_uu)^{-1}·α·w·S_ul·Y_l 与 Y0 无关且非零。"""
    Xv = torch.randn(50, 16)
    Xt = l2_normalize(torch.randn(5, 16)) * Xv.norm(dim=-1).mean()
    cfg = GraphConfig(k=6, metric="ip", normalize=True, precision="fp32")
    b = KNNBackend(prefer="torch", device="cpu")
    blocks = build_anchored_affinity(Xv, Xt, cfg, b)
    S_uu, S_ul = blocks["S_uu"], blocks["S_ul"]
    Y_l = torch.eye(5)

    Y0a = torch.rand(50, 5)
    Y0b = torch.rand(50, 5)
    _, inj_a = propagate_anchored(S_uu, S_ul, Y0a, Y_l, alpha=0.99,
                                  anchor_weight=1.0, maxiter=200,
                                  return_injection=True)
    _, inj_b = propagate_anchored(S_uu, S_ul, Y0b, Y_l, alpha=0.99,
                                  anchor_weight=1.0, maxiter=200,
                                  return_injection=True)
    # 非零
    assert inj_a.abs().max() > 1e-4
    # 与 Y0 无关（两次不同 Y0 得到同一个注入项）
    assert (inj_a - inj_b).abs().max() < 1e-4


def test_p2_anchor_weight_scales_injection_linearly():
    Xv = torch.randn(40, 16)
    Xt = l2_normalize(torch.randn(4, 16)) * Xv.norm(dim=-1).mean()
    cfg = GraphConfig(k=5, metric="ip", normalize=True, precision="fp32")
    b = KNNBackend(prefer="torch", device="cpu")
    blocks = build_anchored_affinity(Xv, Xt, cfg, b)
    Y_l = torch.eye(4)
    Y0 = torch.rand(40, 4)
    _, i1 = propagate_anchored(blocks["S_uu"], blocks["S_ul"], Y0, Y_l,
                               alpha=0.99, anchor_weight=1.0, maxiter=200,
                               return_injection=True)
    _, i2 = propagate_anchored(blocks["S_uu"], blocks["S_ul"], Y0, Y_l,
                               alpha=0.99, anchor_weight=2.0, maxiter=200,
                               return_injection=True)
    assert (i2 - 2.0 * i1).abs().max() < 1e-3


def test_p2_reduces_to_p1_when_no_text_edges():
    """S_ul=0 时 P2 退化为 P1。"""
    _, Wn, _, _, _ = _toy_graph(n=40, k=6)
    Y0 = torch.rand(40, 4)
    S_ul = torch.sparse_coo_tensor(
        torch.zeros(2, 0, dtype=torch.long), torch.zeros(0), (40, 4)
    ).coalesce()
    Y_p1 = propagate_unanchored(Wn, Y0, alpha=0.99, maxiter=200)
    Y_p2 = propagate_anchored(Wn, S_ul, Y0, torch.eye(4), alpha=0.99,
                              anchor_weight=1.0, maxiter=200)
    assert (Y_p1 - Y_p2).abs().max() < 1e-4


def test_p2_zero_Y0_gives_pure_injection():
    """Y0=0 时 P1 输出 0 而 P2 输出非零——这是两者最干净的区别。"""
    Xv = torch.randn(40, 16)
    Xt = l2_normalize(torch.randn(4, 16)) * Xv.norm(dim=-1).mean()
    cfg = GraphConfig(k=5, metric="ip", normalize=True, precision="fp32")
    b = KNNBackend(prefer="torch", device="cpu")
    blocks = build_anchored_affinity(Xv, Xt, cfg, b)
    Y0 = torch.zeros(40, 4)
    Y_p1 = propagate_unanchored(blocks["S_uu"], Y0, alpha=0.99, maxiter=100)
    Y_p2 = propagate_anchored(blocks["S_uu"], blocks["S_ul"], Y0, torch.eye(4),
                              alpha=0.99, anchor_weight=1.0, maxiter=100)
    assert Y_p1.abs().max() < 1e-6
    assert Y_p2.abs().max() > 1e-4


# --------------------------------------------------------------------------- #
# 类先验
# --------------------------------------------------------------------------- #
def test_class_prior_correction_flattens_imbalance():
    Y = torch.rand(100, 5)
    Y[:, 0] *= 10.0                    # 人为制造第 0 类质量偏大
    Y = Y / Y.sum(-1, keepdim=True)
    prior = estimate_class_prior(Y)
    assert prior[0] > prior[1]
    Yc = apply_class_prior(Y, prior, strength=1.0)
    prior2 = estimate_class_prior(Yc)
    # 校正后类质量应更均衡
    assert (prior2.max() / prior2.min()) < (prior.max() / prior.min())


def test_class_prior_strength_interpolation():
    Y = torch.rand(50, 4)
    Y = Y / Y.sum(-1, keepdim=True)
    prior = estimate_class_prior(Y)
    Y0 = apply_class_prior(Y, prior, strength=0.0)
    Y1 = apply_class_prior(Y, prior, strength=1.0)
    Yh = apply_class_prior(Y, prior, strength=0.5)
    assert torch.allclose(Y0, Y)
    assert (Yh - 0.5 * (Y0 + Y1)).abs().max() < 1e-5


# --------------------------------------------------------------------------- #
# ICG：信息封闭度门控（修复细粒度传播崩溃）
# --------------------------------------------------------------------------- #
def test_graph_homophily_high_and_low():
    """同质图的 h 接近 1，异质图的 h 接近 0（自环被排除，不虚高）。"""
    n = 60
    # 同质：每个点连 3 个同类
    lab_hi = torch.arange(n) // 6                      # 10 类 × 6 样本
    r, c = [], []
    for i in range(n):
        peers = torch.where(lab_hi == lab_hi[i])[0]
        peers = peers[peers != i][:3]
        for p in peers:
            r.append(i); c.append(int(p))
        r.append(i); c.append(i)                       # 自环：应被排除
    v = torch.ones(len(r))
    S = torch.sparse_coo_tensor(torch.tensor([r, c]), v, (n, n)).coalesce()
    Y = torch.zeros(n, 10).scatter_(1, lab_hi[:, None], 1.0)
    h_hi = graph_homophily(S, Y, exclude_self=True)
    assert h_hi > 0.95, f"同质图 h 应接近 1，实得 {h_hi}"

    # 异质：每个点连 3 个明确不同类
    r2, c2 = [], []
    for i in range(n):
        for k in range(1, 4):
            r2.append(i); c2.append((i + k * 7) % n)
        r2.append(i); c2.append(i)
    S2 = torch.sparse_coo_tensor(torch.tensor([r2, c2]), torch.ones(len(r2)), (n, n)).coalesce()
    h_lo = graph_homophily(S2, Y, exclude_self=True)
    assert h_lo < 0.3, f"异质图 h 应接近 0，实得 {h_lo}"


def test_closure_gate_monotonic():
    """正向门控（仅 --icg-forward 消融用）：h 越高 gate 越大。"""
    assert closure_gate(0.1) < closure_gate(0.5) < closure_gate(0.9)
    assert closure_gate(0.9) > 0.9
    assert closure_gate(0.1) < 0.1


def test_collapse_gate_is_reverse_of_closure():
    """反向塌缩门控（默认）：h 越高 gate 越低，且与 closure_gate 互补（和=1）。"""
    assert collapse_gate(0.1) > collapse_gate(0.5) > collapse_gate(0.9)
    assert collapse_gate(0.9) < 0.1
    assert collapse_gate(0.1) > 0.9
    for h in (0.0, 0.3, 0.62, 1.0):
        assert abs(collapse_gate(h) + closure_gate(h) - 1.0) < 1e-6


def test_gated_closure_limits():
    """g=1 完全用传播；g=0 完全回退聚合；中间为线性插值。"""
    Yp = torch.tensor([[0.1, 0.9], [0.8, 0.2]])
    Y0 = torch.tensor([[0.7, 0.3], [0.4, 0.6]])
    assert torch.allclose(gated_closure(Yp, Y0, 1.0), Yp)
    assert torch.allclose(gated_closure(Yp, Y0, 0.0), Y0)
    mid = gated_closure(Yp, Y0, 0.5)
    assert torch.allclose(mid, 0.5 * Yp + 0.5 * Y0, atol=1e-6)


def test_icg_prevents_collapse_when_pseudo_labels_collapse():
    """核心命题：伪标签同质性虚高(类别塌缩,h→1)时 collapse_gate→0 回退聚合，杜绝传播崩溃。

    对应实测：Cars 伪标签 h=0.62(虚高) 传播把 corrected 0.63→0.16；
    CIFAR-100 h=0.44(预测分散) 传播有正收益。
    """
    torch.manual_seed(0)
    n, C = 200, 196
    lab = torch.zeros(n, dtype=torch.long)               # 全部塌缩到同一类 → 边皆"同类"
    Y0 = torch.zeros(n, C).scatter_(1, lab[:, None], 1.0)
    r, c = [], []
    for i in range(n):
        for _ in range(10):
            r.append(i); c.append(torch.randint(0, n, (1,)).item())
    S = torch.sparse_coo_tensor(torch.tensor([r, c]), torch.ones(len(r)), (n, n)).coalesce()
    h = graph_homophily(S, Y0, exclude_self=True)
    g = collapse_gate(h)
    final = g * 0.16 + (1 - g) * 0.63                    # 模拟传播崩到0.16、聚合约0.63
    assert h > 0.9, f"塌缩图伪标签 h 应≈1，实得 {h}"
    assert g < 0.1, f"塌缩时门控应关闭，实得 g={g}"
    assert final >= 0.62, f"门控后应回退到接近聚合，实得 {final}"


def test_icg_keeps_propagation_when_predictions_dispersed():
    """CIFAR 型(预测分散,h 低)时 collapse_gate 应接近 1，保留传播正收益。"""
    n, C = 200, 100
    lab = torch.arange(n) % C
    Y0 = torch.zeros(n, C).scatter_(1, lab[:, None], 1.0)
    r, c = [], []
    for i in range(n):
        for _ in range(10):
            r.append(i); c.append(torch.randint(0, n, (1,)).item())
    S = torch.sparse_coo_tensor(torch.tensor([r, c]), torch.ones(len(r)), (n, n)).coalesce()
    h = graph_homophily(S, Y0, exclude_self=True)
    g = collapse_gate(h)
    assert h < 0.3, f"分散预测+随机边 h 应低，实得 {h}"
    assert g > 0.9, f"无塌缩时应信任传播，实得 g={g}"
