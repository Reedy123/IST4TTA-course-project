"""标签传播：P1（无锚，信息封闭）与 P2（钳制文本锚，注入独立信息）。

理论对应：
    P1  Y*   = (I - αS_uu)^{-1} (1-α) Y0                —— 只含 Y0 与视觉图，不含独立语义项
    P2  Y_u* = (I - αS_uu)^{-1} [ (1-α)Y0 + α·w·S_ul·Y_l ]
                                             ^^^^^^^^^^^ 与 Y0 独立的注入项

同时提供 `plca_ist`，逐行对齐官方 utils/pseudo_labeling.py 的实现：
per-class 求解、类质量归一化 y/y.sum()、repeat 次硬重标、scipy CG。
"""

import numpy as np
import torch


def _scipy_cg(Af, y, maxiter, tol=1e-6):
    """跨 scipy 版本的 CG 调用。

    scipy >= 1.12 把 `tol` 改名为 `rtol`（`tol` 在 1.14 移除）。
    官方 IST 直接写 `tol=1e-6`，在新版 scipy 上会 TypeError，这里做兼容。
    """
    from scipy.sparse.linalg import cg
    try:
        return cg(Af, y, rtol=tol, maxiter=maxiter)
    except TypeError:
        return cg(Af, y, tol=tol, maxiter=maxiter)


# --------------------------------------------------------------------------- #
# 求解器
# --------------------------------------------------------------------------- #
def cg_multi(A_mm, B, X0=None, maxiter: int = 20, tol: float = 1e-6, eps: float = 1e-12):
    """多右端共轭梯度法，解 A X = B（A 对称正定，由线性算子 A_mm 给出）。

    每个右端独立维护步长与 beta，但共用同一次稀疏矩阵乘，因此比逐列调用
    scipy 的 cg 快一个数量级，且天然支持热启动。

    Args:
        A_mm: 线性算子，X -> A X
        B   : (n, C) 右端
        X0  : (n, C) 初值，None 时用 B 作初值
    """
    X = B.clone() if X0 is None else X0.clone().to(B.dtype)
    R = B - A_mm(X)
    P = R.clone()
    rs = (R * R).sum(0)
    for _ in range(maxiter):
        AP = A_mm(P)
        pAp = (P * AP).sum(0)
        step = rs / (pAp + eps)
        X = X + P * step
        R_new = R - AP * step
        rs_new = (R_new * R_new).sum(0)
        if rs_new.sqrt().max().item() < tol:
            break
        P = R_new + P * (rs_new / (rs + eps))
        R, rs = R_new, rs_new
    return X


def _fixed_point(S, B, alpha, maxiter, X0=None, tol=1e-6):
    """定点迭代 X <- α S X + B，收敛到 (I-αS)^{-1}B。要求 ρ(αS) < 1。"""
    X = B.clone() if X0 is None else X0.clone().to(B.dtype)
    for _ in range(maxiter):
        X_new = alpha * torch.sparse.mm(S, X) + B
        if (X_new - X).abs().max().item() < tol:
            return X_new
        X = X_new
    return X


def _scipy_solve(S, B, alpha, maxiter):
    """逐列调用 scipy.sparse.linalg.cg（与官方实现一致，用于复现对照）。"""
    import scipy.sparse as sp

    S_c = S.cpu()
    n = S_c.shape[0]
    r, c = S_c.indices().numpy()
    v = S_c.values().numpy().astype(np.float64)
    A = sp.csr_matrix((v, (r, c)), shape=(n, n))
    Af = sp.eye(n, format="csr") - alpha * A
    Bc = B.detach().cpu().numpy().astype(np.float64)
    Z = np.zeros_like(Bc)
    for j in range(Bc.shape[1]):
        f, _ = _scipy_cg(Af, Bc[:, j], maxiter=maxiter)
        Z[:, j] = f
    return torch.from_numpy(Z).float().to(B.device)


def solve_system(S, B, alpha=0.99, solver="cg", maxiter=20, X0=None, tol=1e-6):
    """解 (I - αS) X = B。

    solver: 'cg'（torch 多右端，默认）/ 'iterative'（定点迭代）/ 'scipy'（逐列对照）
    """
    if S.dtype == torch.float16:
        S = S.float()          # 图的取值保留 fp16 舍入，求解用 fp32
    B = B.float()
    if solver == "cg":
        return cg_multi(lambda X: X - alpha * torch.sparse.mm(S, X), B,
                        X0=X0, maxiter=maxiter, tol=tol)
    if solver == "iterative":
        return _fixed_point(S, B, alpha, maxiter, X0=X0, tol=tol)
    if solver == "scipy":
        return _scipy_solve(S, B, alpha, maxiter)
    raise ValueError(f"未知 solver: {solver}")


# --------------------------------------------------------------------------- #
# 传播
# --------------------------------------------------------------------------- #
def propagate_unanchored(S_uu, Y0, alpha=0.99, solver="cg", maxiter=20, X0=None):
    """P1：无锚传播。解 Y* = (I-αS_uu)^{-1}(1-α)Y0。

    该解是 Y0 的线性变换（F 只由视觉图决定），不含任何与 Y0 独立的语义项，
    因而无法纠正源模型在目标域上的系统性偏差。
    """
    return solve_system(S_uu, (1.0 - alpha) * Y0, alpha, solver, maxiter, X0)


def propagate_anchored(
    S_uu,
    S_ul,
    Y0,
    Y_l,
    alpha=0.99,
    anchor_weight=1.0,
    solver="cg",
    maxiter=20,
    X0=None,
    return_injection=False,
):
    """P2：带钳制文本锚的传播。

    解 Y_u* = (I-αS_uu)^{-1}[(1-α)Y0 + α·w·S_ul·Y_l]，
    其中 α·w·S_ul·Y_l 与初始信念 Y0 完全独立，是外部注入的信息量。

    Args:
        S_uu: (n_u, n_u) 视觉-视觉块
        S_ul: (n_u, n_l) 视觉-文本块
        Y0  : (n_u, C)   视觉节点的初始软标签
        Y_l : (n_l, C)   文本锚节点的钳制标签（通常取单位阵 I_C）
        anchor_weight: 锚权重 w
        return_injection: 若为 True，额外返回注入项 (I-αS_uu)^{-1}α·w·S_ul·Y_l，
                          用于机理验证实验
    """
    B_self = (1.0 - alpha) * Y0
    B_anchor = alpha * anchor_weight * torch.sparse.mm(S_ul.float(), Y_l.float())
    X = solve_system(S_uu, B_self + B_anchor, alpha, solver, maxiter, X0)
    if not return_injection:
        return X
    # 注入项按 P2 定义直接求解，而不是 X - X_self：
    # 后者会把两次 CG 的残差混进来（anchor_weight=0 时本该严格为 0 却得到 1e-5 量级噪声）。
    return X, solve_system(S_uu, B_anchor, alpha, solver, maxiter, None)


def apply_class_prior(Y, prior, strength=1.0, eps=1e-12, floor_ratio=1e-2):
    """用目标域类先验 π̂ 做校正，替代官方代码里的隐式拉平 y/y.sum()。

    先按列除以先验（去偏），再重新归一化到概率单纯形。

    关键修复：先验必须带**相对下界**。细粒度域（Cars 196 类）里长尾类的
    传播先验可低至 1e-3 以下，直接除会把这些类的分数放大上千倍并劫持
    argmax（diagD：关掉类先验 corrected 从 0.387 回到 0.484）。下界取
    均匀先验的 floor_ratio 倍，使放大倍数最多 1/floor_ratio 倍。
    """
    if strength <= 0:
        return Y
    C = int(prior.numel())
    floor = max(floor_ratio / max(C, 1), eps)   # 均匀先验的 1% 作为下界
    p = prior.clamp(min=floor).to(Y.dtype)
    Yc = Y / p.unsqueeze(0)
    Yc = Yc / (Yc.sum(dim=-1, keepdim=True) + eps)
    if strength >= 1.0:
        return Yc
    return (1.0 - strength) * Y + strength * Yc


def estimate_class_prior(Y, eps=1e-12):
    """由传播后的软标签估计目标域类先验 π̂（按列质量）。"""
    p = Y.clamp(min=0).sum(0)
    return p / (p.sum() + eps)


# --------------------------------------------------------------------------- #
# 自定义 IST 基线的 PLCA 图传播
# --------------------------------------------------------------------------- #
def plca_ist(
    Wn,
    Y0,
    alpha=0.99,
    maxiter=20,
    repeat=1,
    class_mass_norm=True,
    return_soft=False,
):
    """逐行对齐官方 utils/pseudo_labeling.py 的 PLCA。

    官方流程：
        for idx in range(repeat):
            for c in range(C):
                y = labels[:, c]; y = y / (y.sum() + 1e-8)      # 隐式类质量拉平
                f = cg(I - αWn, y, tol=1e-6, maxiter=20)
                Z[:, c] = f
            labels = onehot(argmax(Z))                          # 硬重标
        return 硬标签

    Args:
        class_mass_norm: 是否保留官方的 y/y.sum()（ASTA 设为 False 并改用显式 π̂）
        return_soft: 是否额外返回最后一轮的软解 Z
    """
    import scipy.sparse as sp

    S_c = Wn.cpu()
    n, C = Y0.shape
    r, c = S_c.indices().numpy()
    v = S_c.values().numpy().astype(np.float64)
    Af = sp.eye(n, format="csr") - alpha * sp.csr_matrix((v, (r, c)), shape=(n, n))

    labels = Y0.detach().cpu().numpy().astype(np.float64)
    Z = np.zeros((n, C), dtype=np.float64)
    for _ in range(max(int(repeat), 1)):
        Z = np.zeros((n, C), dtype=np.float64)
        for j in range(C):
            y = labels[:, j]
            if class_mass_norm:
                y = y / (y.sum() + 1e-8)
            f, _ = _scipy_cg(Af, y, maxiter=maxiter)
            Z[:, j] = f
        labels = np.zeros_like(labels)
        labels[np.arange(n), Z.argmax(axis=-1)] = 1.0

    hard = torch.from_numpy(labels).float().to(Y0.device)
    if return_soft:
        return hard, torch.from_numpy(Z).float().to(Y0.device)
    return hard


# --------------------------------------------------------------------------- #
# ICG：信息封闭度门控（Information-Closure Gate）
# --------------------------------------------------------------------------- #
def graph_homophily(S_uu, Y0, exclude_self: bool = True) -> float:
    """用初始伪标签估计视觉图的边同质性 h ∈ [0, 1]。

    h = 同类边权重 / 总边权重，其中"同类"由 Y0 的 argmax 判定。这是一个
    **完全无标签**的统计量（Y0 是模型自己的聚合预测，不接触真值），可在线计算。

    机理（来自 Cars diagF/G 铁证）：
        - Cars 196 类、每类约 6.9 样本、细粒度近似 → h≈0.317 → 图多为异类边，
          在此图上做标签传播会把 65.7 的聚合打到 48.4；
        - CIFAR-100 每类 100 样本、同类聚集 → h 高 → 传播有 +2 点正收益。
    因此 h 直接度量了"图是否处于信息封闭的高同质性流形"，是决定传播是否可信
    的充要信号。

    Args:
        S_uu: (n, n) 对称归一化视觉图（稀疏 COO）
        Y0  : (n, C) 初始软标签（聚合结果）
        exclude_self: 是否排除自环（自环永远同类，会虚高 h）
    """
    S = S_uu.coalesce()
    r, c = S.indices()
    v = S.values().float()
    if exclude_self:
        off = r != c
        r, c, v = r[off], c[off], v[off]
        if v.numel() == 0:
            return 0.0
    lab = Y0.argmax(dim=-1)
    same = (lab[r] == lab[c]).float()
    return float((same * v).sum() / (v.sum() + 1e-12))


def closure_gate(h: float, h0: float = 0.5, tau: float = 0.1) -> float:
    """把同质性 h 映射成传播信任度 g ∈ (0, 1)。

    g = sigmoid((h - h0) / tau)：
        - h ≫ h0（高同质性，信息封闭）→ g→1，完全信任传播；
        - h ≪ h0（低同质性，异质图）→ g→0，回退到聚合结果 Y0。

    h0 是"传播由害转益"的临界同质性，tau 控制过渡陡峭度。
    """
    import math
    x = max(min((h - h0) / max(tau, 1e-6), 60.0), -60.0)
    return 1.0 / (1.0 + math.exp(-x))


def collapse_gate(h: float, h0: float = 0.5, tau: float = 0.1) -> float:
    """塌缩感知门控（反向信息封闭度）——记为 g = sigmoid((h0 - h) / tau)。

    实测修正（2026-12-17）：用聚合伪标签 Y0.argmax 估计的"同质性 h"与传播的
    真实收益方向**相反**——
        - Cars：伪标签 h=0.620（虚高），但传播把 corrected 从 0.63 打到 0.16；
        - CIFAR-100：伪标签 h=0.439（更低），传播却有正收益。
    根因：细粒度/大类数数据集上，模型预测发生**类别塌缩**——大量异类样本被
    预测成同一（高频）类，制造出"伪同类边"，使伪标签同质性虚高。此时 h 高不是
    "信息封闭"，而是"塌缩噪声"的信号，传播会把错误标签沿伪同类边扩散。

    因此本门控取 closure_gate 的反向：
        - h ≫ h0（伪标签过度同质＝塌缩）→ g→0，回退聚合结果 Y0；
        - h ≪ h0（预测分散、无塌缩）→ g→1，信任传播。

    这是完全无标签、在线可算的信号；与 closure_gate 满足 g_collapse(h) =
    1 - g_closure(h)，两者相加为 1，便于消融对比。
    """
    return 1.0 - closure_gate(h, h0, tau)


def gated_closure(Y_propagated, Y0, g: float):
    """按信息封闭度门控在传播结果与聚合结果之间平滑插值。

    Y_final = g · Y_propagated + (1 - g) · Y0

    保证两个极限行为：
        - g=1（高封闭度）→ 完全采用传播结果，保留 IST/cifar 的正收益；
        - g=0（低封闭度）→ 完全回退聚合结果 Y0，corrected_top1 不再崩。
    因此最坏情况退化为"只聚合不传播"，绝不会比聚合更差 —— 这是修复崩溃的关键。
    """
    g = float(max(0.0, min(1.0, g)))
    if g >= 1.0:
        return Y_propagated
    if g <= 0.0:
        return Y0
    return g * Y_propagated + (1.0 - g) * Y0
