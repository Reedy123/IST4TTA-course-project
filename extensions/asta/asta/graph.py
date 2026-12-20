"""构图：KNN 图、亲和权重、对称归一化。

两条路径共用同一套后处理（对称化 + 对称归一化），只在「相似度度量」上不同，
这样消融实验才能把差异归因到度量本身。

    IST 复现路径 : normalize=False, metric='l2', mutual=False, csls=False
    ASTA 路径    : normalize=True,  metric='ip', mutual=True,  csls=True

官方实现（utils/pseudo_labeling.py）中有两处论文未披露的细节，这里显式参数化：
    1. relation 之后有一个 `** gamma`（默认 3）的幂次锐化
    2. 亲和矩阵 / 标签 / 传播结果全部使用 float16
"""

from dataclasses import dataclass

import torch

from .backends import KNNBackend, l2_normalize


@dataclass
class GraphConfig:
    """构图配置。"""

    k: int = 50                 # 近邻数（官方 online_clip.py 传 K=50）
    metric: str = "l2"          # 'l2'（IST 官方）或 'ip'（cosine）
    gamma: float = 3.0          # 亲和幂次锐化（官方未披露，默认 3）
    normalize: bool = False     # 建图前是否 L2 归一化特征
    mutual: bool = False        # 是否只保留互近邻边
    keep_top1: bool = True      # 互近邻过滤后是否保住每个点的最近邻（防孤立）
    csls: bool = False          # 是否用 CSLS 校正 hubness（要求 normalize=True）
    self_loop: float = 1.0      # 自环权重（官方 relation[:, 0] = 1.0）
    precision: str = "fp32"     # 'fp16'（官方）或 'fp32'
    time_decay_tau: float | None = None   # 时效衰减时间常数（None 表示关闭）

    def __post_init__(self) -> None:
        if self.csls and not self.normalize:
            raise ValueError("csls=True 需要 normalize=True（CSLS 定义在 cosine 上）")
        if self.metric not in ("l2", "ip"):
            raise ValueError(f"metric 必须是 'l2' 或 'ip'，收到 {self.metric}")


def _knn_edges(
    X: torch.Tensor,
    cfg: GraphConfig,
    backend: KNNBackend,
    ages: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """返回 (src, dst, val) 三元组，已显式追加自环。

    关系权重定义：
        metric='l2' : rel = 1 - D / D_max          （官方实现）
        metric='ip' : rel = (1 + cos) / 2          （官方 mode='ip' 实现）
        叠加 csls   : 先把 cos 换成 2cos - r_i - r_j，再 min-max 映射回 [-1, 1]
    """
    n = X.shape[0]
    kk = min(cfg.k + 2, n)
    use_ip = cfg.metric == "ip" or cfg.csls

    Xs = l2_normalize(X) if cfg.normalize else X
    D, I = backend.search(Xs, kk, metric="ip" if use_ip else "l2")

    if not use_ip:
        rel = 1.0 - D / (D.max(dim=-1, keepdim=True)[0] + 1e-8)
    else:
        s = D
        if cfg.csls:
            # r_i = 节点 i 与其邻域的平均相似度；r_j 取邻居自身的值
            rq = s.mean(dim=-1)                 # (n,)
            rn = rq[I]                          # (n, kk)
            s = 2.0 * s - rq.unsqueeze(1) - rn
            lo, hi = s.min(), s.max()
            s = (s - lo) / (hi - lo + 1e-8) * 2.0 - 1.0
        rel = ((1.0 + s) / 2.0).clamp(0.0, 1.0)

    ar = torch.arange(n, device=I.device)
    self_mask = I == ar.unsqueeze(1)
    rel = rel.masked_fill(self_mask, 0.0)       # 先清掉自环，后面显式加

    if cfg.gamma != 1.0:
        rel = rel ** cfg.gamma

    if cfg.mutual:
        src = ar.unsqueeze(1).expand(-1, kk).reshape(-1)
        dst = I.reshape(-1)
        keep = torch.isin(src * n + dst, dst * n + src).reshape(n, kk)
        if cfg.keep_top1:
            # 保住每个节点最近的非自身邻居，避免互近邻过滤产生孤立点
            first = torch.argmax((~self_mask).float(), dim=1)
            top1 = torch.zeros_like(keep)
            top1[ar, first] = True
            keep = keep | top1
        rel = rel * keep.to(rel.dtype)

    if ages is not None and cfg.time_decay_tau:
        dt = (ages.unsqueeze(1) - ages[I]).clamp(min=0).float()
        rel = rel * torch.exp(-dt / float(cfg.time_decay_tau))

    src = ar.unsqueeze(1).expand(-1, kk).reshape(-1)
    dst = I.reshape(-1)
    val = rel.reshape(-1)
    nz = val > 0
    src, dst, val = src[nz], dst[nz], val[nz]

    src = torch.cat([src, ar])
    dst = torch.cat([dst, ar])
    val = torch.cat([val, torch.full((n,), cfg.self_loop, device=val.device, dtype=val.dtype)])
    return src, dst, val


def _sym_normalize(src, dst, val, n: int) -> tuple[torch.Tensor, torch.Tensor]:
    """构造对称邻接 W = A + A^T，并返回对称归一化后的 Wn = D^{-1/2} W D^{-1/2}。

    注意：稀疏 COO 的 `A + A^T` 不支持 half 类型（`cadd_sparse` 未实现），
    因此 fp16 语义通过「先在 fp32 下完成运算，再把取值舍入到 half」实现，
    数值效果与全 fp16 存储一致（都会损失同样的有效位），但不会撞上算子缺失。
    """
    if val.dtype == torch.float16:
        val = val.float().half().float()

    A = torch.sparse_coo_tensor(torch.stack([src, dst]), val, (n, n)).coalesce()
    W = (A + A.t()).coalesce()
    deg = torch.sparse.sum(W, dim=1).to_dense().reshape(-1)
    dis = 1.0 / (torch.sqrt(deg) + 1e-8)
    r, c = W.indices()
    Wn = torch.sparse_coo_tensor(
        torch.stack([r, c]), W.values() * dis[r] * dis[c], (n, n)
    ).coalesce()
    return Wn, W


def build_affinity(
    X: torch.Tensor,
    cfg: GraphConfig,
    backend: KNNBackend,
    ages: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """对目标域特征建图。

    Returns:
        Wn: 对称归一化邻接（稀疏 COO），即 IST 中的 S
        W : 未归一化的对称邻接
    """
    src, dst, val = _knn_edges(X, cfg, backend, ages)
    if cfg.precision == "fp16":
        val = val.half()
    n = X.shape[0]
    return _sym_normalize(src, dst, val, n)


def build_anchored_affinity(
    Xv: torch.Tensor,
    Xt: torch.Tensor,
    cfg: GraphConfig,
    backend: KNNBackend,
    ages: torch.Tensor | None = None,
    anchor_topk: int = 0,
    anchor_gain: float = 1.0,
) -> dict:
    """构建「视觉节点 + 文本锚节点」的异质图并分块。

    节点顺序为 [视觉(0..n_u-1); 文本(n_u..n_u+n_l-1)]。
    文本节点之间的边会被清零（它们的标签被钳制，互传没有意义）。

    Args:
        anchor_topk: >0 时启用**显式锚连边**（推荐）。视觉-视觉边仍由 cfg 构图，
            视觉-文本边不参与统一 top-k 竞争，而是每个视觉节点按 cosine
            独立连接到相似度最高的 anchor_topk 个文本锚。
            动机：真实 CLIP 图像-文本余弦(0.2~0.3)远小于图像-图像(0.5~0.9)，
            把锚混进统一 top-k 时锚永远挤不进视觉节点邻域 -> S_ul=0，M1 完全失效
            （细粒度 Cars 196 类上必然发生）。=0 时保留旧混合构图（向后兼容）。
        anchor_gain: 显式锚边权重的整体缩放，用于平衡锚注入强度。

    Returns:
        dict，含 S_uu (n_u×n_u)、S_ul (n_u×n_l)、Wn_full、n_u、n_l
    """
    cfg_t = GraphConfig(**{**cfg.__dict__, "mutual": False, "keep_top1": True})
    n_u, n_l = Xv.shape[0], Xt.shape[0]

    if anchor_topk > 0:
        # ---- 显式锚连边：视觉图与锚边独立构图 ----
        # 视觉-视觉图（含自环、时间衰减），只覆盖视觉节点
        src, dst, val = _knn_edges(Xv, cfg_t, backend, ages)
        # 视觉-锚 cosine 相似度，每个视觉节点取 top-k 锚，绕过统一 top-k 竞争
        v = l2_normalize(Xv)
        t = l2_normalize(Xt)
        sim = v @ t.t()                                  # (n_u, n_l)
        ka = min(int(anchor_topk), n_l)
        topval, topidx = sim.topk(ka, dim=-1)
        rel_a = ((1.0 + topval) / 2.0).clamp(0.0, 1.0) ** cfg.gamma
        ar = torch.arange(n_u, device=Xv.device).unsqueeze(1).expand(-1, ka).reshape(-1)
        acol = (topidx + n_u).reshape(-1)
        aval = (rel_a.reshape(-1) * anchor_gain)
        if cfg.precision == "fp16":
            aval = aval.half()
        src = torch.cat([src, ar])
        dst = torch.cat([dst, acol])
        val = torch.cat([val, aval])
    else:
        # ---- 旧路径：视觉与锚混合构图（保留用于消融与兼容）----
        X = torch.cat([Xv, Xt], dim=0)
        if ages is not None:
            # 文本锚节点不随时间衰减，用 0 填充保持形状一致
            ages = torch.cat([ages, torch.zeros(n_l, device=ages.device, dtype=ages.dtype)])
        src, dst, val = _knn_edges(X, cfg_t, backend, ages)
        # 清掉文本-文本边
        keep = ~((src >= n_u) & (dst >= n_u))
        src, dst, val = src[keep], dst[keep], val[keep]
        if cfg.precision == "fp16":
            val = val.half()

    Wn, W = _sym_normalize(src, dst, val, n_u + n_l)

    r, c = Wn.indices()
    v = Wn.values()
    uu = (r < n_u) & (c < n_u)
    ul = (r < n_u) & (c >= n_u)
    S_uu = torch.sparse_coo_tensor(
        torch.stack([r[uu], c[uu]]), v[uu], (n_u, n_u)
    ).coalesce()
    S_ul = torch.sparse_coo_tensor(
        torch.stack([r[ul], c[ul] - n_u]), v[ul], (n_u, n_l)
    ).coalesce()

    return {
        "S_uu": S_uu,
        "S_ul": S_ul,
        "Wn": Wn,
        "W": W,
        "n_u": n_u,
        "n_l": n_l,
    }
