"""在线 TTA 主循环：zeroshot / simpaug / ist / asta 四种方法共用一套引擎。

流程（单遍在线，test-then-adapt）：

    for 每个 batch:
        1. 生成 m 个视图 → 前向得到 logits / 特征
        2. 用**更新前**的模型在原图视图上评测（在线 TTA 口径）
        3. 聚合视图得到初始伪标签（IST: NMS 极值 / ASTA: 极值校正软聚合）
        4. 写入记忆库
        5. 全库建图 + 传播，得到当前批的修正标签
        6. 计算损失 → 反向 → 优化器 → PMA

四种方法只是配置差异：

    zeroshot : 不聚合、不入库、不更新（纯 CLIP 零样本）
    simpaug  : 只做 SimpAug 极值聚合，不训练（论文 Ours(SimpAug) 档）
    ist      : 基于 CLIP 的自定义 IST 基线（FIFO 库 / L2 图 / NMS / 双向 CE / 固定 PMA）
    asta     : M1 语义锚定传播 + M2 极值校正软聚合 + M3 类先验感知软蒸馏
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import torch

from .aggregate import compute_class_bias, nms_select, soft_aggregate, view_reliability
from .backends import KNNBackend
from .graph import GraphConfig, build_affinity, build_anchored_affinity
from .losses import ist_criterion, kl_anchor, soft_ce
from .memory import AnchoredMemoryBank, MemoryBank
from .metrics import MetricTracker, ThroughputMeter
from .pma import PMA, drift_from_flip_rate
from .utils import AverageMeter, Logger, peak_memory_mb, reset_peak_memory


# --------------------------------------------------------------------------- #
# 配置
# --------------------------------------------------------------------------- #
@dataclass
class TTAConfig:
    """一次 TTA 运行的全部配置。"""

    method: str = "asta"                    # zeroshot | simpaug | ist | asta
    n_views: int = 8                        # 视图数（含原图），论文口径为 8
    batch_size: int = 64                    # 论文采用 64
    lr: float = 1e-5                        # ViT 1e-5 / RN 1e-6
    optimizer: str = "sgd"                  # 论文结论：vanilla SGD 最稳
    momentum: float = 0.0
    weight_decay: float = 0.0

    # 记忆库
    bank_size: int = 10000                  # 官方 10K
    bank_entries: str = "orig"              # orig: 只存原图 | all: 原图 + 全部视图（论文表述）
    plca_min_bank: int | None = None        # 库少于该值不做传播；None=IST 行为（等满库）

    # 图
    graph: GraphConfig = field(default_factory=GraphConfig)
    alpha: float = 0.99                     # 传播系数（官方 0.99）
    solver: str = "cg"
    maxiter: int = 20
    plca_repeat: int = 1                    # 官方 repeat 次硬重标

    # 伪标签
    trim: float = 0.25                      # M2 截尾比例
    # M2 去类级基线强度：默认 0（关闭）。
    # diagA 实测：细粒度 Cars 196 类长尾下，b_c 与聚合量纲耦合会把
    # 聚合 top1 从 0.657 打到 0.524；而 log 域稳健加权均值本身已是 M2 核心，
    # 去基线项是次要附加项，关闭后 CIFAR/Cars 均稳定。可用 --bias-strength 显式开启。
    bias_strength: float = 0.0
    aggregate_temp: float = 1.0
    use_soft_agg: bool = True               # M2 总开关：False 时退回 IST 的 NMS 硬聚合（消融用）
    use_view_weight: bool = True            # M2 视图可靠性加权
    use_plpd: bool = False                  # M2 是否乘 PLPD

    # 损失
    kl_weight: float = 0.0                  # 官方 π>0 时的 KL 锚定项权重
    label_smoothing: float = 0.0
    class_prior_strength: float = 1.0       # M1/M3 显式类先验校正强度

    # 锚
    anchor_weight: float = 1.0              # M1 锚权重 w
    anchor_adaptive: bool = True            # 由 P2 闭式自适应
    anchor_ratio: float = 0.5               # 注入项范数 / 自身项范数 的目标比例
    anchor_w_min: float = 0.05
    anchor_w_max: float = 5.0
    anchor_topk: int = 8                    # 显式锚连边：每视觉节点连的最近文本锚数
    anchor_gain: float = 1.0                # 显式锚边权缩放

    # PMA
    pi: float = 0.9                         # 官方默认 0.9
    pma_mode: str = "fixed"                 # fixed | adaptive | layerwise
    pma_pi_min: float = 0.0
    pma_pi_max: float = 0.99

    # 效率 / 显存
    micro_batch: int | None = None         # 内部微批大小；None=关闭。DataLoader batch_size 仍是有效 batch
    resolve_every: int = 1                  # 每 N 批重新传播一次（ASTA 用 >1）
    warm_start: bool = True                 # CG 热启动
    time_decay_tau: float | None = None     # 记忆库时间衰减常数
    bank_max_ent: float | None = None       # 高熵样本不入库

    # ICG：信息封闭度门控（修复 ASTA 传播在细粒度/大类数场景的崩溃）
    # 默认关闭以保持既有行为；开启后按图同质性 h 自适应决定信任传播还是回退聚合。
    icg: bool = False                       # 是否启用信息封闭度门控
    icg_reverse: bool = True                # True=塌缩反向(h高→gate低，默认)；False=旧正向
    icg_h0: float = 0.5                     # 塌缩临界同质性（反向时 h 超过此值判为塌缩）
    icg_tau: float = 0.1                    # sigmoid 过渡陡峭度
    icg_mode: str = "both"                  # homo | both：both 时额外记录注入质量诊断
    icg_inj_floor: float = 0.1              # 注入相对范数下限，仅诊断用

    # 复现开关
    pad_batch_to: int | None = None         # 官方 batch<32 强制补到 32
    fp16: bool = False
    diag_propagate: bool = False            # 额外算「仅自身项」「仅注入项」的解用于归因

    def __post_init__(self) -> None:
        if self.method not in ("zeroshot", "simpaug", "ist", "asta"):
            raise ValueError(f"未知 method: {self.method}")
        if self.micro_batch is not None and self.micro_batch < 1:
            raise ValueError("micro_batch 必须为正数或 None")
        if self.method == "ist" and self.plca_min_bank is None:
            self.plca_min_bank = self.bank_size      # 官方：库未满不做 PLCA
        if self.method == "asta" and self.plca_min_bank is None:
            self.plca_min_bank = 0
        if self.icg_mode not in ("homo", "both"):
            raise ValueError(f"未知 icg_mode: {self.icg_mode}")


def default_graph_config(method: str) -> GraphConfig:
    """按方法给出默认构图配置。"""
    if method == "ist":
        # 自定义 IST 配置：未归一化特征 + L2 + 无互近邻 + fp16
        return GraphConfig(k=50, metric="l2", gamma=3.0, normalize=False,
                           mutual=False, csls=False, precision="fp16")
    # ASTA：视觉图用稳健的 L2 配置（与 IST 同域）。
    # 关键修复：旧的 ip+normalize+csls 下，CSLS 把相似度映射后经 gamma=3 锐化，
    # 在真实 CLIP 特征（尤其细粒度 Cars 196 类）上非自环边权被压到 ~0.002，
    # 传播≈恒等/被少数噪声大边主导，把聚合 65.7 打到 48.4（diagG 证据：换 l2 图
    # 后无锚传播 self_only 从 0.484→0.586）。锚边改由显式连边提供，不再靠 csls。
    return GraphConfig(k=50, metric="l2", gamma=3.0, normalize=False,
                       mutual=False, csls=False, precision="fp32")


# --------------------------------------------------------------------------- #
# 训练器
# --------------------------------------------------------------------------- #
class TTATrainer:
    """在线 TTA 训练器。"""

    def __init__(self, model, cfg: TTAConfig, device="cuda", logger: Logger | None = None):
        self.model = model
        self.cfg = cfg
        self.device = torch.device(device)
        self.log = logger or Logger()
        self.n_class = model.n_class
        self.dim = model.dim

        self.backend = KNNBackend(device=str(self.device))
        self.log.info(f"kNN 后端: {self.backend.backend}")

        # 记忆库
        if cfg.method == "asta":
            self.bank = AnchoredMemoryBank(
                cfg.bank_size, self.dim, self.n_class, device=self.device,
                tau=cfg.time_decay_tau or 2000.0, max_ent=cfg.bank_max_ent,
            )
        else:
            self.bank = MemoryBank(cfg.bank_size, self.dim, self.n_class, device=self.device)

        # 优化器（官方：冻结文本编码器与所有归一化层，只更新图像编码器其余参数）
        self.params = self._collect_params()
        self.opt = None
        if self.params:
            if cfg.optimizer == "sgd":
                self.opt = torch.optim.SGD(self.params, lr=cfg.lr,
                                           momentum=cfg.momentum,
                                           weight_decay=cfg.weight_decay)
            elif cfg.optimizer == "adam":
                self.opt = torch.optim.Adam(self.params, lr=cfg.lr,
                                            weight_decay=cfg.weight_decay)
            else:
                raise ValueError(f"未知优化器 {cfg.optimizer}")
        elif cfg.method in ("ist", "asta"):
            raise RuntimeError(
                "没有可训练参数：请检查 CLIPWrapper 的 freeze_text 与 _collect_params 的过滤规则"
            )

        self.pma = None
        if cfg.method in ("ist", "asta") and cfg.pma_mode != "none":
            self.pma = PMA(model, pi=cfg.pi, mode=cfg.pma_mode,
                           pi_min=cfg.pma_pi_min, pi_max=cfg.pma_pi_max)

        self.tracker = MetricTracker(self.n_class, device=self.device)
        self.throughput = ThroughputMeter()
        self.loss_meter = AverageMeter()
        self.step_idx = 0
        self.class_bias = None
        self.bias_state = None
        self.last_solution = None          # CG 热启动用
        self.diag: list[dict] = []         # 机理实验用
        self.row_mismatch = 0              # 传播取行错位次数（应为 0）
        # 记录首次图传播和参数更新的批次，便于比较不同入队方式
        self._prop_steps: list[int] = []   # 实际执行图传播的批次 step
        self._update_steps: list[int] = [] # 实际执行梯度更新的批次 step
        self._first_prop_step: int | None = None
        self._first_update_step: int | None = None
        self._diag_self = None
        self._diag_inj = None
        self._graph_stats: list[dict] = []  # 图质量诊断（--diag-propagate 时记录）
        self._icg_history: list[dict] = []  # ICG 门控统计（--icg 时记录）
        self._icg_stats = None

    # ------------------------------------------------------------------ #
    def _collect_params(self):
        """收集可训练参数：排除文本编码器与所有归一化层。"""
        if self.cfg.method in ("zeroshot", "simpaug"):
            return []
        params, names = [], []
        for n, p in self.model.named_parameters():
            if not p.requires_grad:
                continue
            low = n.lower()
            # 只排除文本 Transformer。OpenAI CLIP 的视觉参数名是
            # `model.visual.transformer.resblocks...`，也含 "transformer"；
            # 若直接排除，视觉编码器完全无法适应，只剩 conv1/logit_scale
            # 被更新，反而破坏预训练视觉特征与文本头的匹配。
            if "transformer" in low and "visual" not in low:
                continue
            if "token_embedding" in low or "ln_final" in low:
                continue
            if "positional_embedding" in low or "text_projection" in low:
                continue
            # 冻结归一化层（论文：避免小批量统计漂移导致的模型破坏）
            if any(k in low for k in ("bn", "norm", "ln_")):
                continue
            params.append(p)
            names.append(n)
        self.trainable_names = names
        self.log.info(
            f"可训练参数: {sum(p.numel() for p in params):,} 个, "
            f"{len(params)} 个张量"
        )
        return params

    # ------------------------------------------------------------------ #
    def _forward_views(self, images: torch.Tensor, simp_aug, views=None):
        """生成视图并前向。返回 (logits (B,m,C), feats (B,m,d))。

        视图生成不需要梯度；但训练方法（ist / asta）的前向必须保留计算图，
        否则 `_update` 的 backward 会失败。zeroshot / simpaug 整体走 no_grad。
        `views` 可由微批路径预先生成，以保证伪标签前向和反向使用完全相同视图。
        """
        B = images.shape[0]
        with torch.no_grad():
            if views is None:
                views = simp_aug(images)                      # (B, m, 3, H, W)
        m = views.shape[1]
        flat = views.reshape(B * m, *views.shape[2:])
        if self.cfg.method in ("zeroshot", "simpaug"):
            with torch.no_grad():
                logits, feats = self.model(flat)
        else:
            logits, feats = self.model(flat)                  # (B*m, C), (B*m, d)
        return logits.view(B, m, -1), feats.view(B, m, -1)

    def _forward_views_no_grad(self, images: torch.Tensor, simp_aug):
        """预生成完整 batch 的视图，再分微批前向生成伪标签/特征。"""
        micro = self.cfg.micro_batch or images.shape[0]
        with torch.no_grad():
            views = simp_aug(images)                          # 随机视图只生成一次
            all_logits, all_feats = [], []
            for start in range(0, images.shape[0], micro):
                end = start + micro
                logits, feats = self._forward_views(
                    images[start:end], simp_aug, views=views[start:end]
                )
                all_logits.append(logits)
                all_feats.append(feats)
        return torch.cat(all_logits, dim=0), torch.cat(all_feats, dim=0), views

    # ------------------------------------------------------------------ #
    def _aggregate(self, logits, feats, view_feats_for_rel=None):
        """视图聚合得到初始伪标签 (B, C)。全程 no_grad：伪标签是目标，不是损失路径。"""
        cfg = self.cfg
        probs = torch.softmax(logits.detach(), dim=-1)         # (B, m, C)
        B, m, C = probs.shape
        out = []
        for i in range(B):
            if cfg.method == "asta" and cfg.use_soft_agg:
                w = None
                if cfg.use_view_weight:
                    w = view_reliability(
                        feats[i].detach(), feats[i, 0].detach(), probs[i],
                        graph_probs=None, use_plpd=cfg.use_plpd, plpd=None,
                    )
                out.append(soft_aggregate(
                    probs[i], view_weights=w, trim=cfg.trim,
                    class_bias=self.class_bias, bias_strength=cfg.bias_strength,
                    temperature=cfg.aggregate_temp,
                ))
            else:
                out.append(nms_select(probs[i]))
        return torch.stack(out, dim=0).detach()

    # ------------------------------------------------------------------ #
    def _correct(self, feats_orig, pseudo, step: int, feat_all=None, label_all=None):
        """全库建图 + 传播，返回当前批的修正标签。

        Args:
            feats_orig: (B, d) 当前批原图特征（已 detach）
            pseudo    : (B, C) 当前批初始伪标签
        """
        cfg = self.cfg
        if cfg.method not in ("ist", "asta"):
            return pseudo

        # 入库
        if cfg.bank_entries == "all" and feat_all is not None:
            self.bank.update(feat_all, label_all, step=step)
            n_cur = feat_all.shape[0]
        else:
            self.bank.update(feats_orig, pseudo, step=step)
            n_cur = feats_orig.shape[0]

        if len(self.bank) < max(cfg.plca_min_bank or 0, 2):
            return pseudo
        # 记录真正执行传播的批次（审计用）
        self._prop_steps.append(int(step))
        if self._first_prop_step is None:
            self._first_prop_step = int(step)
        if cfg.resolve_every > 1 and step % cfg.resolve_every != 0 and self.last_solution is not None:
            # 复用上一次的传播结果（按物理行重新对齐）
            rows = self.bank.last_indices(n_cur)
            if rows.numel() and int(rows.max()) < self.last_solution.shape[0]:
                return self.last_solution[rows]

        bank_feat, bank_label, bank_step, _ = self.bank.get()
        cur_rows = self.bank.last_indices(n_cur)
        n = bank_feat.shape[0]

        # ---- 行对齐自检：cur_rows 必须正好是当前批入队的特征 ----
        # 记忆库满库后物理顺序与写入顺序不一致，取错行会让传播结果张冠李戴，
        # 表现为 corrected_top1 无故暴跌。这里做一次显式校验并计数。
        # all 模式入队的是视图特征 (B*m, d)，orig 模式才是原图特征 (B, d)。
        check_feat = feat_all if (cfg.bank_entries == "all" and feat_all is not None) else feats_orig
        if cur_rows.numel() == check_feat.shape[0]:
            got = bank_feat[cur_rows]
            aligned = torch.allclose(got, check_feat.detach().float(), atol=1e-4)
            self.row_mismatch += 0 if aligned else 1
        else:
            self.row_mismatch += 1

        X0 = None
        if cfg.warm_start and self.last_solution is not None and \
                self.last_solution.shape[0] == n:
            X0 = self.last_solution

        ages = (step - bank_step).float() if cfg.time_decay_tau else None

        if cfg.method == "ist":
            Wn, _ = build_affinity(bank_feat, cfg.graph, self.backend, ages)
            from .propagate import plca_ist
            hard = plca_ist(Wn, bank_label, alpha=cfg.alpha, maxiter=cfg.maxiter,
                            repeat=cfg.plca_repeat, class_mass_norm=True,
                            return_soft=True)
            if isinstance(hard, tuple):
                hard, soft = hard
            else:
                soft = hard
            self.last_solution = soft
            return hard[cur_rows]

        # ---- ASTA：M1 语义锚定传播 ----
        # 图已改为 l2/unnorm（normalize=False），锚保持单位范数即可；
        # 显式锚连边绕过 top-k 竞争，保证 S_ul 非零（修 Cars 上 S_ul_nnz=0）。
        anchors = self.model.anchor_features(bank_feat, match_scale=not cfg.graph.normalize)
        blocks = build_anchored_affinity(
            bank_feat, anchors, cfg.graph, self.backend, ages,
            anchor_topk=cfg.anchor_topk, anchor_gain=cfg.anchor_gain,
        )
        S_uu, S_ul = blocks["S_uu"], blocks["S_ul"]
        Y_l = torch.eye(self.n_class, device=self.device)

        w = cfg.anchor_weight
        if cfg.anchor_adaptive:
            # P2 闭式：把注入项 α·w·S_ul·Y_l 的范数归一到自身项 (1-α)Y0 的 anchor_ratio 倍
            self_term = (1.0 - cfg.alpha) * bank_label
            inj_unit = cfg.alpha * torch.sparse.mm(S_ul.float(), Y_l.float())
            n_self = self_term.norm().item() + 1e-12
            n_inj = inj_unit.norm().item() + 1e-12
            w = float(min(max(cfg.anchor_ratio * n_self / n_inj,
                              cfg.anchor_w_min), cfg.anchor_w_max))

        from .propagate import (apply_class_prior, estimate_class_prior,
                                propagate_anchored)
        Y_star, injection = propagate_anchored(
            S_uu, S_ul, bank_label, Y_l, alpha=cfg.alpha, anchor_weight=w,
            solver=cfg.solver, maxiter=cfg.maxiter, X0=X0, return_injection=True,
        )
        # 诊断：分别记录「只有自身项」与「只有注入项」的解，
        # 用于判断 corrected 掉点到底来自图平滑还是来自锚注入。
        self._diag_self = None
        self._diag_inj = None
        if cfg.diag_propagate:
            from .propagate import propagate_unanchored
            self._diag_self = propagate_unanchored(
                S_uu, bank_label, alpha=cfg.alpha, solver=cfg.solver,
                maxiter=cfg.maxiter, X0=None,
            )[cur_rows]
            self._diag_inj = injection[cur_rows]

        # 诊断：一次运行内对比多种传播变体，定位「无锚传播掉点」到底来自哪里。
        # 变体：(a) IST 图配置(l2/unnorm/fp16) + 当前软Y0
        #       (b) 当前图 + one-hot 硬Y0（IST 用硬标签）
        #       (c) 当前图 + 逐类质量归一化的Y0（IST 的 class_mass_norm）
        # 谁的 argmax 恢复到 ~65，就锁定谁是关键，避免反复上传试错。
        self._diag_variants = None
        if cfg.diag_propagate:
            from .propagate import propagate_unanchored
            dv = {}
            # (a) IST 图配置
            ist_cfg = GraphConfig(k=cfg.graph.k, metric="l2", gamma=cfg.graph.gamma,
                                  normalize=False, mutual=False, csls=False,
                                  precision="fp16")
            Wn_ist, _ = build_affinity(bank_feat, ist_cfg, self.backend, ages)
            dv["ist_graph"] = propagate_unanchored(
                Wn_ist, bank_label, alpha=cfg.alpha, solver=cfg.solver,
                maxiter=cfg.maxiter, X0=None,
            )[cur_rows]
            # (b) one-hot 硬 Y0
            hard = torch.zeros_like(bank_label)
            hard.scatter_(-1, bank_label.argmax(-1, keepdim=True), 1.0)
            dv["hard_y0"] = propagate_unanchored(
                S_uu, hard, alpha=cfg.alpha, solver=cfg.solver,
                maxiter=cfg.maxiter, X0=None,
            )[cur_rows]
            # (c) 逐类质量归一化 Y0（等价于 IST 的 y/y.sum()）
            ycol = bank_label / (bank_label.sum(0, keepdim=True) + 1e-8)
            dv["norm_y0"] = propagate_unanchored(
                S_uu, ycol, alpha=cfg.alpha, solver=cfg.solver,
                maxiter=cfg.maxiter, X0=None,
            )[cur_rows]
            self._diag_variants = dv

        # 诊断：图本身的统计量。合成数据无法复现真实 CLIP 特征上的图质量，
        # 因此必须直接测真实图：边权分布、自环占比、边同质性、CG 是否收敛。
        if cfg.diag_propagate:
            with torch.no_grad():
                uu = S_uu.coalesce()
                r, c = uu.indices()
                v = uu.values().float()
                off = r != c
                lab = bank_label.argmax(-1)
                self._graph_stats.append({
                    "n_bank": int(n),
                    "S_uu_nnz": int(v.numel()),
                    "w_off_mean": float(v[off].mean()) if off.any() else 0.0,
                    "w_off_max": float(v[off].max()) if off.any() else 0.0,
                    "S_ul_nnz": int(S_ul._nnz()),
                    "w_anchor": float(w),
                    "y0_colmass_max": float(bank_label.sum(0).max()),
                    "y0_colmass_min": float(bank_label.sum(0).min()),
                    "y0_rowmax_mean": float(bank_label.max(-1).values.mean()),
                    "self_only_rownorm": float(self._diag_self.norm(dim=-1).mean()),
                    "inj_rownorm": float(self._diag_inj.norm(dim=-1).mean()),
                })
                if off.any():
                    self._graph_stats[-1]["homophily"] = float(
                        (lab[r[off]] == lab[c[off]]).float().mean()
                    )
                    self._graph_stats[-1]["off_ratio"] = float(off.float().mean())
                # CG 收敛性：残差 (I-αS)X - B 的相对范数（B 需含锚注入项）
                B = (1.0 - cfg.alpha) * bank_label + cfg.alpha * w * torch.sparse.mm(
                    S_ul.float(), Y_l.float())
                res = Y_star - cfg.alpha * torch.sparse.mm(S_uu.float(), Y_star.float()) - B
                self._graph_stats[-1]["cg_rel_resid"] = float(
                    res.norm() / (B.norm() + 1e-12)
                )
        if cfg.class_prior_strength > 0:
            prior = estimate_class_prior(Y_star)
            Y_star = apply_class_prior(Y_star, prior, cfg.class_prior_strength)

        # ---- ICG：塌缩感知的信息封闭度门控（修复细粒度/大类数场景的传播崩溃）----
        # 实测修正：伪标签同质性 h 与传播收益**负相关**——Cars 伪标签 h≈0.62
        # （虚高，类别塌缩）传播把 corrected 从 0.63 打到 0.16；CIFAR-100 h≈0.44
        # 传播反而有正收益。因此默认用 collapse_gate（h 高→gate 低=回退聚合），
        # 保证 corrected 不崩、最坏=只聚合；icg_reverse=False 可切回旧正向门控。
        # gate_inj 只作诊断记录，不乘进总门控（注入项范数小=噪声少，不应惩罚传播）。
        self._icg_stats = None
        if cfg.icg:
            from .propagate import closure_gate, collapse_gate, gated_closure, graph_homophily
            h = graph_homophily(S_uu, bank_label, exclude_self=True)
            if cfg.icg_reverse:
                g_homo = collapse_gate(h, cfg.icg_h0, cfg.icg_tau)
            else:
                g_homo = closure_gate(h, cfg.icg_h0, cfg.icg_tau)
            g_inj = 1.0
            if cfg.icg_mode == "both":
                # 注入质量代理：注入项相对范数 / 传播结果范数，仅记录诊断。
                n_inj = injection.norm(dim=-1).mean().item() + 1e-12
                n_self = bank_label.norm(dim=-1).mean().item() + 1e-12
                ratio = n_inj / n_self
                g_inj = closure_gate(ratio, cfg.icg_inj_floor, max(cfg.icg_tau, 0.05))
            g = g_homo  # 总门控只用塌缩反向同质性信号（gate_inj 仅诊断，不乘）
            Y_star = gated_closure(Y_star, bank_label, g)
            self._icg_stats = {
                "homo": round(h, 6),
                "gate_homo": round(g_homo, 6),
                "gate_inj": round(g_inj, 6),
                "gate": round(float(g), 6),
                "reverse": int(cfg.icg_reverse),
            }

        self.last_solution = Y_star.detach()
        self._last_injection = injection.detach()
        self._last_w = w
        return Y_star[cur_rows]

    # ------------------------------------------------------------------ #
    def _compute_loss(self, logits, targets, orig_probs):
        """单个（微）批的损失；不在函数内部反向或 step。"""
        cfg = self.cfg
        B, m, C = logits.shape
        flat = logits.reshape(B * m, C)
        tgt = targets.detach().unsqueeze(1).expand(B, m, C).reshape(B * m, C)

        if cfg.method == "ist":
            loss = ist_criterion(flat, tgt)
            if cfg.kl_weight > 0:
                loss = loss + cfg.kl_weight * kl_anchor(
                    flat, orig_probs.unsqueeze(1).expand(B, m, C).reshape(B * m, C)
                )
        else:
            loss = soft_ce(flat, tgt, label_smoothing=cfg.label_smoothing)
        return loss

    def _mark_update(self):
        """记录一次实际梯度更新（审计用）。"""
        s = int(self.step_idx)
        self._update_steps.append(s)
        if self._first_update_step is None:
            self._first_update_step = s

    def _pma_update(self, targets, orig_probs):
        """完整有效 batch 上统一更新一次 PMA。"""
        if self.pma is None:
            return
        with torch.no_grad():
            pred = orig_probs.argmax(-1)
            flip = float((targets.argmax(-1) != pred).float().mean().item())
            drift = drift_from_flip_rate(flip)
        self.pma.step(self.model, drift=drift)

    def _update(self, logits, targets, orig_probs):
        """非微批路径：计算损失并更新模型。"""
        if self.cfg.method in ("zeroshot", "simpaug") or self.opt is None:
            return 0.0
        loss = self._compute_loss(logits, targets, orig_probs)
        self.opt.zero_grad(set_to_none=True)
        loss.backward()
        self.opt.step()
        self._mark_update()
        self._pma_update(targets, orig_probs)
        return float(loss.item())

    def _update_micro(self, images, views, targets, orig_probs):
        """微批反向 + 按样本数加权累积，完整有效 batch 只 step 一次。

        伪标签/图传播已在外层按完整 batch 计算；这里重新前向只是为了反向，
        因此额外增加一次图像编码计算，但不会改变 batch 语义。
        """
        if self.opt is None:
            return 0.0
        B = images.shape[0]
        micro = self.cfg.micro_batch or B
        self.opt.zero_grad(set_to_none=True)
        total_loss = 0.0
        for start in range(0, B, micro):
            end = min(start + micro, B)
            logits, _ = self._forward_views(
                images[start:end], None, views=views[start:end]
            )
            loss = self._compute_loss(logits, targets[start:end], orig_probs[start:end])
            weight = (end - start) / B
            (loss * weight).backward()
            total_loss += float(loss.item()) * weight
        self.opt.step()
        self._mark_update()
        self._pma_update(targets, orig_probs)
        return total_loss

    # ------------------------------------------------------------------ #
    def run(self, loader, simp_aug, n_batches: int | None = None,
            log_every: int = 20) -> dict:
        """跑完整个数据流（单遍）。"""
        cfg = self.cfg
        self.model.train(False)
        reset_peak_memory()

        for batch_idx, batch in enumerate(loader):
            if n_batches is not None and batch_idx >= n_batches:
                break
            images, labels = batch[0], batch[1]
            is_ood = batch[2] if len(batch) > 2 else None
            images = images.to(self.device, non_blocking=True)
            labels = labels.to(self.device, non_blocking=True)

            if cfg.pad_batch_to and images.shape[0] < cfg.pad_batch_to:
                # 官方行为：batch<32 时重复补齐（双向 CE 的 dim=0 项需要）
                rep = (cfg.pad_batch_to + images.shape[0] - 1) // images.shape[0]
                images = images.repeat(rep, 1, 1, 1)[: cfg.pad_batch_to]
                labels = labels.repeat(rep)[: cfg.pad_batch_to]
                if is_ood is not None:
                    is_ood = is_ood.repeat(rep)[: cfg.pad_batch_to]

            t0 = time.perf_counter()
            use_micro = bool(cfg.micro_batch and cfg.micro_batch < images.shape[0])
            views = None
            if use_micro:
                logits, feats, views = self._forward_views_no_grad(images, simp_aug)
            else:
                logits, feats = self._forward_views(images, simp_aug)

            orig_logits = logits[:, 0]                         # (B, C) 原图视图
            orig_probs = torch.softmax(orig_logits.detach(), dim=-1)
            orig_feats = feats[:, 0].detach()

            # ---- 评测（更新前）----
            pseudo_for_metric = None
            if cfg.method != "zeroshot":
                pseudo = self._aggregate(logits, feats)
                pseudo_for_metric = pseudo
            else:
                pseudo = None

            # ---- 修正（全程 no_grad：图传播是标签生成，不是损失路径）----
            if cfg.method in ("ist", "asta"):
                B, m, d = feats.shape
                with torch.no_grad():
                    if cfg.bank_entries == "all":
                        feat_all = feats.reshape(B * m, d).detach()
                        label_all = pseudo.unsqueeze(1).expand(B, m, -1).reshape(B * m, -1)
                        targets = self._correct(orig_feats, pseudo, self.step_idx,
                                                feat_all, label_all)
                        # all 模式只改变"记忆库入队单位"（视图级 -> 512 条），
                        # 下游评测/去基线/训练仍按原图 batch 口径 (B=64)。
                        # _correct 在 all 模式返回视图级 (B*m, C) 修正标签，
                        # 这里按视图维聚合成 (B, C)，与 labels / eval_probs /
                        # orig_logits 对齐。库未满时 _correct 直接返回 pseudo (B, C)，
                        # 行数不符则跳过聚合，保持原样。
                        if targets.shape[0] == B * m:
                            targets = targets.reshape(B, m, -1).mean(dim=1)
                    else:
                        targets = self._correct(orig_feats, pseudo, self.step_idx)
            else:
                targets = pseudo

            # 评测口径：zeroshot 用原图；其它方法用更新前的多视图聚合结果。
            # 不能四种方法都传 orig_probs，否则 simpaug 的聚合完全不参与评测，
            # zeroshot 与 simpaug 会得到逐位相同的“伪基线”。
            # ist/asta 的在线协议是在当前模型上先产生/修正伪标签并评测，再更新；
            # 因此后续 batch 仍能反映适应收益，但当前 batch 不会泄漏更新后预测。
            eval_probs = orig_probs if cfg.method == "zeroshot" else pseudo
            corrected_for_metric = targets if cfg.method in ("ist", "asta") else None
            extra = None
            if cfg.method == "asta" and cfg.diag_propagate:
                extra = {"self_only": self._diag_self, "inj_only": self._diag_inj}
                if self._diag_variants:
                    extra.update(self._diag_variants)
            self.tracker.add(
                eval_probs, labels, pseudo=pseudo_for_metric, is_ood=is_ood,
                original_probs=orig_probs, corrected_probs=corrected_for_metric,
                extra=extra,
            )
            if cfg.icg and self._icg_stats is not None:
                self._icg_history.append(dict(self._icg_stats))

            # ---- 类级基线（M2 去 hubness）----
            # 关键：soft_aggregate 在 log-prob 域聚合（lp = log(softmax)），
            # 因此注入的基线必须同域。若传 raw logit（经 logit_scale 放大，
            # 量级可达数十且类间差异巨大），减到 log-prob 上会破坏聚合分布：
            # 类数越多、越细粒度（Cars 196 类）越明显，错误伪标签还会自我强化。
            # CIFAR 10 类时类间差异近似加性常数，softmax 不变，故此前未暴露。
            if cfg.method == "asta" and cfg.bias_strength > 0:
                with torch.no_grad():
                    b, st = compute_class_bias(
                        torch.log_softmax(orig_logits.detach(), dim=-1),
                        targets, self.n_class,
                        ema=0.9, state=self.bias_state,
                    )
                    self.class_bias, self.bias_state = b, st

            if use_micro and cfg.method in ("ist", "asta"):
                loss = self._update_micro(images, views, targets, orig_probs)
            else:
                loss = self._update(logits, targets, orig_probs)
            if loss:
                self.loss_meter.update(loss)

            dt = time.perf_counter() - t0
            self.throughput.add(images.shape[0], dt, peak_memory_mb())

            self.diag.append({
                "step": self.step_idx,
                "loss": loss,
                "bank": len(self.bank),
                "anchor_w": getattr(self, "_last_w", None),
            })
            self.step_idx += 1

            if log_every and batch_idx % log_every == 0:
                self.log.info(
                    f"batch {batch_idx:5d} | loss {loss:.4f} | bank {len(self.bank)} "
                    f"| {self.throughput.img_per_s:.1f} img/s"
                )

        out = self.tracker.compute()
        out.update(self.throughput.summary())
        out["method"] = cfg.method
        out["row_mismatch"] = int(self.row_mismatch)
        # ---- 记录触发时点和队列长度----
        out["bank_entries"] = cfg.bank_entries
        out["bank_capacity"] = int(cfg.bank_size)
        out["entries_per_batch"] = (
            cfg.batch_size * cfg.n_views if cfg.bank_entries == "all" else cfg.batch_size
        )
        out["first_prop_step"] = self._first_prop_step
        out["n_prop"] = len(self._prop_steps)
        out["first_update_step"] = self._first_update_step
        out["n_update"] = len(self._update_steps)
        out["plca_min_bank"] = cfg.plca_min_bank
        if self._graph_stats:
            keys = [k for k in self._graph_stats[0] if k != "n_bank"]
            out["graph_diag"] = {
                k: round(sum(s.get(k, 0.0) for s in self._graph_stats)
                         / len(self._graph_stats), 6)
                for k in keys
            }
            out["graph_diag"]["last_n_bank"] = self._graph_stats[-1]["n_bank"]
        if self._icg_history:
            keys = list(self._icg_history[0].keys())
            out["icg_diag"] = {
                k: round(sum(s[k] for s in self._icg_history)
                         / len(self._icg_history), 6)
                for k in keys
            }
        return out
