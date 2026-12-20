"""评测指标：准确率、ECE、NLL、OOD-AUC、伪标签错误率、吞吐。

论文只报 top-1。NeurIPS 2025 的 *Illusion of Progress* 指出 TTA 的准确率增益
常以牺牲校准与 OOD 能力为代价，因此这些指标是必须同时报告的。
"""

import torch

from .utils import AverageMeter


def accuracy(probs: torch.Tensor, labels: torch.Tensor) -> float:
    return (probs.argmax(dim=-1) == labels).float().mean().item()


def ece(probs: torch.Tensor, labels: torch.Tensor, n_bins: int = 20) -> float:
    """期望校准误差（20-bin，等宽）。

    ECE = Σ_b (|B_b| / n) · | acc(B_b) - conf(B_b) |
    """
    conf, pred = probs.max(dim=-1)
    correct = (pred == labels).float()
    edges = torch.linspace(0.0, 1.0, n_bins + 1, device=probs.device)
    total = 0.0
    n = probs.shape[0]
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        mask = (conf >= lo) & (conf <= hi) if i == 0 else (conf > lo) & (conf <= hi)
        cnt = int(mask.sum())
        if cnt == 0:
            continue
        total += (cnt / n) * float((conf[mask].mean() - correct[mask].mean()).abs())
    return total


def nll(probs: torch.Tensor, labels: torch.Tensor) -> float:
    """负对数似然。"""
    p = probs.gather(1, labels.view(-1, 1)).clamp_min(1e-12)
    return float(-p.log().mean().item())


def roc_auc(scores_id: torch.Tensor, scores_ood: torch.Tensor) -> float:
    """OOD 检测 AUC（ID 为正类，分数越高越像 ID）。

    用 Wilcoxon-Mann-Whitney 的秩和形式实现，避免引入 sklearn 依赖。
    """
    s = torch.cat([scores_id.float().reshape(-1), scores_ood.float().reshape(-1)])
    y = torch.cat([
        torch.ones(scores_id.numel(), device=s.device),
        torch.zeros(scores_ood.numel(), device=s.device),
    ])
    order = torch.argsort(s)
    ranks = torch.empty_like(order, dtype=torch.float)
    ranks[order] = torch.arange(1, len(s) + 1, dtype=torch.float, device=s.device)
    n1 = float(y.sum().item())
    n0 = float(len(y) - n1)
    if n1 == 0 or n0 == 0:
        return float("nan")
    return float(((ranks[y == 1].sum().item() - n1 * (n1 + 1) / 2.0) / (n1 * n0)))


def ood_scores(probs: torch.Tensor, kind: str = "msp") -> torch.Tensor:
    """OOD 分数：msp（最大 softmax 概率）或 neg_entropy（负熵）。"""
    if kind == "msp":
        return probs.max(dim=-1).values
    if kind == "neg_entropy":
        p = probs.clamp_min(1e-12)
        return (p * p.log()).sum(dim=-1)
    raise ValueError(f"未知 OOD 分数类型: {kind}")


def pseudo_label_error_rate(pseudo: torch.Tensor, labels: torch.Tensor) -> float:
    """伪标签错误率（论文 Fig.2b 口径）。pseudo 可为 one-hot 或概率。"""
    pred = pseudo.argmax(dim=-1)
    return float((pred != labels).float().mean().item())


class MetricTracker:
    """流式累积指标，最后统一给出结果。"""

    def __init__(self, n_class: int, device="cuda", ood: bool = False):
        self.n_class = n_class
        self.device = torch.device(device)
        self.probs, self.labels = [], []
        self.pseudo, self.pseudo_true = [], []
        # 诊断用：分别保存原图、初始聚合、传播修正后的预测，避免把
        # “聚合是否有效”“传播是否改错”“模型是否被训练坏”混为一个 top1。
        self.original_probs, self.corrected_probs = [], []
        # 诊断用：任意命名的额外预测流，compute() 里统一输出 {name}_top1
        self.extra: dict[str, list] = {}
        self.ood_id, self.ood_ood = [], []
        self.has_ood = ood
        self.acc = AverageMeter()

    def add(self, probs, labels, pseudo=None, is_ood=None,
            original_probs=None, corrected_probs=None, extra=None):
        # OOD 协议下，OOD 样本携带的是外部数据集的真实标签（可能远超本模型的
        # 类别数，例如 cifar10 模型里混入 cifar100 样本，标签最大 99）。这些标签
        # 对本模型无意义，且会让 nll/top1 里的 gather 越界（index 87 vs size 10）。
        # 因此只要本批带了 is_ood 标记，就先把 OOD 子集切出来只用于 detection AUC，
        # 所有 closed-set 分类指标一律只在 ID 子集上计算。
        # 注意：不能依赖 self.has_ood（trainer 初始化 tracker 时未置 True），
        # 只要显式传了 is_ood 就说明当前是 OOD 协议，直接启用过滤。
        if is_ood is not None:
            self.has_ood = True
            m = is_ood.bool().cpu()
            probs_cpu = probs.detach().float().cpu()
            if m.any():
                self.ood_ood.append(ood_scores(probs_cpu[m]))
            if (~m).any():
                self.ood_id.append(ood_scores(probs_cpu[~m]))
            keep = ~m
            # 整批全是 OOD 时没有 ID 样本可算分类指标，跳过 append 避免空张量
            if not keep.any():
                return
            probs = probs[keep.to(probs.device)]
            labels = labels[keep.to(labels.device)]
            if pseudo is not None:
                pseudo = pseudo[keep.to(pseudo.device)]
            if original_probs is not None:
                original_probs = original_probs[keep.to(original_probs.device)]
            if corrected_probs is not None:
                corrected_probs = corrected_probs[keep.to(corrected_probs.device)]
            if extra:
                extra = {k: (v[keep.to(v.device)] if v is not None else None)
                         for k, v in extra.items()}

        self.probs.append(probs.detach().float().cpu())
        self.labels.append(labels.detach().cpu())
        if original_probs is not None:
            self.original_probs.append(original_probs.detach().float().cpu())
        if corrected_probs is not None:
            self.corrected_probs.append(corrected_probs.detach().float().cpu())
        if extra:
            for k, v in extra.items():
                if v is not None:
                    self.extra.setdefault(k, []).append(v.detach().float().cpu())
        if pseudo is not None:
            self.pseudo.append(pseudo.detach().float().cpu())
            self.pseudo_true.append(labels.detach().cpu())

    def compute(self) -> dict:
        if not self.probs:
            return {}
        P = torch.cat(self.probs)
        L = torch.cat(self.labels)
        pred = P.argmax(dim=-1)
        hist = torch.bincount(pred, minlength=self.n_class).float()
        hist = (hist / max(int(P.shape[0]), 1)).tolist()
        out = {
            "top1": accuracy(P, L),
            "ece": ece(P, L),
            "nll": nll(P, L),
            "n": int(P.shape[0]),
            "pred_class_hist": [round(v, 6) for v in hist],
            "pred_dominant_ratio": round(max(hist), 6),
            "pred_nonempty_classes": int((torch.tensor(hist) > 0).sum()),
        }
        if self.original_probs:
            out["original_top1"] = accuracy(torch.cat(self.original_probs), L)
        if self.corrected_probs:
            out["corrected_top1"] = accuracy(torch.cat(self.corrected_probs), L)
        for k, v in self.extra.items():
            if v:
                out[f"{k}_top1"] = accuracy(torch.cat(v), L)
        if self.pseudo:
            Ps = torch.cat(self.pseudo)
            Lt = torch.cat(self.pseudo_true)
            out["pseudo_err"] = pseudo_label_error_rate(Ps, Lt)
        if self.has_ood and self.ood_id and self.ood_ood:
            out["ood_auc"] = roc_auc(torch.cat(self.ood_id), torch.cat(self.ood_ood))
        return out


class ThroughputMeter:
    """吞吐与显存统计。"""

    def __init__(self):
        self.images = 0
        self.seconds = 0.0
        self.peak_mb = 0.0

    def add(self, n_images: int, seconds: float, peak_mb: float = 0.0) -> None:
        self.images += int(n_images)
        self.seconds += float(seconds)
        self.peak_mb = max(self.peak_mb, float(peak_mb))

    @property
    def img_per_s(self) -> float:
        return self.images / max(self.seconds, 1e-9)

    def summary(self) -> dict:
        return {
            "img_per_s": round(self.img_per_s, 2),
            "total_images": self.images,
            "total_seconds": round(self.seconds, 2),
            "peak_mem_mb": round(self.peak_mb, 1),
        }
