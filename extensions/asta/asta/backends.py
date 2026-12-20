"""近邻搜索后端。

官方 IST 硬依赖 faiss-gpu（`faiss.StandardGpuResources()`），在没有 GPU 的机器上
无法运行。这里做三级回退：

    faiss-gpu  ->  faiss-cpu  ->  纯 torch 分块计算

三者返回的语义完全一致：
    metric='l2'  返回平方欧氏距离（与 faiss.IndexFlatL2 一致）
    metric='ip'  返回内积（与 faiss.IndexFlatIP 一致）
"""

import numpy as np
import torch


class KNNBackend:
    """统一的 kNN 搜索接口。"""

    def __init__(self, prefer: str = "auto", device: str = "cuda", chunk: int = 1024):
        self.device = torch.device(device)
        self.chunk = chunk
        self._faiss = None
        self._gpu_res = None
        self.backend = "torch"

        if prefer in ("auto", "faiss"):
            try:
                import faiss  # noqa: F401

                self._faiss = faiss
                if prefer == "auto" and torch.cuda.is_available() and hasattr(faiss, "StandardGpuResources"):
                    try:
                        self._gpu_res = faiss.StandardGpuResources()
                        self.backend = "faiss-gpu"
                    except Exception:
                        self.backend = "faiss-cpu"
                else:
                    self.backend = "faiss-cpu"
            except ImportError:
                self._faiss = None
                self.backend = "torch"

    # ------------------------------------------------------------------ #
    def search(self, X: torch.Tensor, k: int, metric: str = "l2") -> tuple[torch.Tensor, torch.Tensor]:
        """在 X 中为每个行向量找 k 个最近邻。

        Args:
            X: (n, d) 查询与库合一（自身也会被搜到）。
            k: 邻居数（会自动截断到 n）。
            metric: 'l2' 或 'ip'。

        Returns:
            D: (n, k) 距离或相似度
            I: (n, k) 邻居下标
        """
        n = X.shape[0]
        k = min(k, n)
        if k <= 0:
            raise ValueError(f"k 必须为正，收到 k={k}, n={n}")
        if metric not in ("l2", "ip"):
            raise ValueError(f"metric 必须是 'l2' 或 'ip'，收到 {metric}")

        if self._faiss is not None:
            return self._faiss_search(X, k, metric)
        return self._torch_search(X, k, metric)

    # ------------------------------------------------------------------ #
    def _faiss_search(self, X, k, metric):
        faiss = self._faiss
        xn = X.detach().float().cpu().numpy().astype(np.float32)
        d = xn.shape[1]
        if self.backend == "faiss-gpu":
            cfg = faiss.GpuIndexFlatConfig()
            if metric == "l2":
                index = faiss.GpuIndexFlatL2(self._gpu_res, d, cfg)
            else:
                index = faiss.GpuIndexFlatIP(self._gpu_res, d, cfg)
        else:
            if metric == "l2":
                index = faiss.IndexFlatL2(d)
            else:
                index = faiss.IndexFlatIP(d)
        index.add(xn)
        D, I = index.search(xn, k)
        return (
            torch.from_numpy(D).to(self.device),
            torch.from_numpy(I).long().to(self.device),
        )

    def _torch_search(self, X, k, metric):
        n = X.shape[0]
        Xf = X.float()
        D = torch.empty(n, k, device=X.device, dtype=torch.float32)
        I = torch.empty(n, k, device=X.device, dtype=torch.long)
        for s in range(0, n, self.chunk):
            e = min(s + self.chunk, n)
            q = Xf[s:e]
            if metric == "l2":
                # cdist 返回欧氏距离，平方后与 faiss IndexFlatL2 对齐
                dist = torch.cdist(q, Xf, p=2) ** 2
                vals, idx = torch.topk(dist, k, dim=1, largest=False)
            else:
                sim = q @ Xf.t()
                vals, idx = torch.topk(sim, k, dim=1, largest=True)
            D[s:e] = vals
            I[s:e] = idx
        return D, I

    def __repr__(self) -> str:
        return f"KNNBackend(backend={self.backend}, device={self.device})"


def l2_normalize(x: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    """L2 归一化（按行）。"""
    return x / (x.norm(dim=-1, keepdim=True) + eps)
