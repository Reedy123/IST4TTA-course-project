"""记忆库：IST 的 FIFO 队列与 ASTA 的时效感知队列。"""

import torch


class MemoryBank:
    """环形缓冲的 FIFO 记忆库，对齐官方 MemoryBank(max_len=10000)。

    注意：官方实现中记忆库存的是**未归一化**的 CLIP 图像特征
    （`clip_predict` 返回 `soft_labels, image_features`，归一化只在算 softmax 时另做）。
    """

    def __init__(self, max_len: int, dim: int, n_class: int, device="cuda"):
        self.max_len = int(max_len)
        self.dim = int(dim)
        self.n_class = int(n_class)
        self.device = torch.device(device)
        self.feat = torch.zeros(self.max_len, self.dim, device=self.device)
        self.label = torch.zeros(self.max_len, self.n_class, device=self.device)
        self.step = torch.zeros(self.max_len, dtype=torch.long, device=self.device)
        self.ent = torch.zeros(self.max_len, device=self.device)
        self.size = 0
        self.ptr = 0

    def __len__(self) -> int:
        return self.size

    @property
    def is_full(self) -> bool:
        return self.size >= self.max_len

    def update(self, feat, label, step: int = 0, ent=None) -> None:
        """写入 n 个条目，满则覆盖最旧的（FIFO）。"""
        n = feat.shape[0]
        if n == 0:
            return
        if ent is None:
            ent = torch.zeros(n, device=self.device)
        if n >= self.max_len:
            feat, label, ent = feat[-self.max_len:], label[-self.max_len:], ent[-self.max_len:]
            n = self.max_len
            idx = torch.arange(n, device=self.device)
            self.ptr = 0
            self.size = self.max_len
        else:
            idx = (torch.arange(n, device=self.device) + self.ptr) % self.max_len
            self.ptr = (self.ptr + n) % self.max_len
            self.size = min(self.size + n, self.max_len)
        self.feat[idx] = feat.detach()
        self.label[idx] = label.detach()
        self.ent[idx] = ent.detach()
        self.step[idx] = int(step)

    def get(self):
        """返回 (特征, 标签, 入库步数, 熵)，按入库顺序。"""
        s = self.size
        return self.feat[:s], self.label[:s], self.step[:s], self.ent[:s]

    def last_indices(self, n: int) -> torch.Tensor:
        """返回最近写入的 n 个条目在缓冲中的**物理行号**。

        环形缓冲满库后，物理顺序与入库顺序不再一致，而传播是在物理行上做的，
        因此取「当前批的传播结果」必须用物理行号而不是 `[-n:]`。
        """
        n = min(int(n), self.size)
        if n <= 0:
            return torch.zeros(0, dtype=torch.long, device=self.device)
        if self.size < self.max_len:
            return torch.arange(self.size - n, self.size, device=self.device)
        return (torch.arange(n, device=self.device) + self.ptr - n) % self.max_len


class AnchoredMemoryBank(MemoryBank):
    """时效感知记忆库。

    官方 IST 的队列永不重编码，而模型一直在更新，论文自己也承认
    「旧特征错误率高于新特征」。这里做三件事：
        1. 记录入库步数，供构图时施加 exp(-Δt/τ) 的时间衰减
        2. 淘汰策略从 FIFO 改为「熵 × 新鲜度」打分淘汰
        3. 过高的熵样本直接不入库（类似 TDA 正缓存的筛选）
    """

    def __init__(self, max_len, dim, n_class, device="cuda", tau=2000.0, max_ent=None):
        super().__init__(max_len, dim, n_class, device)
        self.tau = float(tau)
        self.max_ent = max_ent
        # 本类**不是**环形缓冲：满库后按打分淘汰，写入的物理行是 topk 选出来的，
        # 与父类的 self.ptr 毫无关系。因此必须自己记录「最近写入的物理行号」，
        # 否则继承来的 last_indices() 会按 ptr 推出错误行号，
        # trainer 取到的是别人的传播结果（表现为 corrected_top1 莫名暴跌）。
        self._last_written = torch.zeros(0, dtype=torch.long, device=self.device)

    def last_indices(self, n: int) -> torch.Tensor:
        """返回最近一次 update 实际写入的物理行号（按写入顺序）。

        与父类按 ptr 推算的做法不同：这里的写入位置由淘汰打分决定。
        """
        m = self._last_written.numel()
        if m == 0:
            return torch.zeros(0, dtype=torch.long, device=self.device)
        if n is None or n >= m:
            return self._last_written
        return self._last_written[m - int(n):]

    def update(self, feat, label, step: int = 0, ent=None) -> None:
        n = feat.shape[0]
        if n == 0:
            self._last_written = torch.zeros(0, dtype=torch.long, device=self.device)
            return
        if ent is None:
            ent = torch.zeros(n, device=self.device)

        if self.max_ent is not None:
            keep = ent <= self.max_ent
            if keep.sum() == 0:
                self._last_written = torch.zeros(0, dtype=torch.long, device=self.device)
                return
            feat, label, ent = feat[keep], label[keep], ent[keep]
            n = feat.shape[0]

        written = []
        if self.size < self.max_len:
            free = self.max_len - self.size
            m = min(free, n)
            idx = torch.arange(self.size, self.size + m, device=self.device)
            self.feat[idx] = feat[:m].detach()
            self.label[idx] = label[:m].detach()
            self.ent[idx] = ent[:m].detach()
            self.step[idx] = int(step)
            self.size += m
            written.append(idx)
            feat, label, ent = feat[m:], label[m:], ent[m:]
            n = feat.shape[0]

        if n > 0 and self.size > 0:
            # 满库：淘汰「熵高且陈旧」的条目
            age = (step - self.step[: self.size]).clamp(min=0).float()
            score = -self.ent[: self.size] / (self.ent[: self.size].max() + 1e-8) - age / self.tau
            m = min(n, self.size)
            worst = torch.topk(score, m, largest=False).indices
            self.feat[worst] = feat[:m].detach()
            self.label[worst] = label[:m].detach()
            self.ent[worst] = ent[:m].detach()
            self.step[worst] = int(step)
            written.append(worst)

        self._last_written = (
            torch.cat(written) if written
            else torch.zeros(0, dtype=torch.long, device=self.device)
        )
