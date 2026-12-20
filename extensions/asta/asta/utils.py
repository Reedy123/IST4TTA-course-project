"""通用工具：随机种子、计时、日志、JSON 落盘。"""

import json
import os
import random
import sys
import time

import numpy as np
import torch


def set_seed(seed: int) -> None:
    """固定所有随机源，保证可复现。"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def limit_cpu_threads(n: int | None) -> None:
    """限制 PyTorch / OpenMP 的 CPU 线程数。

    多项目共用一台机器时，PyTorch 默认按物理核数起 OMP 线程池，会把自己的
    16 核全部占满，和别人的任务互相拖慢（表现为双方都变慢，而不是一方变快）。
    n 为 None 或 <=0 时保持默认。
    """
    if not n or n <= 0:
        return
    torch.set_num_threads(int(n))
    try:
        torch.set_num_interop_threads(max(1, int(n) // 2))
    except RuntimeError:
        # 只有在并行工作已启动后才禁止修改，忽略即可
        pass
    os.environ.setdefault("OMP_NUM_THREADS", str(int(n)))
    os.environ.setdefault("MKL_NUM_THREADS", str(int(n)))


def get_device(prefer: str = "cuda") -> torch.device:
    if prefer == "cuda" and torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


class AverageMeter:
    """均值统计器。"""

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self.val = 0.0
        self.sum = 0.0
        self.count = 0

    def update(self, val: float, n: int = 1) -> None:
        self.val = float(val)
        self.sum += float(val) * n
        self.count += n

    @property
    def avg(self) -> float:
        return self.sum / max(self.count, 1)


class Timer:
    """墙钟计时器，支持 with 语法。"""

    def __init__(self) -> None:
        self.elapsed = 0.0
        self._t0 = None

    def __enter__(self):
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        self._t0 = time.perf_counter()
        return self

    def __exit__(self, *exc):
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        self.elapsed = time.perf_counter() - self._t0
        return False


class Logger:
    """同时写终端与文件的简单日志器。"""

    def __init__(self, path: str | None = None) -> None:
        self.path = path
        if path:
            os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
            self._fh = open(path, "a", encoding="utf-8")
        else:
            self._fh = None

    def info(self, msg: str) -> None:
        line = f"[{time.strftime('%H:%M:%S')}] {msg}"
        print(line, flush=True)
        if self._fh:
            self._fh.write(line + "\n")
            self._fh.flush()

    def close(self) -> None:
        if self._fh:
            self._fh.close()
            self._fh = None


def save_json(obj, path: str) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False, default=str)


def count_trainable(model: torch.nn.Module) -> tuple[int, int]:
    """返回 (可训练参数量, 总参数量)。"""
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    return trainable, total


def peak_memory_mb() -> float:
    if torch.cuda.is_available():
        return torch.cuda.max_memory_allocated() / 1024 ** 2
    return 0.0


def reset_peak_memory() -> None:
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
