#!/usr/bin/env python3
"""预下载数据集到本地缓存，避免训练中途因网络中断而失败。

用法：
    python scripts/prefetch_data.py cars
    python scripts/prefetch_data.py cars food101 cifar100

可选环境变量：
    HF_ENDPOINT   镜像地址，默认 https://hf-mirror.com
    HF_HOME       缓存目录，默认由 huggingface_hub 决定（~/.cache/huggingface）
    PREFETCH_RETRIES  重试次数，默认 6
"""
import os
import sys
import time

# 默认走国内镜像；如镜像异常可用 `HF_ENDPOINT=https://huggingface.co` 覆盖
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

RETRIES = int(os.environ.get("PREFETCH_RETRIES", "6"))

# 数据集名 -> (HF repo, split)
DATASETS = {
    "cifar10": ("cifar10", "test"),
    "cifar100": ("cifar100", "test"),
    "food101": ("food101", "validation"),
    "cars": ("tanganke/stanford_cars", "test"),
    "stanford_cars": ("tanganke/stanford_cars", "test"),
    "imagenet": ("imagenet-1k", "validation"),
    "imagenet1k": ("imagenet-1k", "validation"),
}


def prefetch(name: str) -> bool:
    if name not in DATASETS:
        print(f"[跳过] 未知数据集 {name}")
        return False
    repo, split = DATASETS[name]
    print(f"\n===== 下载 {name}: {repo} (split={split}) =====")
    print(f"镜像: {os.environ['HF_ENDPOINT']}  缓存: {os.environ.get('HF_HOME', '默认')}")

    import sys as _sys
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    if str(root) not in _sys.path:
        _sys.path.insert(0, str(root))
    from asta.data import load_dataset_cached

    # load_dataset_cached 已实现「离线优先 → 在线退避重试」，这里直接复用；
    # 数据若已下载完整（即使此前下载末段 429），离线模式会零网络命中缓存。
    try:
        ds = load_dataset_cached(repo, split=split, retries=RETRIES)
        print(f"[完成] {name}: {len(ds)} 条样本已缓存")
        return True
    except Exception as e:  # noqa: BLE001
        msg = str(e).replace("\n", " ")[:200]
        print(f"[失败] {name}: {msg}")
        print("可尝试切换镜像后重试：")
        print("  HF_ENDPOINT=https://huggingface.co python scripts/prefetch_data.py " + name)
        return False


def main():
    names = sys.argv[1:]
    if not names:
        print("用法: python scripts/prefetch_data.py cars [food101 cifar100 ...]")
        sys.exit(1)
    ok = all(prefetch(n) for n in names)
    if not ok:
        sys.exit(1)
    print("\n全部数据集已就绪，现在可以跑实验了。")


if __name__ == "__main__":
    main()
