#!/usr/bin/env python3
"""下载 Stanford Cars 的 test parquet 到 HF 缓存（绕开 load_dataset 的 429）。

`tanganke/stanford_cars` 把干净版和 10 种噪声版塞在同一个库里（共 6GB）。
`load_dataset(..., split="test")` 会触发 builder 解析全部配置、下载噪声分片，
既慢又容易撞镜像 API 的 429，最后整体回滚。

这里只用 `hf_hub_download` 逐个下载 test 的两个 parquet（约 1GB）：
    - 只发 2 个 HTTP 请求，不触发 dataset_info / split 生成，避开 429；
    - 支持断点续传，网络中断后重跑会接着下，不会从头开始。

用法：
    python scripts/prefetch_cars.py
    HF_ENDPOINT=https://hf-mirror.com python scripts/prefetch_cars.py   # 镜像
    HF_ENDPOINT=https://huggingface.co python scripts/prefetch_cars.py  # 官方
"""
import os
import sys
import time

os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

REPO = "tanganke/stanford_cars"
FILES = [
    "data/test-00000-of-00002.parquet",
    "data/test-00001-of-00002.parquet",
]
RETRIES = 6


def main():
    from huggingface_hub import hf_hub_download

    print(f"仓库: {REPO}")
    print(f"镜像: {os.environ.get('HF_ENDPOINT')}")
    print(f"缓存: {os.environ.get('HF_HOME', '~/.cache/huggingface')}")
    for fn in FILES:
        ok = False
        for attempt in range(1, RETRIES + 1):
            try:
                path = hf_hub_download(
                    repo_id=REPO,
                    filename=fn,
                    repo_type="dataset",
                    resume_download=True,
                )
                size_mb = os.path.getsize(path) / 1024 / 1024
                print(f"[完成] {fn} -> {path}  ({size_mb:.1f} MB)")
                ok = True
                break
            except Exception as e:  # noqa: BLE001 - 网络错误类型多样
                msg = str(e).replace("\n", " ")[:180]
                print(f"[重试 {attempt}/{RETRIES}] {fn}: {msg}", flush=True)
                if attempt < RETRIES:
                    time.sleep(min(30, 3 * attempt))
        if not ok:
            print(f"[失败] {fn} 下载 {RETRIES} 次仍失败。")
            print("可切换镜像后重跑（已下载部分会断点续传）：")
            print("  HF_ENDPOINT=https://huggingface.co python scripts/prefetch_cars.py")
            sys.exit(1)
    print("\n两个 test parquet 均已就绪，现在可以跑实验了。")


if __name__ == "__main__":
    main()
