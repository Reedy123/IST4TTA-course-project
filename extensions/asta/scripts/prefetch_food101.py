#!/usr/bin/env python3
"""只下载 Food-101 的 validation parquet（绕开 load_dataset 下载全部 train 分片）。

`datasets.load_dataset("food101", split="validation")` 在首次加载时会把
整个数据集的 8 个 train 分片（约 3.8GB）全部下载一遍，再从中选 validation，
在非稳定网络下极易卡死。本脚本只用 `hf_hub_download` 下 3 个 validation
分片（约 1.26GB）：
    - 只发 3 个 HTTP 请求，不触发 dataset_info / split 生成；
    - 支持断点续传，网络中断后重跑接着下，不从头开始；
    - 下载位置与 HF hub 缓存布局一致，能被 data.py 的 _find_cached_parquet 命中。

用法：
    python scripts/prefetch_food101.py
    HF_ENDPOINT=https://hf-mirror.com python scripts/prefetch_food101.py   # 镜像
    HF_ENDPOINT=https://huggingface.co python scripts/prefetch_food101.py  # 官方
"""
import os
import sys
import time

os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

REPO = "food101"
FILES = [
    "data/validation-00000-of-00003.parquet",
    "data/validation-00001-of-00003.parquet",
    "data/validation-00002-of-00003.parquet",
]
RETRIES = 8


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
                print(f"[完成] {fn} -> {path}  ({size_mb:.1f} MB)", flush=True)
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
            print("  HF_ENDPOINT=https://huggingface.co python scripts/prefetch_food101.py")
            sys.exit(1)
    print("\n3 个 validation parquet 均已就绪，现在可以跑实验了。")


if __name__ == "__main__":
    main()
