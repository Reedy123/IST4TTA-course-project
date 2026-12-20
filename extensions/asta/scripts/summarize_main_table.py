#!/usr/bin/env python3
"""必补三：整理四数据集三 seed 主表（逐种子 + 均值±标准差）。

从 --dir（默认 results/main）读取
  {dataset}_ViT-B-16_{method}_seed{0,1,2}.json
逐种子列出 top1 与 corrected_top1，再按 (dataset, method) 算均值±标准差。

输出可直接粘进报告。缺失的种子标 MISSING，不会用别的种子顶替。
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import statistics
from collections import defaultdict

DATASETS = ["cars", "cifar10", "cifar100", "food101"]
METHODS = ["zeroshot", "simpaug", "ist", "asta"]
ARCH_TAG = "ViT-B-16"
SEEDS = [0, 1, 2]


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--dir", default="results/main")
    p.add_argument("--metric", default="top1",
                   help="top1 | corrected_top1 | original_top1 | pseudo_err")
    return p.parse_args()


def load(fp):
    with open(fp, encoding="utf-8") as f:
        return json.load(f)


def main():
    args = parse_args()
    # 兼容 arch 含 '/' 的历史多层目录
    files = glob.glob(os.path.join(args.dir, "**", "*.json"), recursive=True)
    table = {}
    for fp in files:
        obj = load(fp)
        ds, m, sd = obj.get("dataset"), obj.get("method"), obj.get("seed")
        if ds is None or m is None or sd is None:
            continue
        table[(ds, m, int(sd))] = obj

    def fmt_seed(v):
        return "MISSING" if v is None else f"{v * 100:.2f}"

    def fmt_stat(vals):
        if not vals:
            return "MISSING"
        mean = statistics.mean(vals)
        sd = statistics.stdev(vals) if len(vals) > 1 else 0.0
        return f"{mean * 100:.2f}±{sd * 100:.2f}"

    print(f"=== {args.metric}（%，逐种子 | 均值±标准差）===\n")
    header = f"{'dataset':<10}{'method':<10}" + "".join(f"{'seed' + str(s):>12}" for s in SEEDS) + f"{'mean±std':>16}"
    print(header)
    print("-" * len(header))
    # 记录每个 (ds,method) 的四数据集均值所需
    ds_means = defaultdict(list)
    for ds in DATASETS:
        for m in METHODS:
            vals = []
            row = f"{ds:<10}{m:<10}"
            for s in SEEDS:
                obj = table.get((ds, m, s))
                v = obj.get(args.metric) if obj else None
                row += f"{fmt_seed(v):>12}"
                if isinstance(v, (int, float)):
                    vals.append(v)
            row += f"{fmt_stat(vals):>16}"
            print(row)
            if vals and m in ("zeroshot", "simpaug", "ist", "asta"):
                ds_means[m].append(statistics.mean(vals))

    print("\n=== 跨数据集平均（各方法四数据集均值的平均）===")
    for m, vs in ds_means.items():
        print(f"  {m:<10}{statistics.mean(vs) * 100:.2f}  ({len(vs)} 个数据集)")


if __name__ == "__main__":
    main()
