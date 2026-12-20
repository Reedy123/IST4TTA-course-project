#!/usr/bin/env python3
"""汇总 results/ 下的 JSON 结果，打印成表。

用法：
    python scripts/summarize.py --dir results/main
    python scripts/summarize.py --dir results/main --metric ece
"""

from __future__ import annotations

import argparse
import glob
import json
import os
from collections import defaultdict


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--dir", default="results/main")
    p.add_argument("--metric", default="top1",
                   help="top1 | ece | nll | pseudo_err | ood_auc | img_per_s")
    p.add_argument("--scale", type=float, default=100.0,
                   help="top1/ece 等比例指标乘以 100 变成百分点；吞吐等设 1")
    p.add_argument("--diagnostics", action="store_true",
                   help="额外显示原图/修正 top1、伪标签错误率与预测坍缩指标")
    return p.parse_args()


def load(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def main():
    args = parse_args()
    # 递归查找，兼容旧版本因 arch 含 '/' 生成的多层目录。
    files = sorted(glob.glob(os.path.join(args.dir, "**", "*.json"), recursive=True))
    if not files:
        print(f"{args.dir} 下没有结果文件")
        return

    rows = []
    for fp in files:
        obj = load(fp)
        if "results" in obj:                 # 消融结果
            for r in obj["results"]:
                rows.append({**r, "dataset": obj.get("dataset"),
                             "arch": obj.get("arch"),
                             "tag": f"{obj.get('ablation')}={r.get('value')}"})
        else:
            rows.append(obj)

    # 按 (dataset, arch, method/tag) 聚合多 seed
    agg = defaultdict(list)
    for r in rows:
        key = (r.get("dataset", "-"), r.get("arch", "-"),
               r.get("method", r.get("tag", "-")))
        agg[key].append(r)

    header = f"{'dataset':<12}{'arch':<12}{'method':<22}{args.metric:>10}{'n':>8}"
    print(header)
    print("-" * len(header))
    for (ds, arch, m), rs in sorted(agg.items()):
        vals = [r.get(args.metric) for r in rs
                if isinstance(r.get(args.metric), (int, float))]
        if not vals:
            continue
        mean = sum(vals) / len(vals)
        std = (sum((v - mean) ** 2 for v in vals) / len(vals)) ** 0.5
        n = sum(r.get("n", 0) for r in rs)
        disp = mean * args.scale
        s = f"{disp:.2f}" + (f"±{std * args.scale:.2f}" if len(vals) > 1 else "")
        print(f"{ds:<12}{arch:<12}{m:<22}{s:>10}{n:>8}")
        if args.diagnostics:
            for metric in ("original_top1", "corrected_top1", "pseudo_err",
                           "pred_dominant_ratio", "pred_nonempty_classes"):
                values = [r[metric] for r in rs if isinstance(r.get(metric), (int, float))]
                if values:
                    scale = 100.0 if metric.endswith("top1") or metric in ("pseudo_err", "pred_dominant_ratio") else 1.0
                    print(f"  {metric}: {sum(values) / len(values) * scale:.2f}")

    # 平均行
    if args.metric == "top1":
        by_method = defaultdict(list)
        for (ds, arch, m), rs in agg.items():
            vals = [r["top1"] for r in rs if isinstance(r.get("top1"), (int, float))]
            if vals:
                by_method[(arch, m)].append(sum(vals) / len(vals))
        print("\n跨数据集平均（top-1 %）：")
        for (arch, m), vs in sorted(by_method.items()):
            print(f"  {arch:<12}{m:<22}{sum(vs) / len(vs) * 100:.2f}  ({len(vs)} 个数据集)")


if __name__ == "__main__":
    main()
