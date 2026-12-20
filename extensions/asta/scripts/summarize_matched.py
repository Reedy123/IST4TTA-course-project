#!/usr/bin/env python3
"""汇总必补二的 5 配置对照结果（统一设置，seed 0）。

读取：
  results/matched_ablation/{matched_base,no_M1,no_M2,no_M3}/  -> 新跑
  results/official_style/                                     -> ASTA full（复用）

输出：每个数据集下 5 配置的 top1 / corrected_top1，以及相对匹配基线的差值。
"""
from __future__ import annotations

import json
import os

DATASETS = ["cars", "cifar10"]
ARCH_TAG = "ViT-B-16"
SEED = 0

# 配置 -> 结果目录
CONFIG_DIRS = {
    "matched_base": "results/matched_ablation/matched_base",
    "no_M1":        "results/matched_ablation/no_M1",
    "no_M2":        "results/matched_ablation/no_M2",
    "no_M3":        "results/matched_ablation/no_M3",
    "asta_full":    "results/official_style",
}
ORDER = ["matched_base", "no_M1", "no_M2", "no_M3", "asta_full"]


def load_one(name: str, ds: str) -> dict | None:
    d = CONFIG_DIRS[name]
    fp = os.path.join(d, f"{ds}_{ARCH_TAG}_asta_seed{SEED}.json")
    if not os.path.exists(fp):
        return None
    with open(fp, encoding="utf-8") as f:
        return json.load(f)


def cell(v) -> str:
    return "-" if v is None else f"{v * 100:.2f}"


def main():
    data = {(c, ds): load_one(c, ds) for c in ORDER for ds in DATASETS}

    missing = [f"{c}/{ds}" for (c, ds), r in data.items() if r is None]
    if missing:
        print("[提示] 以下配置尚无结果：" + ", ".join(missing))

    for metric, label in (("top1", "预测准确率 top1 (%)"),
                          ("corrected_top1", "伪标签正确率 corrected top1 (%)")):
        print(f"\n=== {label} ===")
        header = f"{'配置':<14}" + "".join(f"{ds:>12}" for ds in DATASETS)
        print(header)
        print("-" * len(header))
        for c in ORDER:
            row = f"{c:<14}"
            for ds in DATASETS:
                r = data[(c, ds)]
                row += f"{cell(r.get(metric) if r else None):>12}"
            print(row)

    print("\n=== 各配置相对匹配基线的 Δtop1 (百分点) ===")
    header = f"{'配置':<14}" + "".join(f"{ds:>12}" for ds in DATASETS)
    print(header)
    print("-" * len(header))
    for c in ORDER:
        if c == "matched_base":
            continue
        row = f"{c:<14}"
        for ds in DATASETS:
            base = data[("matched_base", ds)]
            cur = data[(c, ds)]
            if base and cur:
                row += f"{(cur['top1'] - base['top1']) * 100:>+12.2f}"
            else:
                row += f"{'-':>12}"
        print(row)

    print("\n说明：matched_base = ASTA 引擎三模块全关；no_M1/M2/M3 = 分别去一个模块；"
          "asta_full = 三模块全开。训练配置全部相同，唯一差异为模块开关。")


if __name__ == "__main__":
    main()
