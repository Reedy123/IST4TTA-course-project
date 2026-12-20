#!/usr/bin/env bash
# 消融实验：逐个关掉 ASTA 模块，并复核官方未披露的实现细节。
# 用法：bash scripts/run_ablation.sh [ARCH] [DATASET]
set -euo pipefail

ARCH="${1:-ViT-B/16}"
DS="${2:-cars}"
OUT="results/ablation"
mkdir -p "$OUT"

WORKERS="${WORKERS:-4}"
THREADS="${THREADS:-4}"
COMMON="--num-workers $WORKERS --num-threads $THREADS"

# 模块消融（M1 / M2 / M3）
for ABL in no_anchor no_soft no_prior no_view_weight no_pma_adapt; do
  echo "===== 消融 $ABL ====="
  python experiments/run_ablation.py \
    --dataset "$DS" --arch "$ARCH" --method asta \
    --ablation "$ABL" $COMMON --out-dir "$OUT" || true
done

# 复现发现：官方未披露的实现细节
for ABL in gamma precision solver bank_entries; do
  echo "===== 复现细节 $ABL ====="
  python experiments/run_ablation.py \
    --dataset "$DS" --arch "$ARCH" --method ist \
    --ablation "$ABL" $COMMON --out-dir "$OUT" || true
done

# 超参敏感性
for ABL in n_views alpha k anchor_ratio resolve_every; do
  echo "===== 超参 $ABL ====="
  python experiments/run_ablation.py \
    --dataset "$DS" --arch "$ARCH" --method asta \
    --ablation "$ABL" $COMMON --out-dir "$OUT" || true
done

python scripts/summarize.py --dir "$OUT"
