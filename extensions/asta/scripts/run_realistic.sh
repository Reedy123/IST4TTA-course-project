#!/usr/bin/env bash
# 现实协议实验：少类 / 时间相关 / 分块 / OOD。
# 这是论文能否成立的关键——IST 在少类场景退化而 ASTA 不崩。
# 用法：bash scripts/run_realistic.sh [ARCH] [SEED]
set -euo pipefail

ARCH="${1:-ViT-B/16}"
SEED="${2:-0}"
OUT="results/realistic"
mkdir -p "$OUT"

# 多项目共用机器时保持温和
WORKERS="${WORKERS:-4}"
THREADS="${THREADS:-4}"
COMMON="--num-workers $WORKERS --num-threads $THREADS"

for M in ist asta; do
  # 少类三档（StatA 口径）
  for NC in 4 10 25; do
    echo "===== few_class n=$NC / $M ====="
    python experiments/run_realistic.py \
      --dataset imagenet --arch "$ARCH" --method "$M" \
      --protocol few_class --n-class-per-batch "$NC" \
      $COMMON --seed "$SEED" --out-dir "$OUT" --max-samples 50000 || true
  done

  # 时间相关流
  echo "===== correlated / $M ====="
  python experiments/run_realistic.py \
    --dataset imagenet --arch "$ARCH" --method "$M" \
    --protocol correlated --concentration 0.1 \
    $COMMON --seed "$SEED" --out-dir "$OUT" --max-samples 50000 || true

  # 类别分块流
  echo "===== blocked / $M ====="
  python experiments/run_realistic.py \
    --dataset imagenet --arch "$ARCH" --method "$M" \
    --protocol blocked $COMMON --seed "$SEED" --out-dir "$OUT" \
    --max-samples 50000 || true

  # 混入 50% OOD
  echo "===== ood / $M ====="
  python experiments/run_realistic.py \
    --dataset cifar10 --ood-dataset cifar100 --arch "$ARCH" --method "$M" \
    --protocol ood --ood-ratio 0.5 $COMMON --seed "$SEED" --out-dir "$OUT" || true
done

python scripts/summarize.py --dir "$OUT"
