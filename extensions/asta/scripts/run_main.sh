#!/usr/bin/env bash
# 主实验：五个数据集 × 四种方法。
# 用法：bash scripts/run_main.sh [ARCH] [SEED]
set -euo pipefail

ARCH="${1:-ViT-B/16}"
SEED="${2:-0}"
OUT="results/main"
mkdir -p "$OUT"

# 多项目共用机器时保持温和：4 个 DataLoader worker、4 个 PyTorch 线程
WORKERS="${WORKERS:-4}"
THREADS="${THREADS:-4}"
COMMON="--num-workers $WORKERS --num-threads $THREADS"

DATASETS=(cifar10 cifar100 food101 cars imagenet)
METHODS=(zeroshot simpaug ist asta)

for DS in "${DATASETS[@]}"; do
  for M in "${METHODS[@]}"; do
    echo "===== $DS / $ARCH / $M / seed=$SEED ====="
    python experiments/run_main.py \
      --dataset "$DS" --arch "$ARCH" --method "$M" --seed "$SEED" \
      $COMMON --out-dir "$OUT" || echo "!! 失败: $DS $M"
  done
done

echo "汇总结果："
python scripts/summarize.py --dir "$OUT"
