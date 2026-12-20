#!/usr/bin/env bash
# 阶段 2：现实协议（论文卖点——IST 崩、ASTA 稳），不依赖 ImageNet。
# 少类/时间相关/分块在 cifar100(100类) 上跑；OOD 用 cifar10 vs cifar100。
# 用法：bash scripts/run_realistic_cifar.sh [ARCH] [SEED]
set -uo pipefail

ARCH="${1:-ViT-B/16}"
SEED="${2:-0}"
OUT="results/realistic_cifar"
mkdir -p "$OUT"

WORKERS="${WORKERS:-4}"
THREADS="${THREADS:-4}"
COMMON="--batch-size 64 --micro-batch 4 --num-workers $WORKERS --num-threads $THREADS --arch $ARCH --seed $SEED --out-dir $OUT"

echo "========== 阶段 2 现实协议：arch=$ARCH seed=$SEED =========="

for M in ist asta; do
  # 少类三档（car 类数足够，cifar100 100 类）
  for NC in 4 10 25; do
    echo "===== few_class nc=$NC / $M ====="
    python experiments/run_realistic.py --dataset cifar100 --method "$M" \
      --protocol few_class --n-class-per-batch "$NC" --max-samples 10000 \
      $COMMON 2>&1 | tee "$OUT/${M}_few_nc${NC}_seed${SEED}.runlog"
  done

  # 时间相关流
  echo "===== correlated / $M ====="
  python experiments/run_realistic.py --dataset cifar100 --method "$M" \
    --protocol correlated --concentration 0.1 --max-samples 10000 \
    $COMMON 2>&1 | tee "$OUT/${M}_correlated_seed${SEED}.runlog"

  # 类别分块流
  echo "===== blocked / $M ====="
  python experiments/run_realistic.py --dataset cifar100 --method "$M" \
    --protocol blocked --max-samples 10000 \
    $COMMON 2>&1 | tee "$OUT/${M}_blocked_seed${SEED}.runlog"

  # 50% OOD（cifar10 为 ID，cifar100 为 OOD）
  echo "===== ood / $M ====="
  python experiments/run_realistic.py --dataset cifar10 --ood-dataset cifar100 \
    --method "$M" --protocol ood --ood-ratio 0.5 \
    $COMMON 2>&1 | tee "$OUT/${M}_ood_seed${SEED}.runlog"
done

echo "========== 汇总 =========="
python scripts/summarize.py --dir "$OUT" | tee "$OUT/realistic_summary.txt"
echo "完成。见 $OUT/realistic_summary.txt"
