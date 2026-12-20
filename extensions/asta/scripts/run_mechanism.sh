#!/usr/bin/env bash
# 机理验证实验：三条曲线方向是否与理论预测一致。
# 用法：bash scripts/run_mechanism.sh [ARCH]
set -euo pipefail

ARCH="${1:-ViT-B/16}"
OUT="results/mechanism"
mkdir -p "$OUT"

WORKERS="${WORKERS:-4}"
THREADS="${THREADS:-4}"
COMMON="--num-workers $WORKERS --num-threads $THREADS"

echo "===== ① 注入项范数 vs 精度增益（验证 P2）====="
python experiments/run_mechanism.py \
  --dataset cifar100 --arch "$ARCH" --exp injection $COMMON \
  --n-batches 50 --out-dir "$OUT"

echo "===== ② 批内类分布熵 vs 退化量（验证推论 1.2）====="
python experiments/run_mechanism.py \
  --dataset cifar100 --arch "$ARCH" --exp class_density $COMMON \
  --n-batches 50 --class-buckets 2,4,8,16,32 --out-dir "$OUT"

echo "===== ③ 视图数 vs top-1 / ECE（验证 P3）====="
python experiments/run_mechanism.py \
  --dataset cifar100 --arch "$ARCH" --exp views $COMMON \
  --n-batches 50 --view-list 1,2,4,8,16 --out-dir "$OUT"
