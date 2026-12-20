#!/usr/bin/env bash
# 阶段 1：主表全量实验（论文 Table 1 的数据来源）
# 4 数据集 × 3 seed × {ist, asta}；zeroshot/simpaug 无随机性，只跑 seed 0。
# 用法：bash scripts/run_paper_stage1.sh [ARCH]
#   ARCH 默认 ViT-B/16；如需跨 backbone 鲁棒性可传 ViT-B/32 或 RN50。
set -uo pipefail

ARCH="${1:-ViT-B/16}"
OUT="results/main_paper"
mkdir -p "$OUT"

WORKERS="${WORKERS:-4}"
THREADS="${THREADS:-4}"
COMMON="--batch-size 64 --micro-batch 4 --num-workers $WORKERS --num-threads $THREADS"

DATASETS=(cifar10 cifar100 food101 cars)
STOCHASTIC=(ist asta)                 # 有随机性，跑 3 seed
DETERMINISTIC=(zeroshot simpaug)      # 无随机性，只跑 seed 0
SEEDS=(0 1 2)

echo "========== 阶段 1 主表：arch=$ARCH =========="

# 确定性方法：每数据集一次
for DS in "${DATASETS[@]}"; do
  for M in "${DETERMINISTIC[@]}"; do
    TAG="${DS}_${ARCH//\//-}_${M}_seed0"
    if [ -f "$OUT/$TAG.json" ]; then
      echo "[skip] $TAG"
      continue
    fi
    echo "===== $DS / $M / seed0 ====="
    python experiments/run_main.py --dataset "$DS" --arch "$ARCH" --method "$M" \
      --seed 0 $COMMON --out-dir "$OUT" 2>&1 | tee "$OUT/$TAG.log"
  done
done

# 随机方法：每数据集 3 seed
for DS in "${DATASETS[@]}"; do
  for M in "${STOCHASTIC[@]}"; do
    for S in "${SEEDS[@]}"; do
      TAG="${DS}_${ARCH//\//-}_${M}_seed${S}"
      if [ -f "$OUT/$TAG.json" ]; then
        echo "[skip] $TAG"
        continue
      fi
      echo "===== $DS / $M / seed$S ====="
      python experiments/run_main.py --dataset "$DS" --arch "$ARCH" --method "$M" \
        --seed "$S" $COMMON --out-dir "$OUT" 2>&1 | tee "$OUT/$TAG.log"
    done
  done
done

echo "========== 汇总（含 mean±std）=========="
python scripts/summarize.py --dir "$OUT" --diagnostics | tee "$OUT/main_paper_summary.txt"
echo "完成。主表数据见 $OUT/main_paper_summary.txt"
