#!/usr/bin/env bash
# 三 seed 主表补跑：四数据集 × {ist,asta} 三 seed + zeroshot/simpaug seed0
# 共 4*3*2 + 4*1*2 = 32 次适应。输出到 results/main（与汇总脚本对齐）。
#
# 特性：
#   - 断点续跑：已有 .json 的配置自动跳过（重跑整个脚本即可续）
#   - conda 容错：已在 asta 环境则跳过激活，否则尝试 source conda.sh
#   - 每个配置跑完打印关键指标，方便盯进度
#   - 日志用 tee 写入 results/main/*.log；单配置失败不中断整体（set +e 手动判）
#
# 用法：bash scripts/run_three_seeds.sh
# 只跑某几个数据集：DATASETS="cars cifar10" bash scripts/run_three_seeds.sh
set -uo pipefail

# ---- conda 环境容错 ----
if [ "${CONDA_DEFAULT_ENV:-}" = "asta" ]; then
  echo "[环境] 已在 asta 环境: $(python -c 'import sys;print(sys.executable)')"
else
  if command -v conda >/dev/null 2>&1; then
    eval "$(conda shell.bash hook)"
    conda activate asta
    echo "[环境] 已激活 asta: $(python -c 'import sys;print(sys.executable)')"
  else
    echo "[环境][警告] 未找到 conda；假设当前 python 可用: $(python -c 'import sys;print(sys.executable)')"
  fi
fi

cd "$(dirname "$0")/.." || exit 1

OUT="results/main"
mkdir -p "$OUT"

ARCH="ViT-B/16"
ARCH_TAG="${ARCH//\//-}"          # ViT-B-16
WORKERS="${WORKERS:-4}"
THREADS="${THREADS:-4}"
COMMON="--arch $ARCH --batch-size 64 --micro-batch 4 --num-workers $WORKERS --num-threads $THREADS"

# 可用 DATASETS 环境变量覆盖，默认全部四个
DATASETS="${DATASETS:-cifar10 cifar100 food101 cars}"
SEEDS=(0 1 2)
STOCHASTIC=(ist asta)              # 有随机性，跑 3 seed
DETERMINISTIC=(zeroshot simpaug)   # 无随机性，只跑 seed 0

run_one () {
  local DS="$1" M="$2" S="$3"
  local TAG="${DS}_${ARCH_TAG}_${M}_seed${S}"
  local JSON="$OUT/$TAG.json"
  if [ -f "$JSON" ]; then
    echo "[skip] $TAG（已存在）"
    return 0
  fi
  echo "===== $DS / $M / seed$S ($(date '+%H:%M:%S')) ====="
  python experiments/run_main.py --dataset "$DS" --method "$M" --seed "$S" \
    $COMMON --out-dir "$OUT" > "$OUT/$TAG.log" 2>&1
  local rc=$?
  if [ $rc -ne 0 ]; then
    echo "[FAIL][rc=$rc] $TAG —— 见 $OUT/$TAG.log 末尾："
    tail -n 12 "$OUT/$TAG.log"
    return $rc
  fi
  if [ -f "$JSON" ]; then
    python - "$JSON" "$TAG" <<'PY'
import json, sys
p, tag = sys.argv[1], sys.argv[2]
try:
    o = json.load(open(p))
    print("[ok] %-38s top1=%.4f corrected=%s orig=%s" % (
        tag, o.get('top1', float('nan')),
        ('%.4f' % o['corrected_top1']) if o.get('corrected_top1') is not None else 'NA',
        ('%.4f' % o['original_top1']) if o.get('original_top1') is not None else 'NA'))
except Exception as e:
    print("[ok][warn json] %s : %s" % (tag, e))
PY
  else
    echo "[WARN] $TAG 运行成功但未找到 $JSON"
  fi
  return 0
}

echo "========== 三 seed 补跑开始：$(date) =========="
echo "数据集: $DATASETS"
echo "配置数: 随机方法 $(echo $DATASETS | wc -w)*3*2 + 确定性方法 $(echo $DATASETS | wc -w)*1*2"

FAILED=0
# 确定性方法：seed0
for DS in $DATASETS; do
  for M in "${DETERMINISTIC[@]}"; do
    run_one "$DS" "$M" 0 || FAILED=$((FAILED+1))
  done
done

# 随机方法：3 seed
for DS in $DATASETS; do
  for M in "${STOCHASTIC[@]}"; do
    for S in "${SEEDS[@]}"; do
      run_one "$DS" "$M" "$S" || FAILED=$((FAILED+1))
    done
  done
done

echo "========== 补跑结束：$(date) =========="
echo "失败配置数: $FAILED"
echo "当前 results/main JSON 数: $(find "$OUT" -name '*.json' | wc -l | tr -d ' ')"
echo "失败的配置直接重跑本脚本即可（已完成的会 skip）。"
