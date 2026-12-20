#!/bin/bash
# ============================================================================
# 必补二：统一设置下的最小模块对照（Cars + CIFAR-10, seed 0）
# ----------------------------------------------------------------------------
# 5 配置，共 10 次适应。ASTA full 复用 results/official_style 已有结果，
# 实际新跑 4 配置 × 2 数据集 = 8 次。
#
# 统一项（所有配置完全相同）：
#   源权重 ViT-B/16 / 顺序 shuffle=False / 增强 n_views=8 /
#   学习率 lr=1e-6 / PMA pi=0.9 / 传播触发 plca_min_bank=0 /
#   队列 bank_entries=all(512条/批) / 更新范围 ASTA 引擎默认
# 唯一差异 = 三个 ASTA 模块的开关：
#   M1 语义锚        -> --no-anchor
#   M2 log-prob软聚合 -> --no-soft-agg
#   M3 类先验        -> --class-prior-strength 0
# ============================================================================
set -e
cd ~/autodl-tmp/asta_project
# conda activate 在未执行 conda init 的 shell 会报 CommandNotFoundError。
# 若已在 asta 环境（提示符 (asta)）直接跳过；否则 source conda.sh 后激活。
if [ "${CONDA_DEFAULT_ENV:-}" != "asta" ]; then
  CONDA_BASE="$(conda info --base 2>/dev/null || true)"
  if [ -n "$CONDA_BASE" ] && [ -f "$CONDA_BASE/etc/profile.d/conda.sh" ]; then
    # shellcheck disable=SC1090
    source "$CONDA_BASE/etc/profile.d/conda.sh"
    conda activate asta
  else
    echo "[错误] 未找到 conda 初始化脚本，请先手动激活：conda activate asta" >&2
    exit 1
  fi
fi
echo "[环境] 已就绪: $(python -c 'import sys; print(sys.executable)')"

COMMON="--arch ViT-B/16 --seed 0 --batch-size 64 --micro-batch 4 \
        --num-workers 4 --num-threads 4 --bank-entries all \
        --lr 1e-6 --pi 0.9 --plca-min-bank 0"
OUT=results/matched_ablation

run() {  # run <配置名> <额外参数...>
  local name="$1"; shift
  for ds in cars cifar10; do
    echo "===== $name / $ds ====="
    python experiments/run_main.py --dataset "$ds" --method asta $COMMON "$@" \
      --out-dir "$OUT/$name" 2>&1 | tail -2
  done
}

# 1) 匹配基线：ASTA 引擎 + 三个模块全关（自定义对照）
run matched_base --no-anchor --no-soft-agg --class-prior-strength 0

# 2) 去 M1：只关语义锚
run no_M1 --no-anchor

# 3) 去 M2：只关 log-prob 软聚合（退回 NMS 硬标签）
run no_M2 --no-soft-agg

# 4) 去 M3：只关类先验
run no_M3 --class-prior-strength 0

# 5) ASTA full：复用 results/official_style（无需重跑）
echo "ASTA full 复用 results/official_style/{cars,cifar10}_ViT-B-16_asta_seed0.json"

echo "===== 汇总 ====="
python scripts/summarize_matched.py
