#!/usr/bin/env bash
# 冒烟测试：不依赖 CLIP / 数据集 / GPU，验证引擎接线与数学正确性。
set -euo pipefail

cd "$(dirname "$0")/.."

# ============================================================
# 环境预检
# 报错 `No module named pytest` 十有八九是「没激活 conda 环境」：
# 此时 python 指向 base 环境（/root/miniconda3/bin/python），
# 而项目依赖（torch/pytest/scipy...）都装在 asta 环境里。
# ============================================================
echo "===== 环境检查 ====="
PY=$(command -v python)
echo "python : $PY"

# 情况一：停在 base 环境（路径里没有 /envs/）
case "$PY" in
  */miniconda3/bin/python|*/anaconda3/bin/python|*/miniforge3/bin/python)
    echo ""
    echo "  ✗ 当前是 conda base 环境，项目依赖没有装在这里。"
    echo "    依赖全部装在名为 asta 的环境里，请先激活："
    echo ""
    echo "        conda activate asta"
    echo ""
    echo "    如果服务器上还没有这个环境，先一次性建好："
    echo ""
    echo "        bash setup_server.sh      # 建 asta 环境 + 装全部依赖"
    echo "        conda activate asta"
    echo ""
    echo "  验证激活是否成功：which python 应显示 ...miniconda3/envs/asta/bin/python"
    exit 1
    ;;
esac

# 情况二：环境对了但缺包
MISSING=""
for mod in pytest torch scipy torchvision numpy; do
  if ! python -c "import $mod" >/dev/null 2>&1; then
    MISSING="$MISSING $mod"
  fi
done
if [ -n "$MISSING" ]; then
  echo ""
  echo "  ✗ 当前环境缺少依赖：$MISSING"
  echo "    在当前环境里补装（不要切回 base）："
  echo ""
  echo "        pip install$MISSING"
  echo "        # 或完整重装：pip install -r requirements.txt"
  echo ""
  exit 1
fi

python -c "import torch; print('torch  :', torch.__version__, '| cuda available:', torch.cuda.is_available())"
echo "环境检查通过"
echo ""

echo "===== 语法检查 ====="
python -m compileall -q asta experiments tests

echo "===== 单元测试 ====="
python -m pytest tests/ -q --tb=short

echo "===== 完成 ====="
echo "全部测试通过。接下来跑真实实验："
echo "  python experiments/run_main.py --dataset cifar10 --arch ViT-B/16 --method asta --n-batches 5 --device cuda"
