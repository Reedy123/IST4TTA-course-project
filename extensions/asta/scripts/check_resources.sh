#!/usr/bin/env bash
# ============================================================
# 多项目共存时的资源与隔离自检。
#
# 在服务器上执行：
#   bash scripts/check_resources.sh
#
# 回答三个问题：
#   1) Python 环境是否真的隔离（不会污染别人的包）
#   2) GPU 显存 / CPU / 磁盘还剩多少（会和别人抢的部分）
#   3) 缓存目录是否与别人共享（会互相挤占的部分）
# ============================================================
set -uo pipefail

echo "══════════ 1. Python 环境隔离 ══════════"
echo "当前 conda 环境 : ${CONDA_DEFAULT_ENV:-<未激活>}"
echo "python 路径     : $(command -v python)"
python - <<'PY' 2>/dev/null || echo "python 不可用"
import sys, site
print("sys.prefix      :", sys.prefix)
print("site-packages   :", site.getsitepackages()[0])
try:
    import torch
    print("torch           :", torch.__version__, "| cuda", torch.version.cuda)
except ImportError:
    print("torch           : 未安装")
PY

echo ""
echo "--- 是否有 --user 安装的包（会跨环境污染，应为空或不存在）---"
USER_SITE=$(python -c "import site;print(site.getusersitepackages())" 2>/dev/null || echo "")
if [ -n "$USER_SITE" ] && [ -d "$USER_SITE" ]; then
    N=$(find "$USER_SITE" -maxdepth 1 -name "*.dist-info" 2>/dev/null | wc -l | tr -d ' ')
    echo "  $USER_SITE 下有 $N 个包"
    [ "$N" -gt 0 ] && echo "  ⚠ 警告：这些包对所有 Python 3.10 环境可见，可能影响别人的项目"
else
    echo "  ✓ 无 user-site 污染"
fi

echo ""
echo "══════════ 2. GPU 占用（会与别人抢显存）══════════"
if command -v nvidia-smi >/dev/null 2>&1; then
    nvidia-smi --query-gpu=index,name,memory.total,memory.used,memory.free,utilization.gpu \
        --format=csv,noheader
    echo ""
    echo "--- 当前占用 GPU 的进程 ---"
    nvidia-smi --query-compute-apps=pid,process_name,used_memory \
        --format=csv,noheader 2>/dev/null | sed 's/^/  /' || echo "  （无）"
    FREE=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1 | tr -d ' ')
    echo ""
    echo "  可用显存: ${FREE} MiB"
    if [ "${FREE:-0}" -lt 10000 ]; then
        echo "  ⚠ 少于 10GB，ViT-B/16 + 8 视图 + batch64 可能 OOM，建议 --batch-size 32 或 --n-views 4"
    else
        echo "  ✓ 足够跑默认配置"
    fi
else
    echo "nvidia-smi 不存在"
fi

echo ""
echo "══════════ 3. CPU 与内存 ══════════"
echo "CPU 核数: $(nproc 2>/dev/null || sysctl -n hw.ncpu)"
free -h 2>/dev/null | sed 's/^/  /' || echo "  内存: 见 top"
echo "  提示：DataLoader 的 --num-workers 默认 8，16 vCPU 共享时建议降到 2~4"

echo ""
echo "══════════ 4. 磁盘（系统盘与数据盘是共享的）══════════"
df -h 2>/dev/null | grep -E "Filesystem|/root|/mnt|/data|/$" | sed 's/^/  /'

echo ""
echo "══════════ 5. 缓存目录（默认全局共享）══════════"
for d in "$HOME/.cache/huggingface" "$HOME/.cache/clip" "$HOME/.cache/torch"; do
    if [ -d "$d" ]; then
        SZ=$(du -sh "$d" 2>/dev/null | cut -f1)
        echo "  $d  ($SZ)  ← 与该机器上所有项目共享"
    else
        echo "  $d  (不存在)"
    fi
done
echo ""
echo "  若需完全隔离到项目目录："
echo "    export HF_HOME=\$(pwd)/.cache/hf"
echo "    export CLIP_CACHE=\$(pwd)/.cache/clip"
echo "    export TORCH_HOME=\$(pwd)/.cache/torch"
