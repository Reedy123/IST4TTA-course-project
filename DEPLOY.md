# Featurize 最小复现（历史分支）

以下步骤适用于 `featurize-minimal`。课程效率实验请使用[课程分支的复现步骤](README.md#环境配置与运行)。

本协作仓库基于 JingInAI/IST4TTA，保留作者四条提交、原始 README.md 和 MIT LICENSE。
官方来源：https://github.com/JingInAI/IST4TTA
原始 commit：03ba8e716f9bb6e0a586718f8836362b7090692b。
作者算法文件没有修改，所有部署工具放在 deploy/。新增部署脚本与文档沿用根目录 MIT LICENSE；原作者版权及许可声明完整保留。依赖包各自适用其上游许可证，本仓库不重新分发数据集或依赖软件包。

## 历史与大文件说明

数据集需单独准备。上游 Git 历史包含约 8.6 MB 的预训练权重。

## 服务器步骤

以下命令适用于 Linux x86_64，早期部署脚本未在新环境中完整验证。

```bash
# 克隆协作仓库后，进入其根目录
export REPO="$PWD"
export KIT="$REPO/deploy"
export IST_ENV_PREFIX="$HOME/work/envs/ist310"
export PYTHONDONTWRITEBYTECODE=1

# 将 Featurize 数据集 ZIP 解压到 $REPO/data/，避免嵌套 data/data
# 应存在 data/cifar-10-batches-py/test_batch 和 data/CIFAR-10-C/gaussian_noise.npy
bash "$KIT/00_fetch_weights.sh"
bash "$KIT/01_install.sh" --dry-run
bash "$KIT/01_install.sh" --apply
conda activate "$IST_ENV_PREFIX"
python "$KIT/02_verify.py" env --repo "$REPO"
python "$KIT/02_verify.py" weights --repo "$REPO"
python "$KIT/02_verify.py" data --repo "$REPO"
# 三阶段全部通过后，用仓库外的全新绝对路径启动正式实验
bash "$KIT/03_experiment.sh" "$REPO" "$(dirname "$REPO")/results-gaussian5-run1"
```

conda 必须预先可用。环境方案依然是候选方案，CUDA 11.4/cu117 共存需通过环境验证，失败时停止，不修改算法绕过。完整成功标准、失败处理、依赖说明见 deploy/README.md。新仓库增加协作提交后，验证器检查原始 commit 祖先关系与算法文件差异，不再要求 HEAD 等于作者 commit。

## 提交与推送

协作远程 origin：https://github.com/Reedy123/IST4TTA-course-project 。upstream 保留作者仓库；工作分支为 featurize-minimal。不要向 upstream 推送，也不要使用强制推送。

提交前检查暂存文件，排除本地数据、环境、模型权重和访问凭据。
