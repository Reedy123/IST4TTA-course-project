"""主实验脚本：标准 i.i.d. 协议下的 IST 复现与 ASTA 对比。

用法：
    python experiments/run_main.py --dataset cifar10 --arch ViT-B/16 --method asta
    python experiments/run_main.py --dataset imagenet --arch ViT-B/16 --method ist

输出：
    results/main/{dataset}_{arch}_{method}_seed{seed}.json
"""

from __future__ import annotations

import argparse
import os
import sys

import torch
from torch.utils.data import DataLoader, Subset

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from asta.clip_model import CLIPWrapper
from asta.data import build_dataset, classnames_from_dataset
from asta.trainer import TTAConfig, TTATrainer, default_graph_config
from asta.transforms import TensorSimpAug, build_clip_preprocess
from asta.utils import Logger, limit_cpu_threads, save_json, set_seed


def parse_args():
    p = argparse.ArgumentParser(description="ASTA / IST 主实验")
    p.add_argument("--dataset", default="cifar10",
                   choices=["cifar10", "cifar100", "food101", "cars", "imagenet"])
    p.add_argument("--arch", default="ViT-B/16",
                   choices=["RN50", "RN101", "ViT-B/32", "ViT-B/16"])
    p.add_argument("--method", default="asta",
                   choices=["zeroshot", "simpaug", "ist", "asta"])
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--batch-size", type=int, default=64,
                   help="有效 batch size；正式实验保持 64")
    p.add_argument("--micro-batch", type=int, default=None,
                   help="内部微批大小，如 8；伪标签/图传播仍按完整 batch 计算")
    p.add_argument("--n-views", type=int, default=8)
    p.add_argument("--lr", type=float, default=None,
                   help="默认 ASTA 1e-6；IST/RN 按论文取值，可用本参数覆盖")
    p.add_argument("--pi", type=float, default=None,
                   help="PMA 的 π；默认 ASTA 0.9，IST ViT 用 0、RN 用 0.9")
    p.add_argument("--bias-strength", type=float, default=None,
                   help="M2 类级去基线强度；ASTA 默认 1.0。诊断时可设 0 关闭该项")
    p.add_argument("--class-prior-strength", type=float, default=None,
                   help="M3 类先验校正强度；ASTA 默认 1.0。诊断时可设 0 关闭该项")
    p.add_argument("--bank-size", type=int, default=10000)
    p.add_argument("--alpha", type=float, default=0.99)
    p.add_argument("--k", type=int, default=50)
    p.add_argument("--gamma", type=float, default=3.0)
    p.add_argument("--n-batches", type=int, default=None, help="调试用：只跑前 N 批")
    p.add_argument("--max-samples", type=int, default=None,
                   help="子采样规模，只取数据集前 N 个样本，控制实验时长")
    p.add_argument("--cache-dir", default=None)
    p.add_argument("--classname-file", default=None,
                   help="ImageNet 类别名文件（每行一个类名）")
    p.add_argument("--out-dir", default="results/main")
    p.add_argument("--device", default="cuda")
    p.add_argument("--num-workers", type=int, default=8)
    p.add_argument("--num-threads", type=int, default=0,
                   help="PyTorch CPU 线程数；0=不限制。多项目共用机器时建议 4")
    p.add_argument("--clip-backend", default="auto",
                   choices=["auto", "clip", "open_clip"],
                   help="auto: 优先 openai/CLIP，失败回退 OpenCLIP；"
                        "复用已装 open_clip_torch 的环境时可用 open_clip")
    p.add_argument("--resolve-every", type=int, default=1)
    p.add_argument("--plca-min-bank", type=int, default=None,
                   help="记忆库少于该值不做传播。默认：IST=bank_size(等满10K，在线通常不触发)，ASTA=0")
    p.add_argument("--bank-entries", choices=["orig", "all"], default="orig",
                   help="队列单位：orig=每图1条原图特征(我方默认)；all=每图n_views条视图特征(官方行为，约20批满库)")
    p.add_argument("--no-view-weight", action="store_true")
    p.add_argument("--no-soft-agg", action="store_true",
                   help="ASTA 消融：关闭 M2 log-prob 软聚合，退回 IST 的 NMS 硬标签聚合")
    p.add_argument("--no-anchor", action="store_true",
                   help="ASTA 消融：关闭文本锚（退化为无锚传播）")
    p.add_argument("--diag-propagate", action="store_true",
                   help="ASTA 诊断：额外输出 self_only/inj_only 两个归因准确率")
    p.add_argument("--icg", action="store_true",
                   help="启用信息封闭度门控：按图同质性自适应回退聚合，修复细粒度传播崩溃")
    p.add_argument("--icg-h0", type=float, default=0.5,
                   help="ICG 传播由害转益的临界同质性（默认 0.5）")
    p.add_argument("--icg-tau", type=float, default=0.1,
                   help="ICG sigmoid 过渡陡峭度（默认 0.1）")
    p.add_argument("--icg-mode", choices=["homo", "both"], default="both",
                   help="ICG 门控信号：homo=仅同质性；both=记录注入质量诊断（默认 both）")
    p.add_argument("--icg-forward", action="store_true",
                   help="ICG 用旧正向门控(h高→信任传播)，默认用塌缩反向门控(h高→回退聚合)")
    p.add_argument("--fp16", action="store_true")
    return p.parse_args()


def main():
    args = parse_args()
    arch_tag = args.arch.replace("/", "-")   # 文件名不能含路径分隔符
    set_seed(args.seed)
    limit_cpu_threads(args.num_threads)
    device = args.device if torch.cuda.is_available() or args.device == "cpu" else "cpu"

    log = Logger(os.path.join(args.out_dir,
                              f"{args.dataset}_{arch_tag}_{args.method}_seed{args.seed}.log"))
    log.info(f"配置: {vars(args)}")

    # ---- 数据 ----
    tf = build_clip_preprocess(224)
    ds, classnames = build_dataset(args.dataset, tf, cache_dir=args.cache_dir)
    if not classnames:
        classnames = classnames_from_dataset(ds.ds)
    if args.dataset == "imagenet" and args.classname_file:
        from asta.data import load_imagenet_classnames
        classnames = load_imagenet_classnames(args.classname_file)
    if not classnames:
        raise RuntimeError("无法确定类别名，请通过 --classname-file 指定")
    log.info(f"数据集 {args.dataset}: {len(ds)} 样本, {len(classnames)} 类")
    if args.max_samples and args.max_samples < len(ds):
        ds = Subset(ds, list(range(args.max_samples)))
        log.info(f"子采样至 {len(ds)} 样本 (--max-samples {args.max_samples})")

    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False,
                        num_workers=args.num_workers, pin_memory=True,
                        drop_last=False)

    # ---- 模型 ----
    templates = "simple"          # 论文统一用 "a photo of a {class}"
    model = CLIPWrapper(args.arch, classnames, templates=templates, device=device,
                backend=args.clip_backend)
    model.build_text_features()   # 缓存一次文本特征
    log.info(f"模型 {args.arch}, 特征维度 {model.dim}")

    # ---- 配置 ----
    is_vit = args.arch.startswith("ViT")
    # 默认参数分协议：
    # - ASTA 在线 test-then-adapt：用 CIFAR-10 全量控制实验验证过的稳定配置；
    #   ViT 用 1e-6 + PMA(0.9)，不要用论文 offline 协议下的 1e-5 + pi=0。
    # - IST / 其它骨干：保留原论文配置，便于对照和命令行覆盖。
    if args.method == "asta":
        default_lr, default_pi = 1e-6, 0.9
    else:
        default_lr = 1e-5 if is_vit else 1e-6
        default_pi = 0.0 if is_vit else 0.9
    lr = args.lr if args.lr is not None else default_lr
    pi = args.pi if args.pi is not None else default_pi

    cfg = TTAConfig(
        method=args.method,
        n_views=args.n_views,
        batch_size=args.batch_size,
        micro_batch=args.micro_batch,
        lr=lr,
        pi=pi,
        bank_size=args.bank_size,
        alpha=args.alpha,
        graph=default_graph_config(args.method),
        resolve_every=args.resolve_every,
        use_soft_agg=not args.no_soft_agg,
        use_view_weight=not args.no_view_weight,
        fp16=args.fp16,
        plca_min_bank=args.plca_min_bank,
        bank_entries=args.bank_entries,
        diag_propagate=args.diag_propagate,
        icg=args.icg,
        icg_reverse=not args.icg_forward,
        icg_h0=args.icg_h0,
        icg_tau=args.icg_tau,
        icg_mode=args.icg_mode,
    )
    if args.bias_strength is not None:
        cfg.bias_strength = args.bias_strength
    if args.class_prior_strength is not None:
        cfg.class_prior_strength = args.class_prior_strength
    cfg.graph.k = args.k
    cfg.graph.gamma = args.gamma
    if args.no_anchor:
        # 消融：把锚权重压到 0，等价于 P1 的无锚传播
        cfg.anchor_weight = 0.0
        cfg.anchor_adaptive = False
        cfg.anchor_w_min = 0.0
        cfg.anchor_w_max = 0.0

    log.info(f"lr={lr}, pi={pi}, 图配置={cfg.graph}")

    trainer = TTATrainer(model, cfg, device=device, logger=log)
    simp_aug = TensorSimpAug(n_views=args.n_views, size=224, include_orig=True)

    out = trainer.run(loader, simp_aug, n_batches=args.n_batches)
    out.update({
        "dataset": args.dataset,
        "arch": args.arch,
        "seed": args.seed,
        "n_views": args.n_views,
        "lr": lr,
        "pi": pi,
    })

    method_tag = args.method
    if args.icg:
        method_tag += "_icg_fwd" if args.icg_forward else "_icg"
    path = os.path.join(args.out_dir,
                        f"{args.dataset}_{arch_tag}_{method_tag}_seed{args.seed}.json")
    save_json(out, path)
    log.info(f"结果: {out}")
    log.info(f"已写入 {path}")
    log.close()


if __name__ == "__main__":
    main()
