"""现实协议实验：少类 / 时间相关 / 类别分块 / OOD 混入。

这是论文能否成立的关键实验——只要 IST 在少类场景退化而 ASTA 不崩，
即使标准协议只涨 1 点，工作也成立。

用法：
    # 少类（StatA 的 Very Low 档：每批 1-4 类）
    python experiments/run_realistic.py --dataset imagenet --arch ViT-B/16 \
        --method ist --protocol few_class --n-class-per-batch 4

    # 时间相关流
    python experiments/run_realistic.py --dataset imagenet --protocol correlated

    # 混入 50% OOD
    python experiments/run_realistic.py --dataset cifar10 --ood-dataset cifar100 \
        --protocol ood --ood-ratio 0.5
"""

from __future__ import annotations

import argparse
import os
import sys

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from asta.clip_model import CLIPWrapper
from asta.data import (BlockedStream, CorrelatedStream, FewClassStream,
                       MixedOODStream, build_dataset, classnames_from_dataset,
                       collate_with_ood, concat_datasets, load_imagenet_classnames)
from asta.trainer import TTAConfig, TTATrainer, default_graph_config
from asta.transforms import TensorSimpAug, build_clip_preprocess
from asta.utils import Logger, limit_cpu_threads, save_json, set_seed


def parse_args():
    p = argparse.ArgumentParser(description="现实协议实验")
    p.add_argument("--dataset", default="imagenet")
    p.add_argument("--ood-dataset", default=None)
    p.add_argument("--arch", default="ViT-B/16",
                   choices=["RN50", "RN101", "ViT-B/32", "ViT-B/16"])
    p.add_argument("--method", default="asta",
                   choices=["zeroshot", "simpaug", "ist", "asta"])
    p.add_argument("--protocol", default="few_class",
                   choices=["iid", "few_class", "correlated", "blocked", "ood"])
    p.add_argument("--n-class-per-batch", type=int, default=4)
    p.add_argument("--concentration", type=float, default=0.1)
    p.add_argument("--ood-ratio", type=float, default=0.5)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--micro-batch", type=int, default=None)
    p.add_argument("--n-views", type=int, default=8)
    p.add_argument("--lr", type=float, default=None,
                   help="默认 ASTA 1e-6；IST/RN 按论文取值")
    p.add_argument("--pi", type=float, default=None,
                   help="PMA 的 π；默认 ASTA 0.9，IST ViT 用 0、RN 用 0.9")
    p.add_argument("--bank-size", type=int, default=10000)
    p.add_argument("--alpha", type=float, default=0.99)
    p.add_argument("--n-batches", type=int, default=None)
    p.add_argument("--max-samples", type=int, default=None,
                   help="子采样规模，控制实验时长")
    p.add_argument("--cache-dir", default=None)
    p.add_argument("--classname-file", default=None)
    p.add_argument("--out-dir", default="results/realistic")
    p.add_argument("--device", default="cuda")
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--num-threads", type=int, default=0,
                   help="PyTorch CPU 线程数；0=不限制。多项目共用机器时建议 4")
    p.add_argument("--clip-backend", default="auto",
                   choices=["auto", "clip", "open_clip"],
                   help="auto: 优先 openai/CLIP，失败回退 OpenCLIP；"
                        "复用已装 open_clip_torch 的环境时可用 open_clip")
    p.add_argument("--icg", action="store_true",
                   help="启用信息封闭度门控：按图同质性自适应回退聚合，修复细粒度传播崩溃")
    p.add_argument("--icg-h0", type=float, default=0.5)
    p.add_argument("--icg-tau", type=float, default=0.1)
    p.add_argument("--icg-mode", choices=["homo", "both"], default="both")
    p.add_argument("--icg-forward", action="store_true",
                   help="ICG 用旧正向门控(h高→信任传播)，默认用塌缩反向门控(h高→回退聚合)")
    return p.parse_args()


def _labels_of(ds, n: int | None = None) -> np.ndarray:
    """抽取数据集全部标签（HF 数据集走列访问，避免逐条解码图像）。

    支持 torch.utils.data.Subset（可嵌套）：先逐层剥壳拿到带列访问的底层
    dataset，再按从内到外的顺序还原索引，等价于 Subset 的嵌套 __getitem__。
    """
    indices_stack = []
    base = ds
    while isinstance(base, Subset):
        indices_stack.append(np.asarray(base.indices))
        base = base.dataset
    if hasattr(base, "ds"):
        base = base.ds
    key = "label"
    feats = getattr(base, "features", {})
    for k in ("label", "fine_label", "labels"):
        if k in feats:
            key = k
            break
    col = np.asarray(base[key])
    for idx in reversed(indices_stack):
        col = col[idx]
    if n is not None:
        col = col[:n]
    return col


def main():
    args = parse_args()
    set_seed(args.seed)
    limit_cpu_threads(args.num_threads)
    device = args.device if torch.cuda.is_available() or args.device == "cpu" else "cpu"

    arch_tag = args.arch.replace("/", "-")
    # tag 必须包含协议参数，否则少类 n=4/10/25、不同 concentration/ood_ratio
    # 会写到同一个 JSON 互相覆盖，导致实验结果被静默破坏。
    method_tag = args.method
    if args.icg:
        method_tag += "_icg_fwd" if args.icg_forward else "_icg"
    parts = [args.dataset, arch_tag, method_tag, args.protocol]
    if args.protocol == "few_class":
        parts.append(f"nc{args.n_class_per_batch}")
    elif args.protocol == "correlated":
        parts.append(f"c{args.concentration}")
    elif args.protocol == "ood":
        parts.append(f"ood{args.ood_dataset}_r{args.ood_ratio}")
    parts.append(f"seed{args.seed}")
    tag = "_".join(parts)
    log = Logger(os.path.join(args.out_dir, f"{tag}.log"))
    log.info(f"配置: {vars(args)}")

    tf = build_clip_preprocess(224)
    ds, classnames = build_dataset(args.dataset, tf, cache_dir=args.cache_dir)
    if not classnames:
        classnames = classnames_from_dataset(ds.ds)
    if args.dataset == "imagenet" and args.classname_file:
        classnames = load_imagenet_classnames(args.classname_file)

    if args.max_samples and args.max_samples < len(ds):
        ds = Subset(ds, list(range(args.max_samples)))

    labels = _labels_of(ds)
    log.info(f"数据集 {args.dataset}: {len(ds)} 样本, {len(classnames)} 类")

    # ---- OOD 部分 ----
    if args.protocol == "ood":
        if not args.ood_dataset:
            raise ValueError("--protocol ood 需要 --ood-dataset")
        ood_ds, _ = build_dataset(args.ood_dataset, tf, cache_dir=args.cache_dir)
        ood_ds.is_ood = True
        n_ood = min(len(ood_ds), int(len(ds) * args.ood_ratio / max(1 - args.ood_ratio, 1e-6)))
        ood_ds = Subset(ood_ds, list(range(n_ood)))
        ood_labels = _labels_of(ood_ds)
        # OOD 的标签无意义，统一置 0，只用于 is_ood 统计
        full = concat_datasets(ds, ood_ds)
        sampler = MixedOODStream(labels, np.zeros(len(ood_labels), dtype=np.int64),
                                 args.ood_ratio, args.batch_size, seed=args.seed)
        loader = DataLoader(full, batch_sampler=sampler, num_workers=args.num_workers,
                            pin_memory=True, collate_fn=collate_with_ood)
    else:
        if args.protocol == "iid":
            loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False,
                                num_workers=args.num_workers, pin_memory=True)
        elif args.protocol == "few_class":
            sampler = FewClassStream(labels, args.n_class_per_batch,
                                     args.batch_size, seed=args.seed)
            loader = DataLoader(ds, batch_sampler=sampler,
                                num_workers=args.num_workers, pin_memory=True)
        elif args.protocol == "correlated":
            sampler = CorrelatedStream(labels, args.batch_size,
                                       args.concentration, seed=args.seed)
            loader = DataLoader(ds, batch_sampler=sampler,
                                num_workers=args.num_workers, pin_memory=True)
        elif args.protocol == "blocked":
            sampler = BlockedStream(labels, args.batch_size, seed=args.seed)
            loader = DataLoader(ds, batch_sampler=sampler,
                                num_workers=args.num_workers, pin_memory=True)
        else:
            raise ValueError(args.protocol)

    model = CLIPWrapper(args.arch, classnames, templates="simple", device=device,
                backend=args.clip_backend)
    model.build_text_features()

    is_vit = args.arch.startswith("ViT")
    if args.method == "asta":
        default_lr, default_pi = 1e-6, 0.9
    else:
        default_lr = 1e-5 if is_vit else 1e-6
        default_pi = 0.0 if is_vit else 0.9
    lr = args.lr if args.lr is not None else default_lr
    pi = args.pi if args.pi is not None else default_pi

    cfg = TTAConfig(method=args.method, n_views=args.n_views,
                    batch_size=args.batch_size, micro_batch=args.micro_batch,
                    lr=lr, pi=pi,
                    bank_size=args.bank_size, alpha=args.alpha,
                    graph=default_graph_config(args.method),
                    icg=args.icg, icg_reverse=not args.icg_forward,
                    icg_h0=args.icg_h0, icg_tau=args.icg_tau,
                    icg_mode=args.icg_mode)
    trainer = TTATrainer(model, cfg, device=device, logger=log)
    simp_aug = TensorSimpAug(n_views=args.n_views, size=224, include_orig=True)

    out = trainer.run(loader, simp_aug, n_batches=args.n_batches)
    out.update({
        "dataset": args.dataset, "arch": args.arch, "seed": args.seed,
        "protocol": args.protocol, "n_class_per_batch": args.n_class_per_batch,
        "ood_ratio": args.ood_ratio if args.protocol == "ood" else 0.0,
    })
    path = os.path.join(args.out_dir, f"{tag}.json")
    save_json(out, path)
    log.info(f"结果: {out}")
    log.info(f"已写入 {path}")
    log.close()


if __name__ == "__main__":
    main()
