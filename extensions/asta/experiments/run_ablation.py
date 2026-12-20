"""消融实验：逐个关掉 ASTA 的模块，验证每个模块的独立贡献。

消融项（对应 M1 / M2 / M3 与复现发现）：
    no_anchor        关闭文本锚（退化为 P1 无锚传播）
    no_soft          关闭软聚合，改回 NMS 极值硬标签
    no_prior         关闭显式类先验 π̂ 校正
    no_view_weight   关闭视图可靠性加权
    no_pma_adapt     PMA 退回固定 π
    gamma            亲和幂次锐化 γ ∈ {1, 2, 3, 5}（官方未披露，默认 3）
    precision        图与标签精度 fp16 vs fp32（官方全 fp16）
    solver           cg / iterative / scipy
    bank_entries     orig vs all（原图 vs 原图+视图入库）

用法：
    python experiments/run_ablation.py --dataset cars --arch ViT-B/16 \
        --ablation gamma --values 1,2,3,5
"""

from __future__ import annotations

import argparse
import copy
import os
import sys

import torch
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from asta.clip_model import CLIPWrapper
from asta.data import build_dataset, classnames_from_dataset, load_imagenet_classnames
from asta.trainer import TTAConfig, TTATrainer, default_graph_config
from asta.transforms import TensorSimpAug, build_clip_preprocess
from asta.utils import Logger, limit_cpu_threads, save_json, set_seed


def parse_args():
    p = argparse.ArgumentParser(description="ASTA 消融实验")
    p.add_argument("--dataset", default="cars")
    p.add_argument("--arch", default="ViT-B/16",
                   choices=["RN50", "RN101", "ViT-B/32", "ViT-B/16"])
    p.add_argument("--method", default="asta", choices=["ist", "asta"])
    p.add_argument("--ablation", required=True)
    p.add_argument("--values", default="", help="逗号分隔的取值；留空则用内置档位")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--micro-batch", type=int, default=None)
    p.add_argument("--n-views", type=int, default=8)
    p.add_argument("--n-batches", type=int, default=None)
    p.add_argument("--bank-size", type=int, default=10000)
    p.add_argument("--alpha", type=float, default=0.99)
    p.add_argument("--lr", type=float, default=None,
                   help="默认 ASTA 1e-6；IST/RN 按论文取值")
    p.add_argument("--pi", type=float, default=None,
                   help="PMA 的 π；默认 ASTA 0.9，IST ViT 用 0、RN 用 0.9")
    p.add_argument("--cache-dir", default=None)
    p.add_argument("--classname-file", default=None)
    p.add_argument("--out-dir", default="results/ablation")
    p.add_argument("--device", default="cuda")
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--num-threads", type=int, default=0,
                   help="PyTorch CPU 线程数；0=不限制。多项目共用机器时建议 4")
    p.add_argument("--clip-backend", default="auto",
                   choices=["auto", "clip", "open_clip"],
                   help="auto: 优先 openai/CLIP，失败回退 OpenCLIP；"
                        "复用已装 open_clip_torch 的环境时可用 open_clip")
    return p.parse_args()


# 内置默认档位
DEFAULT_VALUES = {
    "gamma": ["1", "2", "3", "5"],
    "precision": ["fp16", "fp32"],
    "solver": ["cg", "iterative", "scipy"],
    "bank_entries": ["orig", "all"],
    "no_anchor": ["0", "1"],
    "no_soft": ["0", "1"],
    "no_prior": ["0", "1"],
    "no_view_weight": ["0", "1"],
    "no_pma_adapt": ["0", "1"],
    "n_views": ["1", "2", "4", "8", "16"],
    "alpha": ["0.9", "0.95", "0.99"],
    "k": ["10", "25", "50", "100"],
    "anchor_ratio": ["0.1", "0.25", "0.5", "1.0"],
    "resolve_every": ["1", "2", "5", "10"],
}


def apply_ablation(cfg: TTAConfig, name: str, value: str) -> None:
    """把消融项写入配置。"""
    v = value.strip()
    if name == "gamma":
        cfg.graph.gamma = float(v)
    elif name == "precision":
        cfg.graph.precision = v
    elif name == "solver":
        cfg.solver = v
    elif name == "bank_entries":
        cfg.bank_entries = v
    elif name == "k":
        cfg.graph.k = int(v)
    elif name == "alpha":
        cfg.alpha = float(v)
    elif name == "anchor_ratio":
        cfg.anchor_ratio = float(v)
    elif name == "resolve_every":
        cfg.resolve_every = int(v)
    elif name == "n_views":
        cfg.n_views = int(v)
    elif name == "no_anchor":
        on = v == "1"
        cfg.anchor_adaptive = not on
        cfg.anchor_weight = 0.0 if on else 1.0
        cfg.anchor_w_min = 0.0 if on else 0.05
        cfg.anchor_w_max = 0.0 if on else 5.0
    elif name == "no_soft":
        # 关掉软聚合：把 M2 的输出压成硬标签（temperature→0 近似 argmax）
        on = v == "1"
        cfg.aggregate_temp = 0.02 if on else 1.0
        cfg.bias_strength = 0.0 if on else 1.0
    elif name == "no_prior":
        cfg.class_prior_strength = 0.0 if v == "1" else 1.0
    elif name == "no_view_weight":
        cfg.use_view_weight = v != "1"
    elif name == "no_pma_adapt":
        cfg.pma_mode = "fixed" if v == "1" else "adaptive"
    else:
        raise ValueError(f"未知消融项 {name}，可选 {list(DEFAULT_VALUES)}")


def main():
    args = parse_args()
    arch_tag = args.arch.replace("/", "-")
    device = args.device if torch.cuda.is_available() or args.device == "cpu" else "cpu"

    values = ([v for v in args.values.split(",") if v.strip()]
              if args.values else DEFAULT_VALUES.get(args.ablation, []))
    if not values:
        raise ValueError(f"消融项 {args.ablation} 没有默认档位，请用 --values 指定")

    log = Logger(os.path.join(args.out_dir,
                              f"{args.dataset}_{arch_tag}_{args.ablation}.log"))
    log.info(f"消融 {args.ablation} ∈ {values}")

    tf = build_clip_preprocess(224)
    ds, classnames = build_dataset(args.dataset, tf, cache_dir=args.cache_dir)
    if not classnames:
        classnames = classnames_from_dataset(ds.ds)
    if args.dataset == "imagenet" and args.classname_file:
        classnames = load_imagenet_classnames(args.classname_file)

    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False,
                        num_workers=args.num_workers, pin_memory=True)

    is_vit = args.arch.startswith("ViT")
    if args.method == "asta":
        default_lr, default_pi = 1e-6, 0.9
    else:
        default_lr = 1e-5 if is_vit else 1e-6
        default_pi = 0.0 if is_vit else 0.9
    lr = args.lr if args.lr is not None else default_lr
    pi = args.pi if args.pi is not None else default_pi
    limit_cpu_threads(args.num_threads)

    results = []
    for v in values:
        set_seed(args.seed)
        model = CLIPWrapper(args.arch, classnames, templates="simple", device=device,
                backend=args.clip_backend)
        model.build_text_features()

        cfg = TTAConfig(method=args.method, n_views=args.n_views,
                        batch_size=args.batch_size, micro_batch=args.micro_batch,
                        lr=lr, pi=pi,
                        bank_size=args.bank_size, alpha=args.alpha,
                        graph=copy.deepcopy(default_graph_config(args.method)))
        if args.method == "asta":
            cfg.pma_mode = "adaptive"
        apply_ablation(cfg, args.ablation, v)

        trainer = TTATrainer(model, cfg, device=device, logger=log)
        simp_aug = TensorSimpAug(n_views=cfg.n_views, size=224, include_orig=True)

        out = trainer.run(loader, simp_aug, n_batches=args.n_batches, log_every=50)
        out["ablation"] = args.ablation
        out["value"] = v
        results.append(out)
        log.info(f"[{args.ablation}={v}] top1={out.get('top1'):.4f} "
                 f"ece={out.get('ece'):.4f} {out.get('img_per_s')} img/s")

        del trainer, model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    path = os.path.join(args.out_dir,
                        f"{args.dataset}_{arch_tag}_{args.ablation}.json")
    save_json({"dataset": args.dataset, "arch": args.arch,
               "ablation": args.ablation, "results": results}, path)
    log.info(f"已写入 {path}")
    log.close()


if __name__ == "__main__":
    main()
