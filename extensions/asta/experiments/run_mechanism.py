"""机理验证实验：三条曲线方向是否与理论预测一致。

    ① 解离开无锚子空间的距离 d = ‖Y_u* − F·Y_u(0)‖  →  精度增益
       P2 预测：ASTA 的 d > 0 且与增益正相关；IST 的 d ≡ 0
    ② 批内真实类分布熵 / 缺席类数  →  Online−PLCA 的退化量
       推论 1.2 预测：IST 单调下降（类越少越差），ASTA 接近水平
    ③ 视图数 m  →  top-1 / ECE
       P3 预测：IST 的 ECE 随 m 恶化，ASTA 平坦

方向正确即构成理论背书，不要求强显著。

用法：
    python experiments/run_mechanism.py --dataset cifar100 --arch ViT-B/16 \
        --exp injection --n-batches 50
"""

from __future__ import annotations

import argparse
import os
import sys

import numpy as np
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from asta.aggregate import soft_aggregate
from asta.clip_model import CLIPWrapper
from asta.data import build_dataset, classnames_from_dataset, load_imagenet_classnames
from asta.graph import GraphConfig, build_affinity, build_anchored_affinity
from asta.backends import KNNBackend
from asta.metrics import ece
from asta.propagate import propagate_anchored, propagate_unanchored
from asta.transforms import TensorSimpAug, build_clip_preprocess
from asta.utils import Logger, limit_cpu_threads, save_json, set_seed


def parse_args():
    p = argparse.ArgumentParser(description="机理验证实验")
    p.add_argument("--dataset", default="cifar100")
    p.add_argument("--arch", default="ViT-B/16",
                   choices=["RN50", "RN101", "ViT-B/32", "ViT-B/16"])
    p.add_argument("--exp", default="injection",
                   choices=["injection", "class_density", "views"])
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--n-batches", type=int, default=50)
    p.add_argument("--n-views", type=int, default=8)
    p.add_argument("--view-list", default="1,2,4,8,16")
    p.add_argument("--class-buckets", default="2,4,8,16,32",
                   help="class_density 实验的每批类数档位")
    p.add_argument("--k", type=int, default=50)
    p.add_argument("--alpha", type=float, default=0.99)
    p.add_argument("--cache-dir", default=None)
    p.add_argument("--classname-file", default=None)
    p.add_argument("--out-dir", default="results/mechanism")
    p.add_argument("--device", default="cuda")
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--num-threads", type=int, default=0,
                   help="PyTorch CPU 线程数；0=不限制。多项目共用机器时建议 4")
    p.add_argument("--clip-backend", default="auto",
                   choices=["auto", "clip", "open_clip"],
                   help="auto: 优先 openai/CLIP，失败回退 OpenCLIP；"
                        "复用已装 open_clip_torch 的环境时可用 open_clip")
    return p.parse_args()


# --------------------------------------------------------------------------- #
@torch.no_grad()
def collect_feats(model, loader, simp_aug, n_batches, device, n_views=None):
    """前向一遍，收集原图特征、原图概率与多视图概率。"""
    feats, probs, labels, view_probs = [], [], [], []
    for i, batch in enumerate(loader):
        if i >= n_batches:
            break
        images, y = batch[0].to(device), batch[1].to(device)
        views = simp_aug(images)
        B, m = views.shape[0], views.shape[1]
        logits, f = model(views.reshape(B * m, *views.shape[2:]))
        logits = logits.view(B, m, -1)
        feats.append(f.view(B, m, -1)[:, 0].cpu())
        probs.append(torch.softmax(logits[:, 0], dim=-1).cpu())
        view_probs.append(torch.softmax(logits, dim=-1).cpu())
        labels.append(y.cpu())
    return (torch.cat(feats), torch.cat(probs),
            torch.cat(labels), torch.cat(view_probs))


def exp_injection(args, model, loader, device, log):
    """① 注入项范数 vs 精度增益。"""
    simp_aug = TensorSimpAug(n_views=args.n_views, size=224, include_orig=True)
    X, P, y, _ = collect_feats(model, loader, simp_aug, args.n_batches, device)
    n = X.shape[0]
    log.info(f"收集 {n} 个样本特征")

    backend = KNNBackend(device=str(device))
    cfg = GraphConfig(k=args.k, metric="ip", normalize=True, mutual=True,
                      csls=True, precision="fp32")
    anchors = model.anchor_features(X, match_scale=False)
    blocks = build_anchored_affinity(X, anchors, cfg, backend)
    Y_l = torch.eye(model.n_class, device=X.device)

    zs_pred = P.argmax(-1)
    zs_acc = (zs_pred == y).float().mean().item()

    rows = []
    for w in [0.0, 0.25, 0.5, 1.0, 2.0, 4.0]:
        Y_star, inj = propagate_anchored(
            blocks["S_uu"], blocks["S_ul"], P, Y_l, alpha=args.alpha,
            anchor_weight=w, maxiter=50, return_injection=True,
        )
        acc = (Y_star.argmax(-1) == y).float().mean().item()
        d = float((Y_star - propagate_unanchored(
            blocks["S_uu"], P, alpha=args.alpha, maxiter=50)).norm().item())
        rows.append({
            "anchor_weight": w,
            "acc": acc,
            "gain_vs_zeroshot": acc - zs_acc,
            "injection_norm": float(inj.norm().item()),
            "closure_distance": d,
        })
        log.info(f"w={w}: acc={acc:.4f} 增益={acc - zs_acc:+.4f} d={d:.4f}")

    # 无锚对照：d ≡ 0
    Y_p1 = propagate_unanchored(blocks["S_uu"], P, alpha=args.alpha, maxiter=50)
    p1_acc = (Y_p1.argmax(-1) == y).float().mean().item()
    log.info(f"P1（无锚）: acc={p1_acc:.4f} 增益={p1_acc - zs_acc:+.4f}")

    out = {
        "exp": "injection",
        "zeroshot_acc": zs_acc,
        "p1_unanchored_acc": p1_acc,
        "p1_gain": p1_acc - zs_acc,
        "rows": rows,
    }
    # 相关性（Pearson）
    if len(rows) > 2:
        d_arr = np.array([r["closure_distance"] for r in rows])
        g_arr = np.array([r["gain_vs_zeroshot"] for r in rows])
        if d_arr.std() > 0 and g_arr.std() > 0:
            out["pearson_r"] = float(np.corrcoef(d_arr, g_arr)[0, 1])
            log.info(f"d 与增益的 Pearson r = {out['pearson_r']:.3f}")
    return out


def exp_class_density(args, model, loader, device, log):
    """② 批内类分布熵 / 缺席类数 → 无锚传播的退化量。"""
    simp_aug = TensorSimpAug(n_views=args.n_views, size=224, include_orig=True)
    X, P, y, _ = collect_feats(model, loader, simp_aug, args.n_batches, device)
    backend = KNNBackend(device=str(device))
    cfg = GraphConfig(k=args.k, metric="ip", normalize=True, precision="fp32")
    Wn, _ = build_affinity(X, cfg, backend)

    Y_p1 = propagate_unanchored(Wn, P, alpha=args.alpha, maxiter=50)
    zs_acc = (P.argmax(-1) == y).float().mean().item()
    p1_acc = (Y_p1.argmax(-1) == y).float().mean().item()

    buckets = [int(v) for v in args.class_buckets.split(",")]
    rng = np.random.default_rng(args.seed)
    rows = []
    for n_cls in buckets:
        accs, ents, missing = [], [], []
        n_trials = 20
        for _ in range(n_trials):
            # 构造一个只含 n_cls 个类的子集
            classes = rng.choice(model.n_class, min(n_cls, model.n_class),
                                 replace=False)
            mask = torch.zeros(len(y), dtype=torch.bool)
            for c in classes:
                mask |= (y == int(c))
            if mask.sum() < 10:
                continue
            idx = mask.nonzero().flatten()
            sub_p1 = Y_p1[idx]
            sub_p = P[idx]
            sub_y = y[idx]
            # 无锚传播在该子集上的精度（批内真实类分布受限）
            accs.append((sub_p1.argmax(-1) == sub_y).float().mean().item())
            # 批内预测分布的熵
            mean_p = sub_p.mean(0)
            ent = -(mean_p * torch.log(mean_p.clamp_min(1e-12))).sum().item()
            ents.append(ent)
            # 缺席类数：模型预测中出现、但子集里没有的类
            pred_cls = set(sub_p.argmax(-1).unique().tolist())
            true_cls = set(sub_y.unique().tolist())
            missing.append(len(pred_cls - true_cls))
        rows.append({
            "n_class_per_batch": n_cls,
            "p1_acc": float(np.mean(accs)) if accs else float("nan"),
            "pred_entropy": float(np.mean(ents)) if ents else float("nan"),
            "absent_classes": float(np.mean(missing)) if missing else float("nan"),
        })
        log.info(f"每批 {n_cls} 类: PLCA={rows[-1]['p1_acc']:.4f} "
                 f"熵={rows[-1]['pred_entropy']:.3f} 缺席类={rows[-1]['absent_classes']:.1f}")

    return {"exp": "class_density", "zeroshot_acc": zs_acc,
            "p1_full_acc": p1_acc, "rows": rows}


def exp_views(args, model, loader, device, log):
    """③ 视图数 m → top-1 与 ECE（验证 P3 极值置信偏置）。"""
    view_list = [int(v) for v in args.view_list.split(",")]
    zs_tf = build_clip_preprocess(224)
    rows = []
    for m in view_list:
        simp_aug = TensorSimpAug(n_views=m, size=224, include_orig=True)
        _, _, y, vp = collect_feats(model, loader, simp_aug, args.n_batches,
                                    device)
        B = vp.shape[0]
        # IST：NMS 极值聚合
        nms_pred = vp.reshape(B, -1).max(dim=1).values
        nms_cls = (vp.max(dim=1).values.argmax(dim=1))
        nms_probs = torch.zeros(B, model.n_class)
        nms_probs[torch.arange(B), nms_cls] = 1.0
        # ASTA：极值校正软聚合
        soft_probs = torch.stack([soft_aggregate(vp[i]) for i in range(B)])

        rows.append({
            "n_views": m,
            "ist_top1": float((nms_cls == y).float().mean().item()),
            "ist_ece": float(ece(nms_probs, y)),
            "asta_top1": float((soft_probs.argmax(-1) == y).float().mean().item()),
            "asta_ece": float(ece(soft_probs, y)),
            "ist_conf": float(nms_pred.mean().item()),
            "asta_conf": float(soft_probs.max(-1).values.mean().item()),
        })
        log.info(f"m={m}: IST top1={rows[-1]['ist_top1']:.4f} ECE={rows[-1]['ist_ece']:.4f} "
                 f"| ASTA top1={rows[-1]['asta_top1']:.4f} ECE={rows[-1]['asta_ece']:.4f}")
    return {"exp": "views", "rows": rows}


def main():
    args = parse_args()
    set_seed(args.seed)
    limit_cpu_threads(args.num_threads)
    device = args.device if torch.cuda.is_available() or args.device == "cpu" else "cpu"

    arch_tag = args.arch.replace("/", "-")
    tag = f"{args.dataset}_{arch_tag}_{args.exp}_seed{args.seed}"
    log = Logger(os.path.join(args.out_dir, f"{tag}.log"))
    log.info(f"配置: {vars(args)}")

    tf = build_clip_preprocess(224)
    ds, classnames = build_dataset(args.dataset, tf, cache_dir=args.cache_dir)
    if not classnames:
        classnames = classnames_from_dataset(ds.ds)
    if args.dataset == "imagenet" and args.classname_file:
        classnames = load_imagenet_classnames(args.classname_file)

    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False,
                        num_workers=args.num_workers, pin_memory=True)
    model = CLIPWrapper(args.arch, classnames, templates="simple", device=device,
                backend=args.clip_backend)
    model.build_text_features()
    model.train(False)

    if args.exp == "injection":
        out = exp_injection(args, model, loader, device, log)
    elif args.exp == "class_density":
        out = exp_class_density(args, model, loader, device, log)
    else:
        out = exp_views(args, model, loader, device, log)

    out.update({"dataset": args.dataset, "arch": args.arch, "seed": args.seed})
    path = os.path.join(args.out_dir, f"{tag}.json")
    save_json(out, path)
    log.info(f"已写入 {path}")
    log.close()


if __name__ == "__main__":
    main()
