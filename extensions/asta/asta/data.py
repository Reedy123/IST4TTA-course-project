"""数据集与数据流。

论文评测的是 CIFAR10 / CIFAR100 / Food101 / Stanford Cars / ImageNet 的
**原始 test/val 集**（CIFAR 的分布偏移来自低分辨率 resize，不是 corruption），
因此这里不加载 -C 版本。

除标准 i.i.d. 流之外，还提供三种现实协议（论文核心卖点之一）：

    - `FewClassStream`   每个 batch 只含少量类（StatA 的 Very Low / Low / Medium）
    - `CorrelatedStream`  时间相关流（Dirichlet 转移，样本顺序有局部相关性）
    - `BlockedStream`    类别分块流（同类样本连续出现）
    - OOD 混入           在 batch 中按比例掺入其它数据集样本，并给出 is_ood 标记
"""

from __future__ import annotations

import os

import numpy as np
import torch
from torch.utils.data import Dataset, Sampler


# --------------------------------------------------------------------------- #
# 类别名
# --------------------------------------------------------------------------- #
CIFAR10_CLASSES = [
    "airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck",
]

CIFAR100_CLASSES = [
    "apple", "aquarium fish", "baby", "bear", "beaver", "bed", "bee", "beetle",
    "bicycle", "bottle", "bowl", "boy", "bridge", "bus", "butterfly", "camel",
    "can", "castle", "caterpillar", "cattle", "chair", "chimpanzee", "clock",
    "cloud", "cockroach", "couch", "crab", "crocodile", "cup", "dinosaur",
    "dolphin", "elephant", "flatfish", "forest", "fox", "girl", "hamster",
    "house", "kangaroo", "keyboard", "lamp", "lawn mower", "leopard", "lion",
    "lizard", "lobster", "man", "maple tree", "motorcycle", "mountain", "mouse",
    "mushroom", "oak tree", "orange", "orchid", "otter", "palm tree", "pear",
    "pickup truck", "pine tree", "plain", "plate", "poppy", "porcupine",
    "possum", "rabbit", "raccoon", "ray", "road", "rocket", "rose", "sea",
    "seal", "shark", "shrew", "skunk", "skyscraper", "snail", "snake", "spider",
    "squirrel", "streetcar", "sunflower", "sweet pepper", "table", "tank",
    "telephone", "television", "tiger", "tractor", "train", "trout", "tulip",
    "turtle", "wardrobe", "whale", "willow tree", "wolf", "woman", "worm",
]


def load_imagenet_classnames(path: str | None = None) -> list[str]:
    """读取 ImageNet-1k 的 1000 个类别名。

    优先读本地 `imagenet_classes.txt`（每行一个类名，下标即类别 id）；
    否则从 openai/CLIP 自带的 `imagenet_classes` 列表取。
    """
    if path:
        with open(path, encoding="utf-8") as f:
            return [l.strip() for l in f if l.strip()]
    try:
        import clip
        return list(clip.imagenet_classes)
    except Exception:
        pass
    try:
        from open_clip import IMAGENET_CLASSNAMES
        return list(IMAGENET_CLASSNAMES)
    except Exception as exc:  # pragma: no cover
        raise RuntimeError(
            "无法获取 ImageNet 类别名，请用 --classname-file 指定一个每行一个类名的文本文件"
        ) from exc


# --------------------------------------------------------------------------- #
# 数据集封装
# --------------------------------------------------------------------------- #
class HFDatasetWrapper(Dataset):
    """把 HuggingFace Dataset 包装成 (image_tensor, label, is_ood)。"""

    def __init__(self, hf_ds, transform, image_key: str = "image",
                 label_key: str = "label", is_ood: bool = False):
        self.ds = hf_ds
        self.transform = transform
        # HF 数据集的图像列名并不统一：cifar10/cifar100 是 img，
        # food101/cars/imagenet 是 image。优先使用调用方指定的键，缺失时
        # 根据 column_names 自动选择，避免把字段映射错误推迟到 DataLoader worker。
        columns = getattr(hf_ds, "column_names", None)
        if columns and image_key not in columns:
            for candidate in ("image", "img"):
                if candidate in columns:
                    image_key = candidate
                    break
            else:
                raise ValueError(
                    f"数据集中找不到图像列 {image_key!r}；现有列: {columns}"
                )
        self.image_key = image_key
        self.label_key = label_key
        self.is_ood = is_ood

    def __len__(self) -> int:
        return len(self.ds)

    def __getitem__(self, idx: int):
        item = self.ds[idx]
        img = item[self.image_key]
        if img.mode != "RGB":
            img = img.convert("RGB")
        return self.transform(img), int(item[self.label_key]), int(self.is_ood)


def _hf_cache_roots(cache_dir: str | None) -> list:
    """返回可能存放 HF parquet 的缓存根目录。"""
    from pathlib import Path

    roots = []
    if cache_dir:
        roots.append(Path(cache_dir))
    home = os.environ.get("HF_HOME")
    if home:
        roots.append(Path(home) / "hub")
    roots.append(Path.home() / ".cache" / "huggingface" / "hub")
    # 去重且只保留存在的
    seen, out = set(), []
    for r in roots:
        if r not in seen and r.exists():
            seen.add(r)
            out.append(r)
    return out


def _find_cached_parquet(repo: str, split: str, cache_dir: str | None) -> list:
    """在 HF 缓存中查找指定 split 的 parquet 文件列表，找不到返回 []。

    兼容两种布局：
      1) hub 布局: datasets--<owner>--<name>/snapshots/<rev>/data/<split>-*.parquet
      2) 平铺布局: <任意目录>/<split>-*.parquet
    """
    import glob

    repo_dir = "datasets--" + repo.replace("/", "--")
    pattern = f"{split}-*.parquet"
    roots = _hf_cache_roots(cache_dir)

    def collect(sub_patterns):
        out = []
        for root in roots:
            for sp in sub_patterns:
                for p in glob.glob(str(root / sp)):
                    ap = os.path.abspath(p)
                    if ap not in out and os.path.isfile(ap) and os.path.getsize(ap) > 0:
                        out.append(ap)
        return sorted(out)

    # 1) 精确匹配本仓库的 snapshots 布局
    exact = collect([
        f"{repo_dir}/snapshots/*/data/{pattern}",
        f"{repo_dir}/snapshots/*/{pattern}",
    ])
    if exact:
        return exact
    # 2) 找不到才回退宽泛搜索（例如用户把 parquet 直接放在某个目录）
    return collect([f"**/{pattern}"])


def _load_parquet(paths: list):
    """从本地 parquet 文件列表构造 Dataset（零网络）。"""
    from datasets import Dataset
    from functools import reduce

    # datasets 提供 from_parquet，支持多分片
    try:
        return Dataset.from_parquet(paths)
    except TypeError:
        # 老版本 datasets 的 from_parquet 只接受单文件，逐个读后拼接
        from datasets import concatenate_datasets
        parts = [Dataset.from_parquet(p) for p in paths]
        return reduce(concatenate_datasets, parts)


def load_dataset_cached(repo: str, *, split: str | None = None,
                        cache_dir: str | None = None, retries: int = 6,
                        **kwargs):
    """离线优先地加载 HF 数据集：命中缓存时零网络调用。

    hf-mirror 等镜像的 `/api/datasets/.../resolve/<rev>` 端点常返回 429，
    即使数据已完整缓存，`datasets` 仍会先访问该端点校验 revision 而抛异常。
    这里先以 `HF_DATASETS_OFFLINE=1` 读取缓存（完全不联网），只有缓存缺失
    才回退在线并带指数退避重试。函数结束后恢复原环境变量，不污染全局。

    Args:
        repo: HF 数据集名，如 ``tanganke/stanford_cars``。
        split: 数据 split。
        cache_dir: 缓存目录，None 表示 HF 默认。
        retries: 在线回退的重试次数。
        **kwargs: 透传给 ``datasets.load_dataset``（如 trust_remote_code）。
    """
    import time
    from datasets import load_dataset

    keys = ("HF_DATASETS_OFFLINE", "HF_HUB_OFFLINE")

    def _try(offline: bool):
        saved = {k: os.environ.get(k) for k in keys}
        try:
            os.environ["HF_DATASETS_OFFLINE"] = "1" if offline else "0"
            os.environ["HF_HUB_OFFLINE"] = "1" if offline else "0"
            return load_dataset(repo, split=split, cache_dir=cache_dir, **kwargs)
        finally:
            for k, v in saved.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v

    # 1) 先离线：数据已缓存时瞬间命中，且不会撞镜像 API 的 429
    try:
        return _try(True)
    except Exception as e_off:  # noqa: BLE001 - 缓存缺失/不完整都回退在线
        last = e_off

    # 2) 缓存缺失或不完整：回退在线下载，网络抖动/429 时退避重试
    for attempt in range(1, max(1, retries) + 1):
        try:
            return _try(False)
        except Exception as e:  # noqa: BLE001
            last = e
            if attempt < retries:
                time.sleep(min(30, 3 * attempt))
    raise last


def build_dataset(name: str, transform, root: str | None = None,
                  split: str | None = None, cache_dir: str | None = None):
    """返回 (Dataset, classnames)。

    支持：
        cifar10 / cifar100 / food101 / cars / imagenet
    数据来源默认走 HuggingFace `datasets`，本地已下载则直接命中缓存。
    """
    name = name.lower()
    if name == "cifar10":
        ds = load_dataset_cached("cifar10", split=split or "test", cache_dir=cache_dir)
        return HFDatasetWrapper(ds, transform, image_key="img"), CIFAR10_CLASSES
    if name == "cifar100":
        ds = load_dataset_cached("cifar100", split=split or "test", cache_dir=cache_dir)
        return HFDatasetWrapper(ds, transform, image_key="img", label_key="fine_label"), CIFAR100_CLASSES
    if name == "food101":
        # load_dataset("food101", split="validation") 首次加载会下载全部 8 个
        # train 分片（~3.8GB）再选 validation，非稳定网络下极易卡死。优先从
        # prefetch_food101.py 下好的 3 个 validation parquet 本地直读（零网络）。
        split_name = split or "validation"
        local = _find_cached_parquet("food101", split_name, cache_dir)
        if local:
            ds = _load_parquet(local)
            return HFDatasetWrapper(ds, transform), None
        ds = load_dataset_cached("food101", split=split_name, cache_dir=cache_dir)
        return HFDatasetWrapper(ds, transform), None
    if name in ("cars", "stanford_cars"):
        # 优先从本地缓存的 parquet 直接读：tanganke/stanford_cars 把 11 种
        # split 塞在一个库里，load_dataset 会触发全部分割的生成并撞 429。
        # prefetch_cars.py 已把 test 的两个 parquet 下到 HF hub 缓存。
        split_name = split or "test"
        local = _find_cached_parquet("tanganke/stanford_cars", split_name, cache_dir)
        if local:
            ds = _load_parquet(local)
            return HFDatasetWrapper(ds, transform), None
        ds = load_dataset_cached("tanganke/stanford_cars", split=split_name,
                                 cache_dir=cache_dir)
        return HFDatasetWrapper(ds, transform), None
    if name in ("imagenet", "imagenet1k"):
        ds = load_dataset_cached("imagenet-1k", split=split or "validation",
                                 cache_dir=cache_dir, trust_remote_code=True)
        return HFDatasetWrapper(ds, transform), None
    raise ValueError(f"未知数据集 {name}")


def classnames_from_dataset(ds) -> list[str]:
    """从 HF Dataset 的 ClassLabel 特征里取类别名（顺序即类别 id）。"""
    feats = getattr(ds, "features", None)
    if feats is None:
        return []
    for key in ("label", "fine_label", "labels"):
        if key in feats and hasattr(feats[key], "names"):
            return list(feats[key].names)
    return []


# --------------------------------------------------------------------------- #
# 现实协议采样器
# --------------------------------------------------------------------------- #
class FewClassStream(Sampler):
    """每个 batch 只含少量类的数据流。

    做法：把样本按类别分桶，每一步随机挑 `n_class_per_batch` 个类，
    从这些类的桶里各取若干样本凑满 batch。类数越少，批内类分布越集中，
    IST 的 `dim=0` 双向 CE 与 `y/y.sum()` 隐式拉平的冲突越严重。

    Args:
        labels: 全量标签数组
        n_class_per_batch: 每批有效类数（1-4 = Very Low, 2-10 = Low, 5-25 = Medium）
        batch_size: 批大小
        seed: 随机种子
        drop_last: 是否丢弃不足一批的尾部
        allow_repeat: 类内样本不足配额时是否循环取样。
            **协议的核心约束是「每批类数」，不是「每样本恰好出现一次」。**
            ImageNet val 每类只有 50 个样本，n_class_per_batch=1 且 batch_size=64 时
            单类凑不满一批，必须允许类内循环才能满足类数约束，因此默认开启。
            设为 False 时不重复取样，但类池耗尽后流会提前结束。
    """

    def __init__(self, labels, n_class_per_batch: int, batch_size: int,
                 seed: int = 0, drop_last: bool = True, allow_repeat: bool = True):
        self.labels = np.asarray(labels)
        self.n_class = int(n_class_per_batch)
        self.batch_size = int(batch_size)
        self.seed = int(seed)
        self.drop_last = drop_last
        self.allow_repeat = allow_repeat

        self.buckets: dict[int, np.ndarray] = {}
        for c in np.unique(self.labels):
            self.buckets[int(c)] = np.where(self.labels == c)[0]
        self.all_classes = sorted(self.buckets)
        if self.n_class < 1:
            raise ValueError(f"n_class_per_batch 必须 >= 1，收到 {self.n_class}")

    def __iter__(self):
        rng = np.random.default_rng(self.seed)
        pools = {c: list(rng.permutation(idx)) for c, idx in self.buckets.items()}
        n_total = len(self.labels)
        emitted = 0

        while emitted < n_total:
            avail = [c for c in self.all_classes if pools[c]]
            if not avail:
                if not self.allow_repeat:
                    break
                # 全部类池耗尽：整体重新洗牌（样本可重复出现，但批内类数约束仍成立）
                pools = {c: list(rng.permutation(idx))
                         for c, idx in self.buckets.items()}
                avail = self.all_classes
            elif self.allow_repeat and len(avail) < self.n_class:
                # 部分类池已耗尽：只补这些类，保证本批仍能凑满 n_class 个类
                for c in self.all_classes:
                    if not pools[c]:
                        pools[c] = list(rng.permutation(self.buckets[c]))
                avail = self.all_classes

            n_chosen = min(self.n_class, len(avail))
            chosen = list(rng.choice(avail, n_chosen, replace=False))

            # 把 batch_size 精确分配给选中的类，保证「每批恰好 n_class 类」且批大小满
            # （不能简单用 batch_size // n_class：10 类 × 6 = 60 < 64 会永远凑不满）
            quotas = [self.batch_size // n_chosen] * n_chosen
            for i in range(self.batch_size % n_chosen):
                quotas[i] += 1

            batch: list[int] = []
            short = 0
            for c, q in zip(chosen, quotas):
                take = min(q, len(pools[c]))
                batch.extend(pools[c][:take])
                del pools[c][:take]
                short += q - take

            # 类内样本不足配额：类内循环补齐（不引入新类）
            if short > 0 and self.allow_repeat:
                for c in chosen:
                    if short <= 0:
                        break
                    got: list[int] = []
                    while len(got) < short:
                        refilled = list(rng.permutation(self.buckets[c]))
                        got.extend(refilled[: short - len(got)])
                    batch.extend(got)
                    short = 0

            # 仍不足（allow_repeat=False）：从本批已选中的其它类补位
            if short > 0:
                for c in chosen:
                    if short <= 0:
                        break
                    take = min(short, len(pools[c]))
                    if take > 0:
                        batch.extend(pools[c][:take])
                        del pools[c][:take]
                        short -= take

            if len(batch) < self.batch_size and self.drop_last:
                break
            if not batch:
                break
            rng.shuffle(batch)
            emitted += len(batch)
            yield batch

        if not self.drop_last:
            tail = [i for c in self.all_classes for i in pools[c]]
            # 尾部按 batch_size 切块产出，不一次性吐出一个超大 batch
            while len(tail) >= self.batch_size:
                chunk, tail = tail[: self.batch_size], tail[self.batch_size:]
                rng.shuffle(chunk)
                yield chunk
            if tail:
                rng.shuffle(tail)
                yield tail

    def __len__(self):
        n = len(self.labels)
        return n // self.batch_size if self.drop_last else (n + self.batch_size - 1) // self.batch_size


class BlockedStream(Sampler):
    """类别分块流：同一类的样本连续出现，再切换到下一类。"""

    def __init__(self, labels, batch_size: int, seed: int = 0):
        self.labels = np.asarray(labels)
        self.batch_size = int(batch_size)
        self.seed = int(seed)

    def __iter__(self):
        rng = np.random.default_rng(self.seed)
        order = []
        for c in np.unique(self.labels):
            idx = np.where(self.labels == c)[0]
            order.extend(rng.permutation(idx).tolist())
        for s in range(0, len(order), self.batch_size):
            yield order[s: s + self.batch_size]

    def __len__(self):
        return (len(self.labels) + self.batch_size - 1) // self.batch_size


class CorrelatedStream(Sampler):
    """时间相关流：类别分布按 Dirichlet 转移矩阵演化，样本顺序存在局部相关性。

    与 i.i.d. 流的区别：当前 batch 的类分布强烈依赖上一批，模拟真实场景中
    「一段路上全是车、下一段全是行人」这类分布漂移。

    实现要点：转移在**批级别**发生（每批走一步马尔可夫链），批内样本从当前
    类分布中采样。若每个样本走一步，64 步后链已混合到平稳分布，时间相关性消失。

    Args:
        concentration: Dirichlet 浓度，越小则类分布越集中、相关性越强
    """

    def __init__(self, labels, batch_size: int, concentration: float = 0.1,
                 seed: int = 0):
        self.labels = np.asarray(labels)
        self.batch_size = int(batch_size)
        self.conc = float(concentration)
        self.seed = int(seed)
        self.classes = np.unique(self.labels)
        self.buckets = {int(c): np.where(self.labels == c)[0] for c in self.classes}

    def __iter__(self):
        rng = np.random.default_rng(self.seed)
        n_cls = len(self.classes)
        # 转移矩阵：行和为 1，conc 越小转移越「确定」（下一批的类分布贴近当前类）
        trans = rng.dirichlet(np.full(n_cls, self.conc), size=n_cls)
        pools = {int(c): rng.permutation(self.buckets[int(c)]) for c in self.classes}
        ptr = {int(c): 0 for c in self.classes}

        n_total = len(self.labels)
        emitted = 0
        state = int(rng.integers(n_cls))
        while emitted < n_total:
            # 批级转移：从当前状态采样出本批的类分布
            dist = trans[state]
            size = min(self.batch_size, n_total - emitted)
            if size <= 0:
                break
            # 批内至少包含主导类，其余按 dist 采样，保证批内类数确实受限
            cls_ids = rng.choice(n_cls, size=size, p=dist)
            batch = []
            for ci in cls_ids:
                c = int(self.classes[ci])
                pool = pools[c]
                if ptr[c] >= len(pool):
                    pools[c] = rng.permutation(self.buckets[c])
                    ptr[c] = 0
                    pool = pools[c]
                batch.append(int(pool[ptr[c]]))
                ptr[c] += 1
            # 下一批的状态取本批的主导类
            state = int(np.bincount(cls_ids, minlength=n_cls).argmax())
            emitted += len(batch)
            yield batch

    def __len__(self):
        return (len(self.labels) + self.batch_size - 1) // self.batch_size


class MixedOODStream(Sampler):
    """在 ID 流中按比例混入 OOD 样本。

    Args:
        id_labels / ood_labels: 两部分的标签数组
        ood_ratio: OOD 样本比例
        batch_size: 批大小
    产出 batch 中 ID 样本在前、OOD 样本在后，由 collate 后的 is_ood 字段区分。
    """

    def __init__(self, id_labels, ood_labels, ood_ratio: float, batch_size: int,
                 seed: int = 0):
        self.id_labels = np.asarray(id_labels)
        self.ood_labels = np.asarray(ood_labels)
        self.ood_ratio = float(ood_ratio)
        self.batch_size = int(batch_size)
        self.seed = int(seed)
        self.n_id = len(self.id_labels)
        self.n_ood = len(self.ood_labels)

    def __iter__(self):
        rng = np.random.default_rng(self.seed)
        id_order = rng.permutation(self.n_id)
        ood_order = rng.permutation(self.n_ood)
        n_ood_batch = int(round(self.batch_size * self.ood_ratio))
        n_id_batch = self.batch_size - n_ood_batch
        if n_id_batch <= 0:
            raise ValueError(f"ood_ratio={self.ood_ratio} 过大：ID 样本配额为 0")

        i = j = 0
        # 批次数由 ID 样本数决定；OOD 池用尽后循环复用，保持每批的 OOD 比例恒定
        n_batches = (self.n_id + n_id_batch - 1) // n_id_batch
        for _ in range(n_batches):
            batch = []
            for _k in range(n_id_batch):
                if i >= self.n_id:
                    break
                batch.append(int(id_order[i]))
                i += 1
            for _k in range(n_ood_batch):
                if self.n_ood == 0:
                    break
                if j >= self.n_ood:
                    ood_order = rng.permutation(self.n_ood)
                    j = 0
                batch.append(self.n_id + int(ood_order[j]))
                j += 1
            if batch:
                yield batch

    def __len__(self):
        n_id_batch = self.batch_size - int(round(self.batch_size * self.ood_ratio))
        return (self.n_id + max(n_id_batch, 1) - 1) // max(n_id_batch, 1)


def collate_with_ood(batch):
    """把 (img, label, is_ood) 三元组拼成 batch。"""
    imgs = torch.stack([b[0] for b in batch], dim=0)
    labels = torch.tensor([b[1] for b in batch], dtype=torch.long)
    ood = torch.tensor([b[2] for b in batch], dtype=torch.bool)
    return imgs, labels, ood


def concat_datasets(id_ds, ood_ds):
    """拼接 ID 与 OOD 数据集，OOD 部分 is_ood=True。"""
    from torch.utils.data import ConcatDataset
    return ConcatDataset([id_ds, ood_ds])
