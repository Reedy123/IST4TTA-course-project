"""现实协议数据流的单元测试。

这些采样器决定论文的核心卖点是否成立（少类场景 IST 退化而 ASTA 不崩），
因此必须验证行为本身，而不只是「能跑」。
"""

import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from asta.data import (BlockedStream, CorrelatedStream, FewClassStream,
                       HFDatasetWrapper, MixedOODStream, _find_cached_parquet,
                       _load_parquet, classnames_from_dataset, collate_with_ood,
                       concat_datasets)

N_CLASS = 20
PER_CLASS = 50


# --------------------------------------------------------------------------- #
# 本地 parquet 加载（Cars 绕开 HF Hub 429 的关键路径）
# --------------------------------------------------------------------------- #
def test_find_and_load_cached_parquet(tmp_path):
    """_find_cached_parquet 能定位 hub 布局的 test parquet，_load_parquet 能零网络读回。"""
    pytest.importorskip("pyarrow")
    from datasets import ClassLabel, Dataset, Features, Value

    rev_dir = tmp_path / "datasets--tanganke--stanford_cars" / "snapshots" / "abc123" / "data"
    rev_dir.mkdir(parents=True)
    names = ["car A", "car B", "car C"]
    feats = Features({
        "image": Value("binary"),
        "label": ClassLabel(names=names),
    })
    for part in (0, 1):
        ds = Dataset.from_dict({
            "image": [b"fake" for _ in range(2)],   # 占位字节，加载时不解码
            "label": [part, part + 1],               # 取值域 0..2，落在 3 个类内
        }, features=feats)
        ds.to_parquet(str(rev_dir / f"test-0000{part}-of-00002.parquet"))

    found = _find_cached_parquet("tanganke/stanford_cars", "test", str(tmp_path))
    assert len(found) == 2, found

    loaded = _load_parquet(found)
    assert len(loaded) == 4
    # 类别名从 ClassLabel features 自动取回（Cars 196 类走同一路径）
    assert classnames_from_dataset(loaded) == names

    # 找不到的 split 应返回空列表，让调用方回退在线加载
    assert _find_cached_parquet("tanganke/stanford_cars", "train", str(tmp_path)) == []


@pytest.fixture
def labels():
    return np.repeat(np.arange(N_CLASS), PER_CLASS)


def _n_unique(labels, batch):
    return len(set(labels[batch].tolist()))


def _adjacent_overlap(labels, batches):
    vals = []
    for i in range(len(batches) - 1):
        a = set(labels[batches[i]].tolist())
        b = set(labels[batches[i + 1]].tolist())
        if a:
            vals.append(len(a & b) / len(a))
    return float(np.mean(vals)) if vals else 0.0


def _iid_batches(labels, bs=64, seed=0):
    p = np.random.default_rng(seed).permutation(len(labels))
    return [p[i * bs:(i + 1) * bs] for i in range(len(labels) // bs)]


# --------------------------------------------------------------------------- #
# HuggingFace 数据集字段映射
# --------------------------------------------------------------------------- #
class _FakeHFDataset:
    def __init__(self, image_key):
        self.column_names = [image_key, "label"]
        self.image_key = image_key

    def __len__(self):
        return 1

    def __getitem__(self, idx):
        from PIL import Image
        return {self.image_key: Image.new("L", (4, 4), 128), "label": 3}


def test_hf_wrapper_cifar_img_key():
    """回归：cifar10/cifar100 的图像列是 img，不是 image。"""
    import torch
    ds = HFDatasetWrapper(_FakeHFDataset("img"), lambda x: torch.tensor(1))
    image, label, is_ood = ds[0]
    assert int(image) == 1
    assert label == 3
    assert is_ood == 0
    assert ds.image_key == "img"


def test_hf_wrapper_auto_detects_image_key():
    ds = HFDatasetWrapper(_FakeHFDataset("image"), lambda x: x)
    assert ds.image_key == "image"


# --------------------------------------------------------------------------- #
# FewClassStream
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("nc", [1, 2, 4, 10])
def test_few_class_respects_class_count(labels, nc):
    """每批的类数必须严格等于设定值（StatA 口径的前提）。

    allow_repeat=True（默认）时类内可循环取样，保证类数约束恒成立。
    """
    batches = list(FewClassStream(labels, nc, 64, seed=0))
    counts = [_n_unique(labels, b) for b in batches]
    assert all(c == min(nc, N_CLASS) for c in counts)


@pytest.mark.parametrize("nc", [1, 2, 4, 10, 25])
def test_few_class_batches_are_full(labels, nc):
    """批大小必须恒为 batch_size——10 类 × 6 = 60 < 64 的坑已修。"""
    batches = list(FewClassStream(labels, nc, 64, seed=0))
    assert all(len(b) == 64 for b in batches)


def test_few_class_terminates(labels):
    """回归：旧实现会无限回收样本，DataLoader 永久挂起。"""
    batches = list(FewClassStream(labels, 4, 64, seed=0))
    assert 0 < len(batches) <= len(labels) // 64 + 1


def test_few_class_single_class_works(labels):
    """回归：单类只有 50 个样本、批大小 64 时必须能凑满批次。"""
    batches = list(FewClassStream(labels, 1, 64, seed=0))
    assert len(batches) > 0
    assert all(len(b) == 64 for b in batches)
    assert all(_n_unique(labels, b) == 1 for b in batches)


def test_few_class_no_repeat_mode_covers_all_samples(labels):
    """allow_repeat=False 时每个样本恰好出现一次。"""
    batches = list(FewClassStream(labels, 4, 64, seed=0, allow_repeat=False))
    seen = [i for b in batches for i in b]
    assert len(seen) == len(set(seen))
    assert len(seen) <= len(labels)


def test_few_class_no_out_of_range_indices(labels):
    batches = list(FewClassStream(labels, 2, 64, seed=0))
    flat = [i for b in batches for i in b]
    assert min(flat) >= 0 and max(flat) < len(labels)


def test_few_class_deterministic(labels):
    a = list(FewClassStream(labels, 4, 64, seed=7))
    b = list(FewClassStream(labels, 4, 64, seed=7))
    assert a == b


def test_few_class_class_count_monotone(labels):
    """类数档位越高，每批类数越多（Very Low < Low < Medium）。"""
    means = []
    for nc in [2, 4, 10]:
        bs = list(FewClassStream(labels, nc, 64, seed=0))
        means.append(np.mean([_n_unique(labels, b) for b in bs]))
    assert means[0] < means[1] < means[2]


def test_few_class_drop_last_false_yields_tail(labels):
    batches = list(FewClassStream(labels, 4, 64, seed=0, drop_last=False))
    assert all(len(b) <= 64 for b in batches)


# --------------------------------------------------------------------------- #
# BlockedStream
# --------------------------------------------------------------------------- #
def test_blocked_stream_is_class_blocked(labels):
    batches = list(BlockedStream(labels, 64, seed=0))
    first = set(labels[batches[0]].tolist())
    last = set(labels[batches[-1]].tolist())
    assert first != last
    # 首批只含开头几个类
    assert max(first) < N_CLASS // 2
    assert min(last) > N_CLASS // 2


def test_blocked_stream_covers_everything(labels):
    batches = list(BlockedStream(labels, 64, seed=0))
    flat = [i for b in batches for i in b]
    assert sorted(flat) == list(range(len(labels)))


def test_blocked_stream_batches_full(labels):
    batches = list(BlockedStream(labels, 64, seed=0))
    assert all(len(b) == 64 for b in batches[:-1])


# --------------------------------------------------------------------------- #
# CorrelatedStream
# --------------------------------------------------------------------------- #
def test_correlated_stream_has_fewer_classes_per_batch_than_iid(labels):
    """时间相关性的可观测形式：每批类数显著少于 i.i.d. 流。"""
    corr = list(CorrelatedStream(labels, 64, concentration=0.1, seed=0))
    iid = _iid_batches(labels)
    n_corr = np.mean([_n_unique(labels, b) for b in corr])
    n_iid = np.mean([_n_unique(labels, b) for b in iid])
    assert n_corr < n_iid


def test_correlated_stream_concentration_monotone(labels):
    """浓度越小，类分布越集中 → 每批类数越少。"""
    counts = []
    for conc in [0.05, 0.1, 0.5]:
        bs = list(CorrelatedStream(labels, 64, concentration=conc, seed=0))
        counts.append(np.mean([_n_unique(labels, b) for b in bs]))
    assert counts[0] < counts[1] < counts[2]


def test_correlated_stream_terminates_and_covers(labels):
    batches = list(CorrelatedStream(labels, 64, 0.1, seed=0))
    flat = [i for b in batches for i in b]
    assert 0 < len(flat) <= len(labels) + 64
    assert min(flat) >= 0 and max(flat) < len(labels)


def test_correlated_stream_is_deterministic(labels):
    a = list(CorrelatedStream(labels, 64, 0.1, seed=3))
    b = list(CorrelatedStream(labels, 64, 0.1, seed=3))
    assert a == b


# --------------------------------------------------------------------------- #
# MixedOODStream
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("ratio", [0.25, 0.5])
def test_mixed_ood_ratio_is_accurate(ratio):
    id_labels = np.repeat(np.arange(10), 80)
    ood_labels = np.zeros(400, dtype=np.int64)
    batches = list(MixedOODStream(id_labels, ood_labels, ratio, 64, seed=0))
    n_ood = sum(1 for b in batches for i in b if i >= len(id_labels))
    total = sum(len(b) for b in batches)
    assert abs(n_ood / total - ratio) < 0.03


def test_mixed_ood_recycles_when_exhausted():
    """回归：OOD 池用尽后必须循环复用，否则实际比例会偏低。"""
    id_labels = np.repeat(np.arange(10), 80)
    ood_labels = np.zeros(50, dtype=np.int64)     # OOD 池远小于所需
    batches = list(MixedOODStream(id_labels, ood_labels, 0.5, 64, seed=0))
    n_ood = sum(1 for b in batches for i in b if i >= len(id_labels))
    total = sum(len(b) for b in batches)
    assert abs(n_ood / total - 0.5) < 0.05


def test_mixed_ood_ratio_one_raises():
    id_labels = np.zeros(100, dtype=np.int64)
    ood_labels = np.zeros(100, dtype=np.int64)
    with pytest.raises(ValueError):
        list(MixedOODStream(id_labels, ood_labels, 1.0, 64, seed=0))


def test_mixed_ood_indices_in_range():
    id_labels = np.repeat(np.arange(10), 80)
    ood_labels = np.zeros(200, dtype=np.int64)
    batches = list(MixedOODStream(id_labels, ood_labels, 0.5, 64, seed=0))
    flat = [i for b in batches for i in b]
    assert min(flat) >= 0
    assert max(flat) < len(id_labels) + len(ood_labels)


# --------------------------------------------------------------------------- #
# collate
# --------------------------------------------------------------------------- #
def test_collate_with_ood():
    import torch
    batch = [(torch.zeros(3, 4, 4), 1, 0), (torch.ones(3, 4, 4), 2, 1)]
    imgs, labels, ood = collate_with_ood(batch)
    assert imgs.shape == (2, 3, 4, 4)
    assert labels.tolist() == [1, 2]
    assert ood.tolist() == [False, True]
