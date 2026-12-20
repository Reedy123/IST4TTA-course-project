"""端到端冒烟测试：用假模型跑通完整训练循环。

不依赖 CLIP / 数据集 / GPU，只验证 trainer 的接线是否正确：
    视图生成 → 聚合 → 入库 → 建图 → 传播 → 损失 → 更新 → 指标

运行：pytest tests/test_trainer_smoke.py -v
"""

import os
import sys

import pytest
import torch
from torch.utils.data import DataLoader, TensorDataset

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from asta.trainer import TTAConfig, TTATrainer, default_graph_config
from asta.transforms import TensorSimpAug


class FakeCLIP(torch.nn.Module):
    """最小化的 CLIP 替身：线性编码器 + 固定文本头。"""

    def __init__(self, n_class=5, dim=16, in_ch=3, size=32):
        super().__init__()
        self.n_class = n_class
        self.dim = dim
        self.size = size
        self.enc = torch.nn.Linear(in_ch * size * size, dim, bias=False)
        self.text = torch.nn.functional.normalize(
            torch.randn(n_class, dim), dim=-1
        )
        self.logit_scale = torch.nn.Parameter(torch.tensor(4.6))
        self._text_cache = None
        # 模拟 OpenAI CLIP 的真实命名：视觉 Transformer 也含 "transformer"。
        self.visual = torch.nn.Module()
        self.visual.conv1 = torch.nn.Linear(2, 2, bias=False)
        self.visual.transformer = torch.nn.Linear(2, 2, bias=False)
        self.transformer = torch.nn.Linear(2, 2, bias=False)

    def encode_image(self, x):
        return self.enc(x.flatten(1))

    def logits_from_features(self, f):
        fn = f / (f.norm(dim=-1, keepdim=True) + 1e-12)
        return self.logit_scale.exp() * fn @ self.text.t()

    def forward(self, x):
        f = self.encode_image(x)
        return self.logits_from_features(f), f

    def build_text_features(self, batch=256):
        if self._text_cache is None:
            self._text_cache = self.text
        return self._text_cache

    @property
    def text_features(self):
        return self.build_text_features()

    def anchor_features(self, visual_feats=None, match_scale=True):
        t = self.text_features
        if not match_scale or visual_feats is None:
            return t
        return t * visual_feats.norm(dim=-1).mean()


def _toy_loader(n=48, bs=8, size=32):
    x = torch.randn(n, 3, size, size)
    y = torch.randint(0, 5, (n,))
    return DataLoader(TensorDataset(x, y), batch_size=bs, shuffle=False)


@pytest.fixture(autouse=True)
def _seed():
    torch.manual_seed(0)


@pytest.mark.parametrize("method", ["zeroshot", "simpaug", "ist", "asta"])
def test_trainer_runs_end_to_end(method):
    model = FakeCLIP()
    cfg = TTAConfig(method=method, n_views=4, batch_size=8, lr=1e-4,
                    bank_size=32, graph=default_graph_config(method))
    cfg.graph.k = 5
    trainer = TTATrainer(model, cfg, device="cpu")
    aug = TensorSimpAug(n_views=4, size=32, include_orig=True)
    out = trainer.run(_toy_loader(), aug, log_every=0)

    assert out["method"] == method
    assert out["n"] == 48
    assert 0.0 <= out["top1"] <= 1.0
    assert 0.0 <= out["ece"] <= 1.0
    assert out["img_per_s"] > 0


def test_simpaug_evaluates_aggregated_views_not_original_view():
    """修复回归：四种方法不能都用原图预测评测，否则 SimpAug 是伪基线。"""
    model = FakeCLIP()
    cfg = TTAConfig(method="simpaug", n_views=2, batch_size=8)
    trainer = TTATrainer(model, cfg, device="cpu")

    def force_class_zero(logits, feats):
        out = torch.zeros(logits.shape[0], model.n_class)
        out[:, 0] = 1.0
        return out

    trainer._aggregate = force_class_zero
    x = torch.randn(8, 3, 32, 32)
    loader = DataLoader(TensorDataset(x, torch.ones(8, dtype=torch.long)), batch_size=8)
    out = trainer.run(loader, TensorSimpAug(n_views=2, size=32), log_every=0)
    assert out["top1"] == 0.0
    assert "original_top1" in out
    assert len(out["pred_class_hist"]) == model.n_class


def test_zeroshot_does_not_update_model():
    model = FakeCLIP()
    before = model.enc.weight.detach().clone()
    cfg = TTAConfig(method="zeroshot", n_views=2, batch_size=8,
                    graph=default_graph_config("zeroshot"))
    trainer = TTATrainer(model, cfg, device="cpu")
    trainer.run(_toy_loader(), TensorSimpAug(n_views=2, size=32), log_every=0)
    assert torch.allclose(model.enc.weight, before)


def test_collect_params_keeps_visual_transformer_but_freezes_text():
    model = FakeCLIP()
    cfg = TTAConfig(method="asta")
    trainer = TTATrainer(model, cfg, device="cpu")
    params = {id(p) for p in trainer.params}
    assert id(model.visual.transformer.weight) in params
    assert id(model.visual.conv1.weight) in params
    assert id(model.transformer.weight) not in params


def test_ist_updates_model_and_fills_bank():
    model = FakeCLIP()
    before = model.enc.weight.detach().clone()
    cfg = TTAConfig(method="ist", n_views=3, batch_size=8, lr=1e-2,
                    bank_size=16, plca_min_bank=0, graph=default_graph_config("ist"))
    cfg.graph.k = 4
    trainer = TTATrainer(model, cfg, device="cpu")
    trainer.run(_toy_loader(n=48, bs=8), TensorSimpAug(n_views=3, size=32),
                log_every=0)
    assert not torch.allclose(model.enc.weight, before)
    assert len(trainer.bank) == 16


def test_asta_uses_anchor_and_soft_targets():
    model = FakeCLIP()
    cfg = TTAConfig(method="asta", n_views=3, batch_size=8, lr=1e-3,
                    bank_size=24, graph=default_graph_config("asta"))
    cfg.graph.k = 4
    trainer = TTATrainer(model, cfg, device="cpu")
    trainer.run(_toy_loader(n=40, bs=8), TensorSimpAug(n_views=3, size=32),
                log_every=0)
    # 注入项必须非零（P2 的核心断言）
    assert trainer._last_injection.abs().max() > 0
    # 锚权重落在配置区间内
    assert cfg.anchor_w_min <= trainer._last_w <= cfg.anchor_w_max


def test_asta_no_anchor_ablation_zeroes_injection():
    model = FakeCLIP()
    cfg = TTAConfig(method="asta", n_views=3, batch_size=8, lr=1e-3,
                    bank_size=24, graph=default_graph_config("asta"))
    cfg.graph.k = 4
    cfg.anchor_adaptive = False
    cfg.anchor_weight = 0.0
    trainer = TTATrainer(model, cfg, device="cpu")
    trainer.run(_toy_loader(n=40, bs=8), TensorSimpAug(n_views=3, size=32),
                log_every=0)
    assert trainer._last_injection.abs().max() < 1e-6


def test_trainer_collects_diagnostics():
    model = FakeCLIP()
    cfg = TTAConfig(method="asta", n_views=2, batch_size=8, bank_size=16,
                    graph=default_graph_config("asta"))
    cfg.graph.k = 3
    trainer = TTATrainer(model, cfg, device="cpu")
    trainer.run(_toy_loader(n=32, bs=8), TensorSimpAug(n_views=2, size=32),
                log_every=0)
    assert len(trainer.diag) == 4
    assert all("step" in d and "bank" in d for d in trainer.diag)


def test_n_batches_limit():
    model = FakeCLIP()
    cfg = TTAConfig(method="zeroshot", n_views=2, batch_size=8,
                    graph=default_graph_config("zeroshot"))
    trainer = TTATrainer(model, cfg, device="cpu")
    out = trainer.run(_toy_loader(n=64, bs=8), TensorSimpAug(n_views=2, size=32),
                      n_batches=2, log_every=0)
    assert out["n"] == 16


def test_resolve_every_reuses_solution():
    model = FakeCLIP()
    cfg = TTAConfig(method="asta", n_views=2, batch_size=8, bank_size=16,
                    resolve_every=3, graph=default_graph_config("asta"))
    cfg.graph.k = 3
    trainer = TTATrainer(model, cfg, device="cpu")
    out = trainer.run(_toy_loader(n=48, bs=8), TensorSimpAug(n_views=2, size=32),
                      log_every=0)
    assert out["n"] == 48


def test_pad_batch_to():
    """复现官方行为：batch<32 时重复补齐。"""
    model = FakeCLIP()
    cfg = TTAConfig(method="ist", n_views=2, batch_size=4, bank_size=64,
                    pad_batch_to=12, plca_min_bank=0,
                    graph=default_graph_config("ist"))
    cfg.graph.k = 3
    trainer = TTATrainer(model, cfg, device="cpu")
    out = trainer.run(_toy_loader(n=16, bs=4), TensorSimpAug(n_views=2, size=32),
                      log_every=0)
    assert out["n"] == 48        # 4 批 × 12


def test_micro_batch_preserves_effective_batch_and_single_step():
    """微批路径不能把有效 batch 拆成多个在线适应步骤。"""
    model = FakeCLIP()
    cfg = TTAConfig(method="asta", n_views=2, batch_size=8, micro_batch=4,
                    lr=1e-3, bank_size=16, graph=default_graph_config("asta"))
    cfg.graph.k = 3
    trainer = TTATrainer(model, cfg, device="cpu")

    step_calls = []
    original_step = trainer.opt.step

    def counted_step(*args, **kwargs):
        step_calls.append(1)
        return original_step(*args, **kwargs)

    trainer.opt.step = counted_step
    out = trainer.run(_toy_loader(n=16, bs=8), TensorSimpAug(n_views=2, size=32),
                      log_every=0)
    assert out["n"] == 16
    assert len(trainer.diag) == 2          # 2 个有效 batch，而不是 4 个微批
    assert len(step_calls) == 2           # 每个有效 batch 只更新一次
    assert len(trainer.bank) == 16


def test_micro_batch_limits_forward_size():
    model = FakeCLIP()
    cfg = TTAConfig(method="asta", n_views=2, batch_size=8, micro_batch=4,
                    bank_size=8, graph=default_graph_config("asta"))
    cfg.graph.k = 3
    trainer = TTATrainer(model, cfg, device="cpu")
    seen = []
    original_forward = trainer._forward_views

    def recorded_forward(images, aug, views=None):
        seen.append(images.shape[0])
        return original_forward(images, aug, views=views)

    trainer._forward_views = recorded_forward

    class CountingAug:
        def __init__(self):
            self.inner = TensorSimpAug(n_views=2, size=32)
            self.calls = 0

        def __call__(self, images):
            self.calls += 1
            return self.inner(images)

    aug = CountingAug()
    trainer.run(_toy_loader(n=8, bs=8), aug, log_every=0)
    assert seen and max(seen) <= 4
    assert aug.calls == 1              # 随机视图只生成一次，反向必须复用


def test_invalid_micro_batch_raises():
    with pytest.raises(ValueError):
        TTAConfig(method="asta", micro_batch=0)


def test_invalid_method_raises():
    with pytest.raises(ValueError):
        TTAConfig(method="nope")


def test_default_graph_config_differs_between_methods():
    ist = default_graph_config("ist")
    asta = default_graph_config("asta")
    assert ist.normalize is False and ist.metric == "l2"
    assert ist.precision == "fp16"
    # ASTA 视觉图已改稳健 l2/unnorm（修 Cars 传播崩坏 diagG）；
    # 锚信息改由显式锚连边提供，不再依赖 csls 把锚挤进 top-k。
    assert asta.normalize is False and asta.metric == "l2"
    assert asta.mutual is False and asta.csls is False
    assert asta.precision == "fp32"


def test_ist_waits_for_full_bank_by_default():
    cfg = TTAConfig(method="ist", bank_size=10000)
    assert cfg.plca_min_bank == 10000
    cfg2 = TTAConfig(method="asta", bank_size=10000)
    assert cfg2.plca_min_bank == 0


# --------------------------------------------------------------------------- #
# 多项目共存：CPU 线程限制
# --------------------------------------------------------------------------- #
def test_limit_cpu_threads_sets_thread_count():
    from asta.utils import limit_cpu_threads
    before = torch.get_num_threads()
    try:
        limit_cpu_threads(2)
        assert torch.get_num_threads() == 2
    finally:
        torch.set_num_threads(before)


def test_limit_cpu_threads_none_is_noop():
    from asta.utils import limit_cpu_threads
    before = torch.get_num_threads()
    limit_cpu_threads(0)
    limit_cpu_threads(None)
    assert torch.get_num_threads() == before
