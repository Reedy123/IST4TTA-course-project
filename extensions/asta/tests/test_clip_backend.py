"""CLIP 后端适配的单元测试。

不需要真正安装 openai/CLIP 或 open_clip：用假的模块注入 sys.modules，
验证两条加载路径的接线、模型名映射、以及 torch.load 补丁的幂等性。

这套测试的意义：用户可能在已有 OpenCLIP 的环境里复用本代码，
后端选择错误会让整个实验静默用错权重。
"""

import os
import sys
import types

import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from asta.clip_model import (ARCH_ALIASES, patch_torch_load, load_clip_backend,
                             freeze_text_encoder)


@pytest.fixture(autouse=True)
def _seed():
    torch.manual_seed(0)


def test_freeze_text_encoder_does_not_freeze_visual_transformer():
    model = torch.nn.Module()
    model.transformer = torch.nn.Linear(2, 2)
    model.visual = torch.nn.Module()
    model.visual.transformer = torch.nn.Linear(2, 2)
    model.token_embedding = torch.nn.Embedding(4, 2)
    model.text_projection = torch.nn.Linear(2, 2, bias=False)
    freeze_text_encoder(model)
    assert not model.transformer.weight.requires_grad
    assert not model.token_embedding.weight.requires_grad
    assert not model.text_projection.weight.requires_grad
    assert model.visual.transformer.weight.requires_grad


# --------------------------------------------------------------------------- #
# torch.load 补丁
# --------------------------------------------------------------------------- #
def _unpatch():
    if getattr(torch.load, "_asta_patched", False):
        torch.load = torch.load._asta_orig


def test_patch_torch_load_sets_weights_only_false(monkeypatch):
    captured = {}

    def fake_orig(*a, **kw):
        captured.update(kw)
        return "ok"

    _unpatch()
    monkeypatch.setattr(torch, "load", fake_orig)
    assert patch_torch_load() is True
    torch.load("dummy.pt")
    assert captured.get("weights_only") is False


def test_patch_torch_load_is_idempotent(monkeypatch):
    """重复调用不能层层包裹，否则一次 torch.load 会被套多层。"""
    calls = []

    def fake_orig(*a, **kw):
        calls.append(1)
        return None

    _unpatch()
    monkeypatch.setattr(torch, "load", fake_orig)
    assert patch_torch_load() is True
    patched_once = torch.load
    assert patch_torch_load() is False
    assert torch.load is patched_once
    torch.load("x.pt")
    assert len(calls) == 1          # 只穿透一层


def test_patch_respects_explicit_weights_only(monkeypatch):
    """调用方显式传 weights_only=True 时应被尊重，不能被覆盖。"""
    captured = {}

    def fake_orig(*a, **kw):
        captured.update(kw)
        return None

    _unpatch()
    monkeypatch.setattr(torch, "load", fake_orig)
    patch_torch_load()
    torch.load("x.pt", weights_only=True)
    assert captured["weights_only"] is True


def test_patch_falls_back_when_weights_only_unsupported(monkeypatch):
    """torch<1.13 不认识 weights_only：应去掉该参数重试，而不是崩。"""
    seen = []

    def fake_orig(*a, **kw):
        seen.append(dict(kw))
        if "weights_only" in kw:
            raise TypeError("unexpected keyword argument 'weights_only'")
        return "ok"

    _unpatch()
    monkeypatch.setattr(torch, "load", fake_orig)
    patch_torch_load()
    assert torch.load("x.pt") == "ok"
    assert "weights_only" in seen[0]
    assert "weights_only" not in seen[1]


# --------------------------------------------------------------------------- #
# 模型名映射
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("slash,minus", [
    ("ViT-B/16", "ViT-B-16"),
    ("ViT-B/32", "ViT-B-32"),
    ("ViT-L/14", "ViT-L-14"),
    ("RN50", "RN50"),
    ("RN101", "RN101"),
])
def test_arch_alias_table(slash, minus):
    assert ARCH_ALIASES[slash] == minus


# --------------------------------------------------------------------------- #
# 后端加载（用假模块）
# --------------------------------------------------------------------------- #
class _FakeVisual(torch.nn.Module):
    def __init__(self, dim=8):
        super().__init__()
        self.output_dim = dim
        self.proj = torch.nn.Linear(dim, dim)


class _FakeModel(torch.nn.Module):
    def __init__(self, dim=8):
        super().__init__()
        self.visual = _FakeVisual(dim)
        self.logit_scale = torch.nn.Parameter(torch.tensor(4.6))
        self._dim = dim
        self.transformer = torch.nn.Linear(dim, dim)
        self.token_embedding = torch.nn.Embedding(10, dim)
        self.ln_final = torch.nn.LayerNorm(dim)
        self.positional_embedding = torch.nn.Parameter(torch.zeros(5, dim))
        self.text_projection = torch.nn.Parameter(torch.zeros(dim, dim))

    def encode_text(self, tok):
        return torch.randn(tok.shape[0], self._dim)


def _install_fake_clip(monkeypatch, calls):
    mod = types.ModuleType("clip")

    def load(arch, device=None, jit=False):
        calls.append(("clip.load", arch, jit))
        return _FakeModel(), object()

    def tokenize(prompts):
        return torch.zeros(len(prompts), 5, dtype=torch.long)

    mod.load = load
    mod.tokenize = tokenize
    monkeypatch.setitem(sys.modules, "clip", mod)


def _install_fake_open_clip(monkeypatch, calls):
    mod = types.ModuleType("open_clip")

    def create_model_and_transforms(name, pretrained=None, device=None):
        calls.append(("open_clip.create", name, pretrained))
        return _FakeModel(), object(), object()

    def get_tokenizer(name):
        calls.append(("open_clip.tokenizer", name))
        return lambda prompts: torch.zeros(len(prompts), 5, dtype=torch.long)

    mod.create_model_and_transforms = create_model_and_transforms
    mod.get_tokenizer = get_tokenizer
    monkeypatch.setitem(sys.modules, "open_clip", mod)


def test_backend_clip_uses_openai(monkeypatch):
    calls = []
    _install_fake_clip(monkeypatch, calls)
    model, pre, tok, name = load_clip_backend("ViT-B/16", "cpu", backend="clip")
    assert name == "clip"
    assert calls[0] == ("clip.load", "ViT-B/16", False)
    assert callable(tok)


def test_backend_open_clip_maps_name_and_uses_openai_weights(monkeypatch):
    calls = []
    _install_fake_open_clip(monkeypatch, calls)
    model, pre, tok, name = load_clip_backend("ViT-B/16", "cpu", backend="open_clip")
    assert name == "open_clip"
    # 关键：模型名要转成 open_clip 的写法，且权重必须是 openai 的
    assert calls[0] == ("open_clip.create", "ViT-B-16", "openai")
    assert calls[1] == ("open_clip.tokenizer", "ViT-B-16")


def test_backend_auto_prefers_clip(monkeypatch):
    calls = []
    _install_fake_clip(monkeypatch, calls)
    _install_fake_open_clip(monkeypatch, calls)
    _, _, _, name = load_clip_backend("ViT-B/16", "cpu", backend="auto")
    assert name == "clip"


def test_backend_auto_falls_back_to_open_clip(monkeypatch):
    """openai/CLIP 未安装时，auto 必须回退到 OpenCLIP 而不是直接崩。"""
    calls = []
    _install_fake_open_clip(monkeypatch, calls)

    bad = types.ModuleType("clip")

    def boom(*a, **k):
        raise ImportError("no clip")

    bad.load = boom
    bad.tokenize = boom
    monkeypatch.setitem(sys.modules, "clip", bad)

    _, _, _, name = load_clip_backend("ViT-B/16", "cpu", backend="auto")
    assert name == "open_clip"


def test_backend_invalid_raises():
    with pytest.raises(ValueError):
        load_clip_backend("ViT-B/16", "cpu", backend="nope")


def test_backend_both_fail_raises_helpful_message(monkeypatch):
    bad1 = types.ModuleType("clip")
    bad1.load = lambda *a, **k: (_ for _ in ()).throw(ImportError("x"))
    bad1.tokenize = lambda p: None
    monkeypatch.setitem(sys.modules, "clip", bad1)

    bad2 = types.ModuleType("open_clip")
    bad2.create_model_and_transforms = lambda *a, **k: (_ for _ in ()).throw(ImportError("y"))
    bad2.get_tokenizer = lambda n: None
    monkeypatch.setitem(sys.modules, "open_clip", bad2)

    with pytest.raises(RuntimeError) as ei:
        load_clip_backend("ViT-B/16", "cpu", backend="auto")
    msg = str(ei.value)
    assert "clip" in msg and "open_clip" in msg


# --------------------------------------------------------------------------- #
# CLIPWrapper 在两种后端下的行为一致
# --------------------------------------------------------------------------- #
def test_wrapper_freezes_text_params_both_backends(monkeypatch):
    from asta.clip_model import CLIPWrapper
    for installer, backend in ((_install_fake_clip, "clip"),
                               (_install_fake_open_clip, "open_clip")):
        calls = []
        installer(monkeypatch, calls)
        w = CLIPWrapper("ViT-B/16", ["cat", "dog"], device="cpu", backend=backend)
        frozen = {n for n, p in w.model.named_parameters() if not p.requires_grad}
        assert "transformer.weight" in frozen
        assert "token_embedding.weight" in frozen
        assert "ln_final.weight" in frozen
        assert "text_projection" in frozen
        # 视觉侧保持可训练
        assert w.model.visual.proj.weight.requires_grad


def test_wrapper_text_features_shape_and_normalized(monkeypatch):
    from asta.clip_model import CLIPWrapper
    calls = []
    _install_fake_clip(monkeypatch, calls)
    w = CLIPWrapper("ViT-B/16", ["cat", "dog", "bird"], device="cpu", backend="clip")
    feats = w.build_text_features()
    assert feats.shape == (3, w.dim)
    norms = feats.norm(dim=-1)
    assert torch.allclose(norms, torch.ones(3), atol=1e-4)


def test_wrapper_caches_text_features(monkeypatch):
    from asta.clip_model import CLIPWrapper
    calls = []
    _install_fake_clip(monkeypatch, calls)
    w = CLIPWrapper("ViT-B/16", ["cat", "dog"], device="cpu", backend="clip")
    a = w.build_text_features()
    b = w.build_text_features()
    assert a is b          # 命中缓存，返回同一对象
