"""CLIP 封装：图像 / 文本编码、prompt 构造、文本分类头与文本锚。

两个用途需要严格区分：

1. **文本分类头** `text_features`（归一化，形状 (C, d)）
   用于计算 logits = logit_scale · f_norm @ t_norm.T，与 CLIP 零样本口径一致。

2. **文本锚节点** `anchor_features`
   作为图中的钳制节点加入传播。官方 IST 存的是**未归一化**图像特征，
   若直接把归一化文本向量塞进同一张 L2 图会尺度失配，因此这里提供
   `scale_to_match()` 把锚缩放到与视觉特征相同的平均范数。

官方实现每一步都重新编码全部类别的文本 prompt（ImageNet 即 1000 条），
这里默认缓存一次，并在 `train()` 时冻结文本编码器。
"""

from __future__ import annotations

import torch
import torch.nn as nn

CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD = (0.26862954, 0.26130258, 0.27577711)

# CLIP 官方的 ImageNet 80 条 prompt（openai/CLIP notebooks/Prompt_Engineering_for_ImageNet.ipynb）
IMAGENET_TEMPLATES = [
    "a bad photo of a {}.", "a photo of many {}.", "a sculpture of a {}.",
    "a photo of the hard to see {}.", "a low resolution photo of the {}.",
    "a rendering of a {}.", "graffiti of a {}.", "a bad photo of the {}.",
    "a cropped photo of the {}.", "a tattoo of a {}.", "the embroidered {}.",
    "a photo of a hard to see {}.", "a bright photo of a {}.", "a photo of a clean {}.",
    "a photo of a dirty {}.", "a dark photo of the {}.", "a drawing of a {}.",
    "a photo of my {}.", "the plastic {}.", "a photo of the cool {}.",
    "a close-up photo of a {}.", "a black and white photo of the {}.",
    "a painting of the {}.", "a painting of a {}.", "a pixelated photo of the {}.",
    "a sculpture of the {}.", "a bright photo of the {}.", "a cropped photo of a {}.",
    "a plastic {}.", "a photo of the dirty {}.", "a jpeg corrupted photo of a {}.",
    "a blurry photo of the {}.", "a photo of the {}.", "a good photo of the {}.",
    "a rendering of the {}.", "a {} in a video game.", "a photo of one {}.",
    "a doodle of a {}.", "a close-up photo of the {}.", "a photo of a {}.",
    "the origami {}.", "the {} in a video game.", "a sketch of a {}.",
    "a doodle of the {}.", "a origami {}.", "a low resolution photo of a {}.",
    "the toy {}.", "a rendition of the {}.", "a photo of the clean {}.",
    "a photo of a large {}.", "a rendition of a {}.", "a photo of a nice {}.",
    "a photo of a weird {}.", "a blurry photo of a {}.", "a cartoon {}.", "art of a {}.",
    "a sketch of the {}.", "a embroidered {}.", "a pixelated photo of a {}.",
    "itap of the {}.", "a jpeg corrupted photo of the {}.", "a good photo of a {}.",
    "a plushie {}.", "a photo of the nice {}.", "a photo of the small {}.",
    "a photo of the weird {}.", "the cartoon {}.", "art of the {}.",
    "a drawing of the {}.", "a photo of the large {}.", "a black and white photo of a {}.",
    "the plushie {}.", "a dark photo of a {}.", "itap of a {}.",
    "graffiti of the {}.", "a toy {}.", "itap of my {}.",
    "a photo of a cool {}.", "a photo of a small {}.", "a tattoo of the {}.",
]

SIMPLE_TEMPLATES = ["a photo of a {}."]

# 细粒度数据集常用的增强 prompt
FINE_TEMPLATES = [
    "a photo of a {}, a type of object.",
    "a photo of the {}.",
    "a close-up photo of a {}.",
    "a bright photo of a {}.",
    "a cropped photo of a {}.",
    "a photo of one {}.",
    "a photo of my {}.",
    "a bad photo of a {}.",
    "a blurry photo of a {}.",
]


def get_templates(name: str = "simple") -> list[str]:
    table = {
        "simple": SIMPLE_TEMPLATES,
        "imagenet": IMAGENET_TEMPLATES,
        "fine": FINE_TEMPLATES,
    }
    if name not in table:
        raise ValueError(f"未知模板集 {name}，可选 {list(table)}")
    return table[name]


# --------------------------------------------------------------------------- #
# 后端适配：openai/CLIP（import clip）与 OpenCLIP（import open_clip）
# --------------------------------------------------------------------------- #
# 两个包的模型名写法不同，但加载的权重是同一份（open_clip 的 pretrained='openai'）。
ARCH_ALIASES = {
    "ViT-B/16": "ViT-B-16",
    "ViT-B/32": "ViT-B-32",
    "ViT-L/14": "ViT-L-14",
    "ViT-L/14@336px": "ViT-L-14-336",
    "RN50": "RN50",
    "RN101": "RN101",
}

# 文本编码器参数名的公共前缀（两个库都沿用 openai 的命名）
_TEXT_PARAM_KEYS = ("transformer.", "token_embedding", "ln_final",
                    "positional_embedding", "text_projection")


def freeze_text_encoder(model: nn.Module) -> None:
    """冻结文本侧参数，但绝不能误冻 `visual.transformer.*`。

    OpenAI CLIP 的文本 Transformer 名为 `transformer.*`，视觉 Transformer
    名为 `visual.transformer.*`；两者都包含 `transformer.`。此外
    `positional_embedding` / `text_projection` 等键只属于文本侧。
    """
    for name, p in model.named_parameters():
        if any(k in name for k in _TEXT_PARAM_KEYS):
            if "transformer." in name and "visual" in name:
                continue
            p.requires_grad_(False)


def patch_torch_load() -> bool:
    """让 `torch.load` 默认 `weights_only=False`，兼容 PyTorch >= 2.6。

    PyTorch 2.6 起 `torch.load` 的默认值从 False 改成 True，导致
    `clip.load()` / `open_clip` 加载老权重时报
    "Weights only load failed / Unsupported global"。这里是幂等补丁：
    已经打过就直接返回，不会层层包裹。

    Returns:
        本次是否实际打了补丁
    """
    if getattr(torch.load, "_asta_patched", False):
        return False
    orig = torch.load

    def _load(*args, **kwargs):
        kwargs.setdefault("weights_only", False)
        try:
            return orig(*args, **kwargs)
        except TypeError:
            # torch < 1.13 不认识 weights_only
            kwargs.pop("weights_only", None)
            return orig(*args, **kwargs)

    _load._asta_patched = True
    _load._asta_orig = orig
    torch.load = _load
    return True


def _load_openai_clip(arch: str, device):
    """openai/CLIP 后端。"""
    patch_torch_load()
    import clip

    model, preprocess = clip.load(arch, device=device, jit=False)

    def tokenize(prompts: list[str]):
        return clip.tokenize(prompts)

    return model, preprocess, tokenize, "clip"


def _load_open_clip(arch: str, device):
    """OpenCLIP 后端，加载 OpenAI 的原始权重以保证数值等价。"""
    patch_torch_load()
    import open_clip

    name = ARCH_ALIASES.get(arch, arch.replace("/", "-"))
    model, _, preprocess = open_clip.create_model_and_transforms(
        name, pretrained="openai", device=device,
    )
    tokenizer = open_clip.get_tokenizer(name)

    def tokenize(prompts: list[str]):
        return tokenizer(prompts)

    return model, preprocess, tokenize, "open_clip"


def load_clip_backend(arch: str, device, backend: str = "auto"):
    """按优先级加载 CLIP，返回 (model, preprocess, tokenize, 后端名)。

    Args:
        backend: 'auto' 优先 openai/CLIP，失败回退 OpenCLIP；
                 'clip' 强制 openai/CLIP；'open_clip' 强制 OpenCLIP。
    """
    if backend not in ("auto", "clip", "open_clip"):
        raise ValueError(f"backend 必须是 auto/clip/open_clip，收到 {backend}")

    if backend == "clip":
        return _load_openai_clip(arch, device)
    if backend == "open_clip":
        return _load_open_clip(arch, device)

    errors = []
    for fn, name in ((_load_openai_clip, "clip"), (_load_open_clip, "open_clip")):
        try:
            return fn(arch, device)
        except Exception as exc:                   # noqa: BLE001
            errors.append(f"{name}: {type(exc).__name__}: {exc}")
    raise RuntimeError(
        "两种 CLIP 后端都加载失败：\n  " + "\n  ".join(errors) +
        "\n请安装其一：pip install git+https://github.com/openai/CLIP.git "
        "或 pip install open_clip_torch"
    )


class CLIPWrapper(nn.Module):
    """对 CLIP 的薄封装，统一暴露特征、logits 与文本锚。

    支持两种后端（数值等价，都加载 OpenAI 权重）：
        - `clip`      openai/CLIP，`import clip`
        - `open_clip` OpenCLIP，`import open_clip`（pretrained='openai'）

    Args:
        arch: 'RN50' | 'RN101' | 'ViT-B/32' | 'ViT-B/16'
        classnames: 类别名列表（顺序即类别下标）
        templates: prompt 模板集名称
        device: 计算设备
        freeze_text: 是否冻结文本编码器（ASTA 默认冻结并缓存文本特征）
        prompt_cache: 是否缓存文本特征（官方 IST 每步重算，这里默认缓存）
        backend: 'auto' | 'clip' | 'open_clip'
    """

    def __init__(
        self,
        arch: str,
        classnames: list[str],
        templates: str = "simple",
        device: str | torch.device = "cuda",
        freeze_text: bool = True,
        prompt_cache: bool = True,
        backend: str = "auto",
    ):
        super().__init__()

        self.arch = arch
        self.classnames = list(classnames)
        self.n_class = len(self.classnames)
        self.templates = get_templates(templates)
        self.device = torch.device(device)
        self.prompt_cache = prompt_cache

        model, preprocess, tokenize, backend_name = load_clip_backend(
            arch, self.device, backend
        )
        self.model = model
        self.preprocess = preprocess
        self.tokenize = tokenize
        self.backend = backend_name
        self.dim = int(getattr(model.visual, "output_dim", 0)) or self._infer_dim()

        if freeze_text:
            freeze_text_encoder(model)

        self._text_cache: torch.Tensor | None = None

    # ------------------------------------------------------------------ #
    def _infer_dim(self) -> int:
        """兜底：用一次 dummy 前向推断特征维度。"""
        try:
            return int(self.model.encode_text(
                self.tokenize(["a photo of a cat"]).to(self.device)
            ).shape[-1])
        except Exception:                          # noqa: BLE001
            return 512

    # ------------------------------------------------------------------ #
    # 文本侧
    # ------------------------------------------------------------------ #
    @torch.no_grad()
    def build_text_features(self, batch: int = 256) -> torch.Tensor:
        """prompt 集成后返回归一化文本特征 (C, d)。"""
        if self.prompt_cache and self._text_cache is not None:
            return self._text_cache

        feats = []
        for name in self.classnames:
            prompts = [t.format(name.replace("_", " ")) for t in self.templates]
            tok = self.tokenize(prompts).to(self.device)
            emb = self.model.encode_text(tok)
            emb = emb / emb.norm(dim=-1, keepdim=True)
            emb = emb.mean(dim=0)
            emb = emb / emb.norm()
            feats.append(emb)
        out = torch.stack(feats, dim=0).float()          # (C, d)
        if self.prompt_cache:
            self._text_cache = out
        return out

    @property
    def text_features(self) -> torch.Tensor:
        return self.build_text_features()

    @property
    def logit_scale(self) -> torch.Tensor:
        return self.model.logit_scale.exp()

    # ------------------------------------------------------------------ #
    # 视觉侧
    # ------------------------------------------------------------------ #
    def encode_image(self, images: torch.Tensor) -> torch.Tensor:
        """返回**未归一化**图像特征 (N, d)——与官方记忆库存法一致。"""
        return self.model.encode_image(images.to(self.device)).float()

    def logits_from_features(self, feats: torch.Tensor) -> torch.Tensor:
        f = feats / (feats.norm(dim=-1, keepdim=True) + 1e-12)
        return self.logit_scale * f @ self.text_features.t()

    def forward(self, images: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """返回 (logits (N,C), 未归一化特征 (N,d))。"""
        feats = self.encode_image(images)
        return self.logits_from_features(feats), feats

    # ------------------------------------------------------------------ #
    # 文本锚
    # ------------------------------------------------------------------ #
    def anchor_features(self, visual_feats: torch.Tensor | None = None,
                        match_scale: bool = True) -> torch.Tensor:
        """返回图中的文本锚节点特征 (C, d)。

        Args:
            visual_feats: 目标域视觉特征，用于尺度匹配
            match_scale: 是否把锚的范数缩放到与视觉特征平均范数一致。
                官方 IST 用未归一化特征 + L2 距离建图，若锚保持单位范数，
                视觉-文本边权会被系统性压低，锚失去作用。
        """
        t = self.text_features
        if not match_scale or visual_feats is None:
            return t
        v_norm = visual_feats.norm(dim=-1).mean()
        return t * v_norm

    # ------------------------------------------------------------------ #
    def trainable_parameters(self):
        return [p for p in self.parameters() if p.requires_grad]

    def train(self, mode: bool = True):  # noqa: D401
        """重写 train：CLIP 的 BN 统计在 TTA 中保持 eval，避免批统计漂移。"""
        super().train(mode)
        self.model.eval()
        return self
