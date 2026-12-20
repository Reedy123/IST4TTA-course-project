"""SimpAug：IST 的测试时简单增强与多视图生成。

官方 IST 的增强只有裁剪 / 缩放 / 翻转这类「简单」操作（论文 Fig.3），
不含 RandAugment 之类的强增强。这里复现该口径，并额外提供：

    - `plpd_views`：打乱 patch 顺序的视图，用于 DeYO 式 PLPD 形状敏感性
    - `n_views` 含原图：论文报告的精度是「含 8 视图增强」的口径，
      因此原图必须算作第 0 个视图，否则无法与论文数字对齐

一个视图批次返回 (m, 3, H, W)，顺序为 [原图, 增强1, ..., 增强 m-1]。
"""

from __future__ import annotations

import random

import torch
import torch.nn.functional as F
from torchvision import transforms as T

from .clip_model import CLIP_MEAN, CLIP_STD


def build_clip_preprocess(size: int = 224) -> T.Compose:
    """CLIP 标准预处理（Resize 短边 → CenterCrop → ToTensor → Normalize）。"""
    return T.Compose([
        T.Resize(size, interpolation=T.InterpolationMode.BICUBIC),
        T.CenterCrop(size),
        T.ToTensor(),
        T.Normalize(CLIP_MEAN, CLIP_STD),
    ])


def build_train_preprocess(size: int = 224) -> T.Compose:
    """CLIP 训练态预处理（RandomResizedCrop + 随机翻转），配合 SimpAug 使用。"""
    return T.Compose([
        T.RandomResizedCrop(
            size, scale=(0.6, 1.0),
            interpolation=T.InterpolationMode.BICUBIC,
        ),
        T.RandomHorizontalFlip(p=0.5),
        T.ToTensor(),
        T.Normalize(CLIP_MEAN, CLIP_STD),
    ])


class SimpAug:
    """生成 IST 式多视图。

    Args:
        n_views: 总视图数（含原图）。官方报告口径为 8。
        size: 输入分辨率
        scale: RandomResizedCrop 的面积比例范围
        include_orig: 第 0 个视图是否为原图（评测口径依赖此项）
        patch_shuffle: 是否额外返回打乱 patch 的视图（用于 PLPD）
        grid: patch 网格边长（14 对应 ViT-B/16 的 224/16）
    """

    def __init__(
        self,
        n_views: int = 8,
        size: int = 224,
        scale: tuple[float, float] = (0.6, 1.0),
        include_orig: bool = True,
        patch_shuffle: bool = False,
        grid: int = 14,
    ):
        self.n_views = int(n_views)
        self.size = int(size)
        self.include_orig = bool(include_orig)
        self.patch_shuffle = bool(patch_shuffle)
        self.grid = int(grid)

        self.aug = T.Compose([
            T.RandomResizedCrop(
                size, scale=scale,
                interpolation=T.InterpolationMode.BICUBIC,
            ),
            T.RandomHorizontalFlip(p=0.5),
            T.ToTensor(),
            T.Normalize(CLIP_MEAN, CLIP_STD),
        ])
        self.base = build_clip_preprocess(size)

    # ------------------------------------------------------------------ #
    def __call__(self, image) -> torch.Tensor:
        """PIL 图像 → (m, 3, H, W)。"""
        views = []
        if self.include_orig:
            views.append(self.base(image))
            n_aug = self.n_views - 1
        else:
            n_aug = self.n_views
        for _ in range(max(n_aug, 0)):
            views.append(self.aug(image))
        return torch.stack(views, dim=0)

    # ------------------------------------------------------------------ #
    def shuffle_view(self, x: torch.Tensor) -> torch.Tensor:
        """把 (3,H,W) 的 patch 顺序打乱，返回同形状张量（DeYO 的形状敏感性探测）。"""
        c, h, w = x.shape
        p = h // self.grid
        if p == 0:
            return x
        patches = x.reshape(c, self.grid, p, self.grid, p)
        patches = patches.permute(1, 3, 0, 2, 4).reshape(self.grid * self.grid, c, p, p)
        idx = torch.randperm(self.grid * self.grid, device=x.device)
        patches = patches[idx]
        patches = patches.reshape(self.grid, self.grid, c, p, p)
        out = patches.permute(2, 0, 3, 1, 4).reshape(c, h, w)
        return out


class TensorSimpAug:
    """已在 GPU 上的张量批次的多视图生成（避免 PIL 往返，吞吐敏感时用）。

    用 `torchvision.transforms.v2` 的张量原生算子实现随机裁剪与翻转。
    """

    def __init__(self, n_views: int = 8, size: int = 224,
                 scale: tuple[float, float] = (0.6, 1.0), include_orig: bool = True):
        self.n_views = int(n_views)
        self.size = int(size)
        self.scale = scale
        self.include_orig = include_orig

    def __call__(self, images: torch.Tensor) -> torch.Tensor:
        """(B,3,H,W) → (B, m, 3, H, W)。"""
        b, c, h, w = images.shape
        outs = []
        if self.include_orig:
            outs.append(images if (h == self.size and w == self.size)
                        else F.interpolate(images, size=(self.size, self.size),
                                           mode="bicubic", align_corners=False))
            n_aug = self.n_views - 1
        else:
            n_aug = self.n_views

        for _ in range(max(n_aug, 0)):
            v = self._random_resized_crop(images)
            flip = torch.rand(b, device=images.device) < 0.5
            v = torch.where(flip.view(-1, 1, 1, 1), v.flip(-1), v)
            outs.append(v)
        return torch.stack(outs, dim=1)

    def _random_resized_crop(self, images: torch.Tensor) -> torch.Tensor:
        b, c, h, w = images.shape
        area = h * w
        out = []
        for i in range(b):
            for _ in range(10):
                target = area * random.uniform(*self.scale)
                ar = random.uniform(3.0 / 4.0, 4.0 / 3.0)
                cw = int(round((target * ar) ** 0.5))
                ch = int(round((target / ar) ** 0.5))
                if 0 < cw <= w and 0 < ch <= h:
                    x0 = random.randint(0, w - cw)
                    y0 = random.randint(0, h - ch)
                    patch = images[i:i + 1, :, y0:y0 + ch, x0:x0 + cw]
                    break
            else:
                patch = images[i:i + 1]
            out.append(F.interpolate(patch, size=(self.size, self.size),
                                     mode="bicubic", align_corners=False))
        return torch.cat(out, dim=0)
