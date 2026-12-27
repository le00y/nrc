"""从坐标到特征。先看 frequency、one_blob，再看 HashGrid.forward。"""

import itertools
import math

import torch
from torch import nn


def frequency(x, bands=8):
    k = torch.arange(bands, device=x.device, dtype=x.dtype)
    phase = x[..., None] * torch.pi * 2**k
    return torch.cat((phase.sin(), phase.cos()), dim=-1).flatten(1)


def triangle(x, bands=12):
    # 对照 tiny-cuda-nn/encodings/triangle_wave.h，保留逐级相移。
    k = torch.arange(bands, device=x.device, dtype=x.dtype)
    phase = x[..., None] * 2 ** (k - 1) + k * 0.25
    return (4 * (phase - phase.floor() - 0.5).abs() - 1).flatten(1)


def one_blob(x, bins=4, *, quartic=False, periodic=False):
    """对每个箱子积分。周期分量还加上相邻两个周期的核。"""
    bounds = torch.arange(bins + 1, device=x.device, dtype=x.dtype)
    u = bounds - x[..., None] * bins

    def cdf(t):
        if quartic:
            t = t.clamp(-1, 1)
            return 0.5 + 15 / 16 * t * (1 - 2 / 3 * t**2 + t**4 / 5)
        return 0.5 + 0.5 * torch.erf(t / math.sqrt(2))

    mass = cdf(u)
    if periodic:
        mass = mass + cdf(u - bins) + cdf(u + bins)
    return mass.diff(dim=-1).flatten(1)


class HashGrid(nn.Module):
    """二维四角或三维八角插值；粗级能装下时直接寻址，细级用异或哈希。"""

    def __init__(self, dim, levels=16, features=2, log_size=15, base=8, finest=1024):
        super().__init__()
        if dim not in (2, 3) or levels < 1 or finest < base or base < 1:
            raise ValueError("维度须为 2 或 3，分辨率与层数须为正")
        self.dim, self.levels = dim, levels
        self.out_dim = levels * features
        self.slots = 1 << log_size
        sizes = [round(base * (finest / base) ** (i / max(1, levels - 1)))
                 for i in range(levels)]
        resolution = torch.tensor(sizes, dtype=torch.long)
        offsets = list(itertools.product((0, 1), repeat=dim))
        self.register_buffer("resolution", resolution.view(1, -1, 1))
        self.register_buffer("offsets", torch.tensor(offsets).view(1, 1, -1, dim))
        self.register_buffer("level_base", torch.arange(levels).view(1, -1, 1) * self.slots)
        self.table = nn.Parameter(torch.empty(levels * self.slots, features))
        nn.init.uniform_(self.table, -1e-4, 1e-4)

    def forward(self, x):
        if x.ndim != 2 or x.shape[1] != self.dim:
            raise ValueError("请以每行一个二维或三维坐标的形式传入数据")
        pos = x[:, None, :].clamp(0, 1) * self.resolution
        lower = torch.minimum(pos.floor().long(), self.resolution - 1)
        fraction = (pos - lower)[:, :, None, :]
        corners = lower[:, :, None, :] + self.offsets
        weight = torch.where(self.offsets.bool(), fraction, 1 - fraction).prod(dim=-1)

        stride = self.resolution + 1
        dense = hashed = corners[..., 0]
        primes = (1, 2654435761, 805459861)
        for axis in range(1, self.dim):
            dense = dense + corners[..., axis] * stride**axis
            hashed = hashed ^ (corners[..., axis] * primes[axis])
        index = torch.where(stride**self.dim <= self.slots, dense, hashed % self.slots)
        values = self.table[index + self.level_base]
        return (weight[..., None] * values).sum(dim=2).flatten(1)


def angles(direction):
    """单位方向转成方位角和极角。只对方位角执行周期延拓。"""
    x, y, z = direction.unbind(dim=-1)
    # 极点的方位角不确定。规定为半圈，避免浮点数的正负零对应不同的编码。
    azimuth = torch.atan2(y, torch.where((x == 0) & (y == 0), 1.0, x)) / (2 * torch.pi) + 0.5
    polar = torch.acos(z.clamp(-1, 1)) / torch.pi
    return torch.stack([azimuth, polar], dim=-1)


def surface_features(records, grid=None):
    """16 个原始标量，顺序与阶段 6 写入的顶点记录一致。"""
    pos, outgoing, normal, roughness, diffuse, specular = records.split((3, 3, 3, 1, 3, 3), dim=1)
    spatial = triangle(pos) if grid is None else grid(pos)
    omega = angles(outgoing)
    n = angles(normal)
    periodic = one_blob(torch.cat([omega[:, :1], n[:, :1]], 1), quartic=True, periodic=True)
    bounded = one_blob(torch.cat([omega[:, 1:], n[:, 1:], 1 - (-roughness).exp()], 1),
                       quartic=True)
    return torch.cat([spatial, periodic, bounded, diffuse, specular], 1)
