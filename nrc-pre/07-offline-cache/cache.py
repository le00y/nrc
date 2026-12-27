"""图像坐标网络变成表面坐标网络。训练标签和对外输出始终是物理辐亮度。"""

import torch
from torch import nn

from features import HashGrid, surface_features
from torch_fit import mlp


def variant(encoding, finest=128):
    """改变网格分辨率时，离线验收和在线实验必须选择同一个目录。"""
    if finest == 128:
        return encoding
    if encoding != "hash" or not 4 <= finest <= 4096:
        raise ValueError("--finest 只适用于 hash，须在 4 到 4096 之间")
    return f"hash-r{finest}"


class RadianceCache(nn.Module):
    def __init__(self, encoding="hash", factor=True, finest=128):
        super().__init__()
        if encoding not in ("hash", "paper"):
            raise ValueError("编码应为 hash 或 paper")
        self.grid = None
        if encoding == "hash":
            self.grid = HashGrid(3, levels=16, log_size=13, base=4, finest=finest)
        # 原文 §3.6 用两个常数 1 将 62 维语义特征补到 64，形成隐式首层偏置。
        encoded_size = 64 if self.grid is None else self.grid.out_dim + 26
        self.net = mlp(encoded_size, width=64, depth=5, bias=False)
        self.factor = factor

    def forward(self, records):
        features = surface_features(records, self.grid)
        if self.grid is None:
            features = nn.functional.pad(features, (0, 2), value=1.0)
        raw = self.net(features)
        if self.factor:
            # 不直接除以可能为零的反射率。在输出端调制，比较两份线性辐亮度。
            reflectance = records[:, 10:13] + records[:, 13:16]
            return raw * reflectance
        return raw


@torch.no_grad()
def primary_image(model, paths):
    result = paths.color.clone()
    if len(paths.rows):
        valid = paths.indices[:, 0] > 0
        inputs = paths.rows[0, valid, :16]
        if len(inputs):
            result[valid] = torch.cat([model(x) for x in inputs.split(32768)]).clamp_min(0)
    return result
