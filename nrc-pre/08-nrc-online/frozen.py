"""冻结移灯前的显示缓存，再用独立的随机种子区分持续误差和采样波动。"""

import torch

from noisy import luminance, rel_mse
from roomtrace import INTEGRATE, ONLINE


class ErrorParts:
    """逐像素累计均值和离均差平方和。存储量与重采样次数无关。"""

    def __init__(self, reference):
        self.reference = reference.double()
        self.mean = torch.zeros_like(self.reference)
        self.m2 = torch.zeros_like(self.mean)
        self.total = self.mean.new_zeros(())
        self.count = 0

    @torch.no_grad()
    def add(self, image):
        if image.shape != self.reference.shape:
            raise ValueError("每次重采样都须使用同一画幅")
        self.count += 1
        image = image.double()
        diff = image - self.mean
        self.mean += diff / self.count
        # Welford 算法：同一个新样本分别减去旧均值和新均值。
        self.m2 += diff * (image - self.mean)
        self.total += rel_mse(image, self.reference).mean()

    def result(self):
        if self.count < 2:
            raise ValueError("分解误差至少需要两个独立样本")
        denominator = luminance(self.reference).square() + 0.01
        fluctuation = (self.m2 / self.count / denominator).mean()
        persistent = rel_mse(self.mean, self.reference).mean()
        total = self.total / self.count
        torch.testing.assert_close(total, persistent + fluctuation, rtol=1e-9, atol=1e-12)
        return dict(samples=self.count, relmse=total.item(), mean_error=persistent.item(),
                    variance=fluctuation.item(), bias=luminance(self.mean - self.reference).mean().item())


@torch.no_grad()
def resample(room, frozen, reference, threshold, support, samples):
    """冻结权重和可选观测表。重采样只改变显示路径，不再为训练延长后缀。"""
    full, cache = ErrorParts(reference), ErrorParts(reference)
    for i in range(samples):
        seed = 900000 + i
        full.add(room.trace(INTEGRATE, seed).color)
        paths = room.trace(ONLINE, seed, threshold=threshold, support=support)
        cache.add(paths.resolve(frozen))
    return [dict(method="full", **full.result()), dict(method="nrc", **cache.result())]
