"""三个受控实验：带噪监督、动态跟踪、静态闪烁。训练用带噪标签，评估用干净值。"""

import argparse
import copy
import math

import torch
from torch import nn

from features import frequency
from study_utils import curves, output, write_csv
from torch_fit import device_for, image_tensors, mlp


def luminance(rgb):
    # 与 tiny-cuda-nn 的 RelativeL2Luminance 使用同一组系数。
    return 0.299 * rgb[..., :1] + 0.587 * rgb[..., 1:2] + 0.114 * rgb[..., 2:3]


def relative_l2(prediction, target, eps=0.01):
    p = prediction.float()
    weight_denom = luminance(p.detach()).square() + eps
    return ((p - target.detach().float()).square() / weight_denom).mean()


def rel_mse(prediction, reference, eps=0.01):
    """评估以固定参考亮度作分母，返回每个样本在 RGB 上的均值。"""
    return ((prediction - reference).square() /
            (luminance(reference).square() + eps)).mean(dim=-1)


class EMA:
    def __init__(self, model, decay=0.99):
        if not 0 <= decay < 1:
            raise ValueError("保留比例应在 [0, 1) 内")
        self.model = copy.deepcopy(model).eval().requires_grad_(False)
        self.decay = decay
        self.steps = 0

    @torch.no_grad()
    def update(self, live):
        self.steps += 1
        # 对从零累积的平均做偏差修正。第一步完全复制，不混入随机初值。
        blend = (1 - self.decay) / (1 - self.decay**self.steps)
        for dest, src in zip(self.model.parameters(), live.parameters(), strict=True):
            dest.lerp_(src, blend)


def experiment(device, args):
    torch.manual_seed(11)
    uv, clean = image_tensors(48, device)
    x = frequency(uv, bands=5)
    # 同一张图的左右区域亮度不同；始终保留线性值，不裁掉负噪声。
    clean = clean * torch.where(uv[:, :1] < 0.5, 0.5, 3.0)
    template = mlp(x.shape[1], width=48, depth=2).to(device)
    models = {"MSE": template, "relative": copy.deepcopy(template)}
    opts = {k: torch.optim.Adam(net.parameters(), lr=0.002) for k, net in models.items()}
    ema = EMA(models["relative"], args.decay)
    records = []
    previous = {}
    for frame in range(args.frames):
        # 前半段场景完全静止。后半段只改变通道混合比例，排除几何与可见性的影响。
        phase = max(0.0, frame / args.frames - 0.5) * 2 * math.pi
        mix = (1 - math.cos(phase)) * 0.5
        truth = torch.lerp(clean, clean.roll(1, dims=-1), mix)
        for _ in range(4):
            ids = torch.randint(len(x), (512,), device=device)
            labels = truth[ids]
            noisy = labels + args.sigma * torch.randn_like(labels)
            for name, net in models.items():
                opt = opts[name]
                opt.zero_grad(set_to_none=True)
                prediction = net(x[ids])
                loss = (nn.functional.mse_loss(prediction, noisy) if name == "MSE"
                        else relative_l2(prediction, noisy))
                loss.backward()
                opt.step()
            ema.update(models["relative"])
        with torch.no_grad():
            row = {"frame": frame, "truth_red": truth[:, 0].mean().item()}
            for name, net in {**models, "EMA": ema.model}.items():
                pred = net(x)
                row[name] = (pred - truth).square().mean().item()
                row[f"{name}_red"] = pred[:, 0].mean().item()
                row[f"{name}_delta"] = (pred - previous.get(name, pred)).abs().mean().item()
                previous[name] = pred
            records.append(row)
    folder = output(5)
    write_csv(folder / "results.csv", records)
    steady = records[args.frames // 4 : args.frames // 2]
    curves(folder / "noise.png", records[:args.frames // 2], "frame", ["MSE", "relative"],
           "MSE to clean image", log=True)
    curves(folder / "tracking.png", records[args.frames // 2 :], "frame",
           ["truth_red", "relative_red", "EMA_red"], "Mean red channel")
    curves(folder / "flicker.png", steady, "frame", ["relative_delta", "EMA_delta"],
           "Mean absolute change / frame")
    for name in ("MSE", "relative", "EMA"):
        error = sum(r[name] for r in steady) / len(steady)
        flicker = sum(r[f"{name}_delta"] for r in steady) / len(steady)
        print(f"{name}: static MSE={error:.6f}, flicker={flicker:.6f}")
    dynamic = records[args.frames // 2 :]
    threshold = (dynamic[0]["truth_red"] + dynamic[-1]["truth_red"]) * 0.5
    for key in ("truth_red", "relative_red", "EMA_red"):
        crossing = next((row["frame"] for row in dynamic if row[key] >= threshold), None)
        print(f"{key}: first crossing of {threshold:.4f} at frame {crossing}")
    return records


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--frames", type=int, default=240)
    parser.add_argument("--sigma", type=float, default=0.4)
    parser.add_argument("--decay", type=float, default=0.99)
    args = parser.parse_args()
    if args.frames < 8 or args.sigma < 0:
        parser.error("至少 8 帧，噪声标准差不能为负")
    experiment(device_for(args.cpu), args)
