"""从同一个初值、同一批次序列，比较 FP32 与 CUDA 自动混合精度。"""

import argparse
import math
import time

import numpy as np
import torch
from torch import nn

from study_utils import curves, image_data, output, save_rgb, write_csv


def device_for(cpu=False):
    if cpu or not torch.cuda.is_available():
        torch.set_num_threads(min(4, torch.get_num_threads()))
        return torch.device("cpu")
    return torch.device("cuda")


def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def image_tensors(size, device):
    return tuple(torch.from_numpy(a).to(device) for a in image_data(size))


def mlp(inputs, *, width=64, depth=5, bias=True):
    layers = []
    for _ in range(depth):
        fc = nn.Linear(inputs, width, bias=bias)
        nn.init.kaiming_normal_(fc.weight, nonlinearity="relu")
        layers.extend((fc, nn.ReLU()))
        inputs = width
    head = nn.Linear(inputs, 3, bias=bias)
    nn.init.xavier_uniform_(head.weight, gain=0.25)
    return nn.Sequential(*layers, head)


def psnr(prediction, target):
    mse = (prediction.float() - target.float()).square().mean().item()
    return -10 * math.log10(max(mse, 1e-30))


@torch.no_grad()
def diagnostics(model, x, before, tag):
    import matplotlib.pyplot as plt

    rows = []
    fig, axes = plt.subplots(2, 3, figsize=(10, 5), layout="constrained")
    for i, layer in enumerate(model):
        x = layer(x)
        if isinstance(layer, nn.Linear):
            w = layer.weight
            update = (w - before[i]).norm() / before[i].norm().clamp_min(1e-12)
            rows.append(dict(layer=i, weight_norm=w.norm().item(),
                             grad_norm=w.grad.norm().item(), update_ratio=update.item()))
        # 隐藏层看激活后分布，输出层看原始线性值。
        if isinstance(layer, nn.ReLU) or i == len(model) - 1:
            ax = axes.flat[len(rows) - 1]
            ax.hist(x.cpu().numpy().ravel(), bins=50, log=True)
            ax.set_title(f"layer {len(rows)}")
            rows[-1].update(mean=x.mean().item(), std=x.std().item(),
                            zero_fraction=(x == 0).float().mean().item(),
                            zero_columns=(x == 0).all(dim=0).sum().item())
    write_csv(output(3) / f"{tag}-layers.csv", rows)
    fig.savefig(output(3) / f"{tag}-hist.png", dpi=120)
    plt.close(fig)


def train(size, steps, batch, amp, device):
    if steps < 2:
        raise ValueError("至少需要两个训练步")
    torch.manual_seed(19)
    x, target = image_tensors(size, device)
    x = 2 * x - 1
    model = mlp(2).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=0.002)
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    tag = "amp" if amp else "fp32"
    warmup = min(20, steps // 2)
    history = []
    for step in range(steps):
        if step == warmup:
            sync(device)
            start = time.perf_counter()
        ids = torch.randint(len(x), (batch,), device=device)
        opt.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp):
            prediction = model(x[ids])
        loss = (prediction.float() - target[ids]).square().mean()
        scaler.scale(loss).backward()
        if step == steps - 1:
            scaler.unscale_(opt)
            before = {i: layer.weight.detach().clone() for i, layer in enumerate(model)
                      if isinstance(layer, nn.Linear)}
        scaler.step(opt)
        scaler.update()
        history.append(loss.detach())
    sync(device)
    ms = 1000 * (time.perf_counter() - start) / (steps - warmup)
    losses = torch.stack(history).cpu().tolist()
    if not np.isfinite(losses).all():
        raise ArithmeticError("损失出现非有限值，请检查输入、初始化与学习率")
    rows = [dict(step=i, loss=loss) for i, loss in enumerate(losses, 1)]
    out = output(3)
    write_csv(out / f"{tag}-loss.csv", rows)
    curves(out / f"{tag}-loss.png", rows, "step", ["loss"], "MSE", log=True)
    diagnostics(model, x[ids], before, tag)
    path = out / f"{tag}.pt"
    torch.save({"weights": model.state_dict(), "optimizer": opt.state_dict(),
                "scaler": scaler.state_dict(), "step": steps}, path)
    restored = mlp(2).to(device)
    restored.load_state_dict(torch.load(path, map_location=device, weights_only=True)["weights"])
    restored.eval()
    with torch.no_grad():
        result = torch.cat([restored(block) for block in x.split(16384)])
        torch.testing.assert_close(result[:128], model(x[:128]), atol=1e-5, rtol=1e-4)
    quality = psnr(result, target)
    save_rgb(out / f"{tag}.png", result.cpu().numpy(), size)
    print(f"{device} {tag}: {ms:.3f} ms/step, PSNR={quality:.2f} dB, "
          f"first weight={restored[0].weight[0, 0].item():.6f}")
    return dict(device=device.type, precision=tag, batch=batch, size=size,
                steps=steps, ms_per_step=ms, psnr_db=quality)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--one-batch", action="store_true", help="只用两条数据对照 NumPy 的三次更新")
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--steps", type=int, default=600)
    parser.add_argument("--size", type=int, default=128)
    parser.add_argument("--batch", type=int, default=16384)
    args = parser.parse_args()
    if args.one_batch:
        from one_batch import compare

        compare()
        raise SystemExit(0)
    if args.size < 1 or args.batch < 1 or args.steps < 2:
        parser.error("图像边长和批大小须为正，至少训练两步")
    device = device_for(args.cpu)
    modes = (False, True) if device.type == "cuda" else (False,)
    write_csv(output(3) / "timing.csv", [
        train(args.size, args.steps, args.batch, mode, device) for mode in modes
    ])
