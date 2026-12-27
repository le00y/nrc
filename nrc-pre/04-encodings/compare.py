"""比较四种编码，可选 tiny-cuda-nn。总耗时含预热，单步耗时扣除预热。"""

import argparse
import time

import torch
from torch import nn

from features import HashGrid, frequency, one_blob
from study_utils import output, save_rgb, write_csv
from torch_fit import device_for, image_tensors, mlp, psnr, sync


class CoordinateModel(nn.Module):
    def __init__(self, kind):
        super().__init__()
        self.kind = kind
        if kind == "hash":
            self.grid = HashGrid(2)
        dims = {"raw": 2, "frequency": 32, "blob": 32, "hash": 32}
        self.net = mlp(dims[kind], depth=2)

    def forward(self, x):
        if self.kind == "raw":
            features = 2 * x - 1
        elif self.kind == "frequency":
            features = frequency(x)
        elif self.kind == "blob":
            features = one_blob(x, bins=16)
        else:
            features = self.grid(x)
        return self.net(features)


def cuda_model():
    import tinycudann as tcnn

    return tcnn.NetworkWithInputEncoding(
        n_input_dims=2, n_output_dims=3,
        encoding_config={"otype": "HashGrid", "n_levels": 16, "n_features_per_level": 2,
                         "log2_hashmap_size": 15, "base_resolution": 8,
                         "per_level_scale": 128 ** (1 / 15)},
        network_config={"otype": "FullyFusedMLP", "activation": "ReLU",
                        "output_activation": "None", "n_neurons": 64, "n_hidden_layers": 2},
    )


def fit(kind, x, y, args):
    torch.manual_seed(32)
    model = (cuda_model() if kind == "tcnn" else CoordinateModel(kind)).to(x.device)
    opt = torch.optim.Adam(model.parameters(), lr=0.005)
    rng = torch.Generator(device=x.device).manual_seed(66)
    warmup = min(args.steps // 5, 10)
    sync(x.device)
    cold = time.perf_counter()
    for i in range(args.steps):
        if i == warmup:
            sync(x.device)
            start = time.perf_counter()
        ids = torch.randint(len(x), (args.batch,), device=x.device, generator=rng)
        opt.zero_grad(set_to_none=True)
        error = model(x[ids]).float() - y[ids]
        loss = error.square().mean()
        loss.backward()
        opt.step()
    sync(x.device)
    end = time.perf_counter()
    with torch.no_grad():
        pred = torch.cat([model(chunk).float() for chunk in x.split(16384)])
    db = psnr(pred, y)
    save_rgb(output(4) / f"{kind}.png", pred.cpu().numpy(), args.size)
    print(f"{kind}: {db:.2f} dB, {end-cold:.3f} s (含预热)")
    return dict(encoding=kind, size=args.size, device=x.device.type, steps=args.steps,
                batch=args.batch, parameters=sum(p.numel() for p in model.parameters()),
                psnr_db=db, total_s=end-cold, ms_per_step=1000*(end-start)/(args.steps-warmup))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--size", type=int, default=128)
    parser.add_argument("--batch", type=int, default=2048)
    parser.add_argument("--steps", type=int, default=800)
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--tcnn", action="store_true", help="另测 tinycudann，需要 CUDA")
    args = parser.parse_args()
    if min(args.size, args.steps, args.batch) < 1:
        parser.error("尺寸、步数和批大小必须为正")
    device = device_for(args.cpu)
    if args.tcnn and device.type != "cuda":
        parser.error("--tcnn 需要 CUDA")
    uv, target = image_tensors(args.size, device)
    save_rgb(output(4) / "target.png", target.cpu().numpy(), args.size)
    types = ["raw", "frequency", "blob", "hash"] + (["tcnn"] if args.tcnn else [])
    write_csv(output(4) / "comparison.csv", [fit(k, uv, target, args) for k in types])
