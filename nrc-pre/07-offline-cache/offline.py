"""离线学习。只在固定场景训练，使用独立种子得到的高采样参考评价。"""

import argparse
import json
import statistics
import time
from pathlib import Path

import torch

from cache import RadianceCache, primary_image, variant
from noisy import rel_mse, relative_l2
from roomtrace import INTEGRATE, ONE_BOUNCE, RECORD, SCENES, Room
from study_utils import curves, output, save_rgb, write_csv
from torch_fit import device_for, sync


def train(data, args, device):
    x, y = data["x"].to(device), data["y"].to(device)
    assert x.shape[1] == 16 and y.shape == (len(x), 3)
    assert torch.isfinite(x).all() and torch.isfinite(y).all()
    assert 0 <= x[:, :3].min() and x[:, :3].max() <= 1
    torch.manual_seed(30)
    model = RadianceCache(args.encoding, not args.no_factor, args.finest).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    history = []
    for step in range(args.steps):
        ids = torch.randint(len(x), (args.batch,), device=device)
        if step == int(0.8 * args.steps):
            optimizer.param_groups[0]["lr"] *= 0.25
        optimizer.zero_grad(set_to_none=True)
        loss = relative_l2(model(x[ids]), y[ids])
        loss.backward()
        optimizer.step()
        if step % 10 == 0 or step == args.steps - 1:
            history.append(dict(step=step + 1, loss=loss.item()))
    assert torch.isfinite(loss)
    return model.eval(), history


@torch.no_grad()
def compare(room, model, ref, repeats, folder):
    rows = []
    first_hit = primary_image(model, room.trace(RECORD, seed=12000))
    save_rgb(folder / "primary.png", first_hit.cpu().numpy(), room.size, hdr=True)
    save_rgb(folder / "reference.png", ref.cpu().numpy(), room.size, hdr=True)
    primary_error = rel_mse(first_hit, ref).mean().item()
    print(f"首交点直接查缓存 relMSE={primary_error:.6f}")
    for i in range(-1, repeats):
        seed = 15000 + i
        row = {"seed": seed}
        for method in (("full", "cache") if i % 2 else ("cache", "full")):
            sync(room.device)
            start = time.perf_counter()
            if method == "full":
                image = room.trace(INTEGRATE, seed=seed).color
            else:
                image = room.trace(ONE_BOUNCE, seed=seed).resolve(model)
            sync(room.device)
            row[method + "_ms"] = 1000 * (time.perf_counter() - start)
            row[method] = rel_mse(image, ref).mean().item()
            if i == 0:
                save_rgb(folder / f"{method}.png", image.cpu().numpy(), room.size, hdr=True)
        if i >= 0:
            rows.append(row)
    write_csv(folder / "comparison.csv", rows)
    result = {key: statistics.mean(row[key] for row in rows) for key in ("full", "cache")}
    result.update({key: statistics.median(row[key] for row in rows)
                   for key in ("full_ms", "cache_ms")})
    result["primary"] = primary_error
    for key in ("full", "cache"):
        print(f"{key}: relMSE={result[key]:.6f}, median={result[key + '_ms']:.3f} ms")
    return result


def run(args):
    if min(args.steps, args.batch, args.repeats, args.lr) <= 0:
        raise ValueError("步数、批大小、测试次数和学习率必须为正")
    device = device_for(args.cpu)
    dump = output(6) / args.scene / "records.pt"
    if not dump.is_file():
        raise SystemExit(f"先执行 python lab.py 6 --scene {args.scene}")
    data = torch.load(dump, map_location="cpu", weights_only=True)
    if data["scene"] != args.scene:
        raise ValueError("记录文件和指定的场景不同，请重新执行阶段 6")
    name = variant(args.encoding, args.finest)
    folder = output(7) / args.scene / (name + ("-plain" if args.no_factor else ""))
    folder.mkdir(exist_ok=True, parents=True)
    model, history = train(data, args, device)
    write_csv(folder / "loss.csv", history)
    curves(folder / "loss.png", history, "step", ["loss"], "Relative L2", log=True)
    room = Room(data["size"], device, args.scene)
    stats = compare(room, model, data["reference"].to(device), args.repeats, folder)
    stats.update(size=data["size"], train_spp=data["spp"], reference_spp=data["reference_spp"],
                 scene=args.scene, encoding=args.encoding, finest=args.finest,
                 steps=args.steps, factor=not args.no_factor,
                 batch=args.batch, lr=args.lr, repeats=args.repeats, device=device.type)
    stats["passed"] = stats["cache"] < stats["full"] and stats["primary"] < stats["full"]
    torch.save(model.state_dict(), folder / "weights.pt")
    (folder / "summary.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print(folder)
    if not stats["passed"]:
        print("误差没有下降。请先查标签、编码、训练步数与数值范围，再进入阶段 8。")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--one-path", nargs="?", const=Path(__file__).resolve().parents[1] / "evidence",
                        type=Path, metavar="DIR", help="在 CPU 上重放一条路径，默认使用随课小样")
    parser.add_argument("--scene", choices=SCENES, default="cornell")
    parser.add_argument("--encoding", choices=["paper", "hash"], default="hash")
    parser.add_argument("--finest", type=int, default=128, help="哈希网格最细级每轴的格子数")
    parser.add_argument("--no-factor", action="store_true")
    parser.add_argument("--steps", type=int, default=1200)
    parser.add_argument("--batch", type=int, default=8192)
    parser.add_argument("--lr", type=float, default=0.003)
    parser.add_argument("--repeats", type=int, default=16)
    parser.add_argument("--cpu", action="store_true")
    args = parser.parse_args()
    if args.one_path:
        from one_path import inspect

        inspect(args.one_path)
    else:
        run(args)
