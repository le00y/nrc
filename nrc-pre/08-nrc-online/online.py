"""小场景在线 NRC。离线实验只提供验收条件，本实验从随机权重重新开始。"""

import argparse
import copy
import json
import statistics
import time

import torch

from cache import RadianceCache, variant
from noisy import EMA, rel_mse, relative_l2
from roomtrace import INTEGRATE, ONE_BOUNCE, ONLINE, SCENES, Room, targets, write_exr
from study_utils import curves, output, save_rgb, write_csv
from torch_fit import device_for, sync
from wall_test import wall_metrics, wall_regions, wall_summary


def training_mask(size, tile, device, unbiased=1 / 16):
    """每块选一个像素。0 只显示，1 延长后自举，2 延长到自然结束或轮盘赌。"""
    shift = torch.randint(tile, (2,), device=device)
    axis = torch.arange(size, device=device) % tile
    chosen = (axis[:, None] == shift[0]) & (axis[None, :] == shift[1])
    long_path = torch.rand(size, size, device=device) < unbiased
    return (chosen.int() * (1 + long_path.int())).flatten()


@torch.no_grad()
def mark_observations(support, paths, values, valid):
    """只允许物理采样打开格子。自举路径的预测不能授权另一次预测。"""
    measured = valid & (paths.indices[:, 2] < 0)[None, :] & (values > 0).any(dim=-1)
    points = paths.rows[:, :, :3][measured]
    n = len(support)
    x, y, z = (points * n).long().clamp_(0, n - 1).unbind(dim=-1)
    support.view(-1).index_fill_(0, (x * n + y) * n + z, 1)


def four_steps(model, ema, opt, paths, budget, support=None, *, black_tail=False):
    # targets 用的是本帧更新之前的冻结副本。先构造所有标签，再改权重。
    y, valid = targets(paths, ema.model, black_tail=black_tail)
    if support is not None:
        mark_observations(support, paths, y, valid)
    x = paths.rows[:, :, :16][valid]
    y = y[valid]
    count = min(len(x), budget) // 4 * 4
    if not count:
        raise ValueError("本帧不足 4 条记录。提高分辨率或减小 --tile。")
    order = torch.randperm(len(x), device=x.device)[:count]
    for ids in order.chunk(4):
        opt.zero_grad(set_to_none=True)
        pred = model(x[ids])
        loss = relative_l2(pred, y[ids])
        loss.backward()
        opt.step()
        ema.update(model)
    return count, len(x)


def recovery(errors, move, window=5):
    """切换后，首个连续窗口均值不超过新稳态 110% 的帧延迟；没有则返回 None。"""
    steady = statistics.mean(errors[-min(20, (len(errors) - move) // 2):])
    for i in range(move, len(errors) - window + 1):
        if statistics.mean(errors[i : i + window]) <= 1.1 * steady:
            return i - move, steady
    return None, steady


@torch.no_grad()
def make_probe(room, reference):
    """取两个灯位都能看到的表面，排除直视光源的像素。测量缓存本身对移灯的响应。"""
    left = room.trace(ONE_BOUNCE, seed=90, light_x=-0.35)
    right = room.trace(ONE_BOUNCE, seed=91, light_x=0.35)
    both = (left.indices[:, 0] > 0) & (right.indices[:, 0] > 0)
    ids = both.nonzero().flatten()
    ids = ids[::max(1, (len(ids) + 16383) // 16384)]
    x = left.rows[0, ids, :16]
    before, after = [r[ids] for r in reference]
    shift = after - before
    length2 = shift.square().sum()
    if length2 <= 1e-10:
        raise ValueError("灯位变化不足以测量响应，请检查参考图。")

    @torch.no_grad()
    def probe(model):
        prediction = model(x).clamp_min(0)
        return ((prediction - before) * shift).sum().item() / length2.item()

    return probe


def match_time(room, target_ms, ref, folder):
    """同时间预算的补充比较。在移灯前的静态场景测量完整追踪，可增加采样数。"""
    measurements = {}

    def test(spp):
        if spp in measurements:
            return measurements[spp]["ms"]
        times, errors = [], []
        for repeat in range(-1, 5):
            sync(room.device)
            start = time.perf_counter()
            result = room.reference(spp, seed=200000 + repeat * 1000)
            sync(room.device)
            elapsed = (time.perf_counter() - start) * 1000
            if repeat >= 0:
                times.append(elapsed)
                errors.append(rel_mse(result, ref).mean().item())
        measurements[spp] = dict(spp=spp, ms=statistics.median(times),
                                 relmse=statistics.mean(errors))
        return measurements[spp]["ms"]

    low, high = 1, 2
    test(low)
    while test(high) < target_ms and high < 512:
        low, high = high, 2 * high
    while high - low > 1:
        mid = (low + high) // 2
        if test(mid) < target_ms:
            low = mid
        else:
            high = mid
    write_csv(folder / "equal-time.csv", [measurements[i] for i in sorted(measurements)])
    return min(measurements.values(), key=lambda r: abs(r["ms"] - target_ms))


def main(args):
    name = variant(args.encoding, args.finest)
    status = output(7) / args.scene / name / "summary.json"
    offline = json.loads(status.read_text(encoding="utf-8")) if status.exists() else {}
    if (not offline.get("passed") or not offline.get("factor") or
            offline.get("scene") != args.scene or offline.get("encoding") != args.encoding or
            offline.get("finest", 128) != args.finest):
        raise SystemExit(f"先验证阶段 7：python lab.py 7 --scene {args.scene} "
                         f"--encoding {args.encoding} --finest {args.finest}")
    if not (10 <= args.move <= args.frames - 10 and 1 <= args.tile <= args.size // 3):
        raise ValueError("移灯前后各留至少 10 帧，每边至少放 3 个训练块")
    if args.budget < 4 or not 0 <= args.unbiased <= 1 or args.threshold <= 0 or args.lr <= 0:
        raise ValueError("检查记录预算、无偏概率和散布阈值")
    if not 0 <= args.support_grid <= 128 or args.reference < 1:
        raise ValueError("观测网格每轴为 0 到 128，参考采样数须为正")
    if args.frozen_spp != 0 and args.frozen_spp < 2:
        raise ValueError("冻结实验至少需要两个样本；设为 0 可关闭")
    device = device_for(args.cpu)
    torch.manual_seed(39)
    room = Room(args.size, device, args.scene)
    folder = output(8) / args.scene / name
    support = None
    if args.support_grid:
        support = torch.zeros((args.support_grid,) * 3, device=device, dtype=torch.int32)
        folder = folder / f"support-{args.support_grid}"
    if args.black_tail:
        folder = folder / "black-tail"
    if args.tag:
        if not args.tag.replace("-", "").replace("_", "").isalnum():
            raise ValueError("标签只接受字母、数字、短横线和下划线")
        folder = folder / args.tag
    folder.mkdir(exist_ok=True, parents=True)
    # 两份参考只用于评价。严禁将它们作为在线训练标签。
    reference = [room.reference(args.reference, seed=s, light_x=x)
                 for s, x in [(40000, -0.35), (80000, 0.35)]]
    probe = make_probe(room, reference)
    walls = wall_regions(room, reference) if args.scene != "cornell" else None
    wall_rows = []
    model = RadianceCache(args.encoding, finest=args.finest).to(device)
    ema = EMA(model, args.decay)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    rows = []
    tile = args.tile
    for frame in range(args.frames):
        moved = int(frame >= args.move)
        light = 0.35 if moved else -0.35
        seed = 1000 + frame
        progress = probe(ema.model)
        if args.frozen_spp and frame == args.move - 1:
            # 与这帧显示用的权重及标记完全一致。拷贝和重采样都在帧计时以外。
            frozen = copy.deepcopy(ema.model)
            marks = None if support is None else support.clone()
        sync(device)
        start = time.perf_counter()
        if support is not None and frame == args.move:
            # 来自场景编辑器的已知移灯事件。只清观测标记，保留网络和优化器。
            support.zero_()
        mask = training_mask(args.size, tile, device, args.unbiased)
        paths = room.trace(ONLINE, seed, training=mask, light_x=light, threshold=args.threshold,
                           support=support)
        image = paths.resolve(ema.model)
        suffixes = paths.select(mask > 0)
        count, available = four_steps(model, ema, opt, suffixes, args.budget, support,
                                      black_tail=args.black_tail)
        sync(device)
        end = time.perf_counter()
        baseline = room.trace(INTEGRATE, seed, light_x=light).color
        sync(device)
        baseline_end = time.perf_counter()
        row = dict(frame=frame, tile=tile, progress=progress, desired=moved,
                   training_paths=len(suffixes.indices),
                   unbiased_paths=(mask == 2).sum().item(),
                   bootstraps=(suffixes.indices[:, 2] >= 0).sum().item(),
                   queries=(paths.indices[:, 1] >= 0).sum().item(), available=available,
                   records=count, full=rel_mse(baseline, reference[moved]).mean().item(),
                   nrc=rel_mse(image, reference[moved]).mean().item(),
                   full_ms=1000 * (baseline_end - end), nrc_ms=1000 * (end - start))
        rows.append(row)
        if support is not None:
            row["observed_cells"] = support.sum().item()
        if walls:
            wall_rows.extend(wall_metrics(frame, image, baseline, reference[moved], walls[moved]))
        if args.adaptive:
            # 记录数大致随块边长的平方反比变化。按上一帧实得记录调整。
            tile = min(args.size // 3, max(1, round(tile * (available / args.budget)**0.5)))
        if frame in (0, args.move - 1, args.move, args.move + 29, args.frames - 1):
            for name, value in (("nrc", image), ("full", baseline), ("ref", reference[moved])):
                save_rgb(folder / f"{frame:03d}-{name}.png", value.cpu().numpy(),
                         args.size, hdr=True)
                write_exr(folder / f"{frame:03d}-{name}.exr", value, args.size)
            print(f"frame {frame}: records={count}, full={row['full']:.4f}, nrc={row['nrc']:.4f}")

    write_csv(folder / "frames.csv", rows)
    curves(folder / "error.png", rows, "frame", ["full", "nrc"], "relMSE", marker=args.move)
    curves(folder / "response.png", rows, "frame", ["desired", "progress"],
           "Cache response at primary hits", marker=args.move)
    curves(folder / "time.png", rows[1:], "frame", ["full_ms", "nrc_ms"], "ms", marker=args.move)
    lag, after = recovery([r["nrc"] for r in rows], args.move)
    steady = rows[max(args.move // 2, args.move - 30):args.move]
    stats = dict(vars(args), device=device.type, recovery_frames=lag, after_nrc=after)
    stats["half_response_frames"] = next(
        (i - args.move for i in range(args.move, args.frames - 4)
         if all(r["progress"] >= 0.5 for r in rows[i:i+5])), None)
    stats["last_progress"] = rows[-1]["progress"]
    if wall_rows:
        write_csv(folder / "wall.csv", wall_rows)
        stats["wall"] = wall_summary(wall_rows, steady[0]["frame"], args.move, args.frames)
    for key in ("full", "nrc", "records"):
        stats["before_" + key] = statistics.mean(r[key] for r in steady)
    for key in ("full_ms", "nrc_ms"):
        stats[key] = statistics.median(r[key] for r in rows[5:])
    if args.match_time:
        stats["budget_ms"] = statistics.median(r["nrc_ms"] for r in steady)
        stats["matched_full"] = match_time(room, stats["budget_ms"], reference[0], folder)
    if args.frozen_spp:
        from frozen import resample

        stats["frozen"] = resample(room, frozen, reference[0], args.threshold, marks, args.frozen_spp)
        write_csv(folder / "frozen.csv", stats["frozen"])
    print(json.dumps(stats, indent=2))
    (folder / "summary.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene", choices=SCENES, default="cornell")
    parser.add_argument("--encoding", choices=["hash", "paper"], default="hash")
    parser.add_argument("--finest", type=int, default=128, help="哈希网格最细级每轴的格子数")
    parser.add_argument("--support-grid", type=int, default=0,
                        help="额外对照：只在观测过正贡献的空间格子里查缓存。0 关闭")
    parser.add_argument("--black-tail", action="store_true",
                        help="论文图 11 对照：保留短训练路径，把自举端点的边界值设为零")
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--size", type=int, default=128)
    parser.add_argument("--frames", type=int, default=160)
    parser.add_argument("--move", type=int, default=100)
    parser.add_argument("--reference", type=int, default=1024)
    parser.add_argument("--threshold", type=float, default=0.01)
    parser.add_argument("--tile", type=int, default=6)
    parser.add_argument("--adaptive", action="store_true")
    parser.add_argument("--match-time", action="store_true", help="补测近似等时长的完整路径追踪")
    parser.add_argument("--frozen-spp", type=int, default=0,
                        help="冻结移灯前一帧的显示网络，独立重采样并分解误差。0 关闭")
    parser.add_argument("--tag", default="", help="将另一组参数的输出写入子目录")
    parser.add_argument("--budget", type=int, default=65536)
    parser.add_argument("--unbiased", type=float, default=1 / 16)
    parser.add_argument("--decay", type=float, default=0.99)
    parser.add_argument("--lr", type=float, default=0.003)
    main(parser.parse_args())
