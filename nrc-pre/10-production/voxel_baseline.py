"""同一份离线记录，比较按空间格求均值和用网络回归。这个对照独立于 SHaRC。"""

import json
import statistics
import time

import torch

from cache import RadianceCache, primary_image
from noisy import rel_mse
from roomtrace import INTEGRATE, ONE_BOUNCE, RECORD, Room
from study_utils import output, save_rgb, write_csv
from torch_fit import device_for, sync


def cell_id(records, side):
    """按位置和法线主轴寻址。全为轴对齐平面的教学房间共有六个法线方向。"""
    x, y, z = (records[:, :3] * side).long().clamp_(0, side - 1).unbind(dim=1)
    normal = records[:, 6:9]
    axis = normal.abs().argmax(dim=1)
    sign = normal.gather(1, axis[:, None]).squeeze(1) < 0
    face = axis * 2 + sign.long()
    return ((face * side + z) * side + y) * side + x


def reflectance(records):
    return records[:, 10:13] + records[:, 13:16]


class VoxelMean:
    """每格只存一个 RGB 均值和样本数；查询时优先用有足够观测的细格。"""

    @torch.no_grad()
    def __init__(self, x, y, finest=32, minimum=8):
        if finest not in (4, 8, 16, 32, 64) or minimum < 1:
            raise ValueError("网格边长须为 4/8/16/32/64，样本数须为正")
        self.levels = []
        self.minimum = minimum
        # 本课几种材质的三个通道都有正反射率。不要用此除法处理零反射率通道。
        factor = reflectance(x)
        if (factor <= 0).any():
            raise ValueError("此实验只适用于各通道反射率均为正的房间")
        values = y / factor
        side = finest
        while side >= 1:
            index = cell_id(x, side)
            sums = x.new_zeros(6 * side**3, 3)
            count = x.new_zeros(len(sums))
            sums.index_add_(0, index, values)
            count.index_add_(0, index, torch.ones_like(index, dtype=x.dtype))
            sums /= count[:, None].clamp_min(1)
            self.levels.append((side, sums, count))
            side //= 2

    def __call__(self, x):
        # 有的房间只出现五种朝向。只在实际查询也缺失时报告，不能把未知当作零光。
        result = x.new_full((len(x), 3), torch.nan)
        for side, table, count in reversed(self.levels):
            index = cell_id(x, side)
            enough = count[index] >= self.minimum
            result = torch.where(enough[:, None], table[index], result)
        return reflectance(x) * result


@torch.no_grad()
def experiment(scene, cpu, finest):
    raw = output(6) / scene / "records.pt"
    offline = output(7) / scene / "hash"
    if not raw.is_file() or not (offline / "summary.json").is_file():
        raise ValueError(f"先对 {scene} 运行阶段 6、阶段 7 的默认哈希模型")
    stats = json.loads((offline / "summary.json").read_text(encoding="utf-8"))
    data = torch.load(raw, map_location="cpu", weights_only=True)
    if (not stats["passed"] or stats["size"] != data["size"] or stats["train_spp"] != data["spp"]
            or stats["reference_spp"] != data["reference_spp"] or data["scene"] != scene):
        raise ValueError("阶段 6 和 7 的设置不同或离线检查未通过，请重新训练")
    device = device_for(cpu)
    model = RadianceCache("hash").to(device).eval()
    model.load_state_dict(torch.load(offline / "weights.pt", map_location=device, weights_only=True))
    grid = VoxelMean(data["x"].to(device), data["y"].to(device), finest)
    methods = {"full": None, "voxel": grid, "network": model}
    ref = data["reference"].to(device)
    room = Room(data["size"], device, scene)
    folder = output(10) / "voxel" / scene / str(finest)
    folder.mkdir(exist_ok=True, parents=True)
    first = room.trace(RECORD, seed=12000)

    def error(image):
        if not torch.isfinite(image).all():
            raise ValueError("被查询的法线方向没有足够记录，或网络输出无效；请检查阶段 6 和 7")
        return rel_mse(image, ref).mean().item()

    primary = {}
    for name, cache in methods.items():
        if cache is not None:
            image = primary_image(cache, first)
            primary[name] = error(image)
            save_rgb(folder / f"{name}-primary.png", image.cpu().numpy(), room.size, hdr=True)
    samples = []
    for repeat in range(-1, 16):
        names = list(methods)
        shift = repeat % len(names)
        for name in names[shift:] + names[:shift]:
            cache = methods[name]
            seed = 15000 + repeat
            sync(device)
            begin = time.perf_counter()
            if cache is None:
                image = room.trace(INTEGRATE, seed).color
            else:
                image = room.trace(ONE_BOUNCE, seed).resolve(cache)
            sync(device)
            ms = 1000 * (time.perf_counter() - begin)
            quality = error(image)
            if repeat == 0:
                save_rgb(folder / f"{name}.png", image.cpu().numpy(), room.size, hdr=True)
            if repeat >= 0:
                samples.append(dict(method=name, seed=seed, ms=ms, relmse=quality))
    write_csv(folder / "samples.csv", samples)
    result = []
    for name in methods:
        runs = [r for r in samples if r["method"] == name]
        result.append(dict(method=name, scene=scene, side=finest, size=room.size, device=device.type,
                           train_spp=data["spp"], reference_spp=data["reference_spp"],
                           primary=primary.get(name, ""), ms=statistics.median(r["ms"] for r in runs),
                           relmse=statistics.mean(r["relmse"] for r in runs)))
    print("离线对照：完整追踪、教学体素均值、阶段 7 哈希网络。计时不含建表和训练。")
    for row in result:
        print(f"{row['method']}: relMSE={row['relmse']:.6f}, {row['ms']:.3f} ms")
    write_csv(folder / "summary.csv", result)
    print(folder)
