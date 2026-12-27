"""按同一份线性 EXR 参考图比较多个方法。默认用随课的 CUDA 小样，不需要 GPU。"""

import argparse
import csv
import json
import math
import statistics
from pathlib import Path

import numpy as np
import OpenEXR
import torch

from noisy import luminance, rel_mse
from study_utils import output, write_csv


def read_rgb(path):
    """保留 HDR 和负分量。拒绝重采样、隐式通道变换、非有限值和不同的画幅。"""
    if path.suffix.lower() != ".exr":
        raise ValueError(f"请提供线性 RGB 的 OpenEXR 图像：{path}")
    with OpenEXR.File(str(path), separate_channels=True) as file:
        channels = file.channels()
        if len(file.parts) != 1 or not set("RGB") <= channels.keys():
            raise ValueError(f"需要单部件、独立 R/G/B 通道：{path}")
        color = [channels[c] for c in "RGB"]
        if any(c.xSampling != 1 or c.ySampling != 1 or c.pixels.ndim != 2
               or c.pixels.dtype.kind != "f" for c in color):
            raise ValueError(f"需要全分辨率浮点颜色通道：{path}")
        rgb = np.stack([c.pixels for c in color], axis=-1).astype(np.float32, copy=False)
        window = tuple(np.asarray(file.header()[k]).ravel().tolist()
                       for k in ("dataWindow", "displayWindow"))
    if not np.isfinite(rgb).all():
        raise ValueError(f"颜色包含 NaN 或无穷大：{path}")
    return torch.from_numpy(rgb), window


def metric_row(rgb, ref):
    # 复用阶段 7 的定义。误差按像素平均，亮度偏差保留正负号。
    if rgb.shape != ref.shape:
        raise ValueError("待测图与参考图的分辨率不同")
    delta = rgb - ref
    metrics = dict(relmse=rel_mse(rgb, ref).mean().item(), mse=delta.square().mean().item(),
                   bias=luminance(delta).mean().item(), mae=delta.abs().mean().item())
    if not all(map(math.isfinite, metrics.values())):
        raise ValueError("误差溢出，请核对图像的线性单位")
    return metrics


def timing_from_csv(path, column="total_ms", warmup=0):
    with path.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    if not isinstance(warmup, int) or not 0 <= warmup < len(rows):
        raise ValueError(f"预热后没有可用的计时行：{path}")
    try:
        series = [float(r[column]) for r in rows[warmup:]]
    except (KeyError, ValueError, TypeError) as exc:
        raise ValueError(f"{path} 需要数值列 {column}") from exc
    if not all(math.isfinite(x) and x > 0 for x in series):
        raise ValueError(f"帧耗时必须为有限正数，单位毫秒：{path}")
    return dict(total_ms=statistics.median(series), p95_total_ms=float(np.percentile(series, 95)))


def read_manifest(path):
    data = json.loads(path.read_text(encoding="utf-8-sig"))
    if data.get("linear_rgb") is not True:
        raise ValueError("确认捕获的是线性 RGB，并在清单中注明 linear_rgb 为 true")
    timings = {}
    for name, spec in data["methods"].items():
        timings[name] = timing_from_csv(path.parent / spec["timings"],
                                        spec.get("column", "total_ms"), spec.get("warmup", 0))
    frames = []
    for frame in data["frames"]:
        images = {k: path.parent / v for k, v in frame["images"].items()}
        frames.append((frame["id"], path.parent / frame["reference"], images))
    return data, timings, frames


def native_runs(folders):
    """只接受同一相机、尺寸、采样数和灯光时间线的 room_render 结果。"""
    timings, frames = {}, []
    common = None
    for folder in folders:
        s = json.loads((folder / "summary.json").read_text(encoding="utf-8"))
        settings = {k: s[k] for k in ("width", "height", "frames", "move", "reference")}
        if not settings["reference"]:
            raise ValueError(f"请先为 {folder} 使用正的 --reference 生成参考图")
        if common is None:
            common = settings
            timings["Full"] = dict(total_ms=s["full_ms"], p95_total_ms=s["p95_full_ms"])
            for frame, side in ((s["move"] - 1, "before"), (s["move"], "after"),
                                (s["frames"] - 1, "after")):
                frames.append((frame, folder / f"ref-{side}.exr",
                               {"Full": folder / f"{frame:03d}-full.exr"}))
        elif common != settings:
            raise ValueError("各组的画幅、灯光时间线和参考采样数必须一致")
        else:
            # 固定种子的参考图必须相同，防止混用旧场景或旧相机。
            for side in ("before", "after"):
                a, wa = read_rgb(folders[0] / f"ref-{side}.exr")
                b, wb = read_rgb(folder / f"ref-{side}.exr")
                if wa != wb or not torch.equal(a, b):
                    raise ValueError(f"{folder} 与第一组的参考图不同，请检查场景、相机及版本")
                del a, b
        name = s["encoding"] + ("-jit" if s["jit_inference"] else "-plain")
        if name in timings:
            raise ValueError(f"方法重复：{name}")
        timings[name] = {key: s[key] for key in ("total_ms", "p95_total_ms", "query_ms",
                                                "train_ms", "network_ms", "p95_network_ms")}
        for frame, _, images in frames:
            images[name] = folder / f"{frame:03d}-nrc.exr"
    meta = dict(scene="Cornell / CUDA", camera="固定像素中心", width=common["width"],
                height=common["height"], spp=1, reference_spp=common["reference"],
                note="完整路径的计时和图片取自第一组。计时统计覆盖预热后的序列，图片取自最后一轮。")
    return meta, timings, frames


def compare(meta, timings, frames):
    if not frames or len(timings) < 2:
        raise ValueError("至少需要一帧和两种方法")
    if not all(isinstance(meta[k], int) and meta[k] > 0
               for k in ("width", "height", "spp", "reference_spp")):
        raise ValueError("画幅和采样数必须是正整数")
    if not meta["scene"] or not str(meta["camera"]).strip():
        raise ValueError("请注明场景和相机")
    for name, values in timings.items():
        if not name or not all(math.isfinite(x) and x > 0 for x in values.values()):
            raise ValueError(f"无效的方法名或计时：{name}")
    rows, seen = [], set()
    for frame, path, images in frames:
        if not isinstance(frame, int) or frame < 0 or frame in seen:
            raise ValueError(f"帧号须为唯一的非负整数：{frame}")
        seen.add(frame)
        if images.keys() != timings.keys():
            raise ValueError(f"第 {frame} 帧的图片与计时方法不一致")
        ref, window = read_rgb(path)
        if ref.shape[:2] != (meta["height"], meta["width"]):
            raise ValueError(f"参考图与清单画幅不符：{path}")
        for name, candidate in images.items():
            rgb, canvas = read_rgb(candidate)
            if canvas != window:
                raise ValueError(f"数据窗口或显示窗口与参考图不符：{candidate}")
            rows.append(dict(frame=frame, method=name, **metric_row(rgb, ref)))
    return rows


def report(meta, timings, rows, folder):
    folder.mkdir(exist_ok=True, parents=True)
    write_csv(folder / "errors.csv", rows)
    columns = ("total_ms", "p95_total_ms", "query_ms", "train_ms", "network_ms", "p95_network_ms")
    costs = [dict(method=name, **{k: stats.get(k, "") for k in columns})
             for name, stats in timings.items()]
    write_csv(folder / "costs.csv", costs)
    lines = [f"# {meta['scene']} · 画质与耗时", "",
             f"相机：{meta['camera']}。画幅：{meta['width']} × {meta['height']}。每像素 "
             f"{meta['spp']} 个显示样本，参考图每像素 {meta['reference_spp']} 个样本。",
             "", meta.get("note", ""), "",
             "## 耗时（毫秒）", "",
             "| 方法 | 整帧中位数 | 整帧 P95 | 查询 | 训练 | 网络合计 | 网络 P95 |",
             "|---|---:|---:|---:|---:|---:|---:|"]
    for cost in costs:
        values = [f"{cost[k]:.4f}" if cost[k] != "" else "—" for k in columns]
        lines.append("| " + cost["method"] + " | " + " | ".join(values) + " |")
    lines.extend(["", "P95 为第 95 百分位。横线表示没有单独测量。各列分别统计。", "",
                  "## 逐帧画质（线性 RGB）", "",
                  "| 帧 | 方法 | relMSE | MSE | 亮度偏差 | RGB 平均绝对误差 |",
                  "|---:|---|---:|---:|---:|---:|"])
    for r in rows:
        lines.append("| {frame} | {method} | {relmse:.6g} | {mse:.6g} | {bias:+.6g} | {mae:.6g} |"
                     .format(**r))
    lines.extend(["", "正偏差表示平均偏亮，负偏差表示平均偏暗。相对误差用同一参考亮度的平方加 0.01 作分母。",
                  "单帧不能代表整段动画。只有相机、光照、曝光和计时范围一致时才适合比较。", ""])
    text = "\n".join(lines)
    (folder / "report.md").write_text(text, encoding="utf-8")
    print(text)
    print(folder)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--runs", type=Path, nargs="+", help="阶段 9 有参考图的原生输出目录")
    mode.add_argument("--manifest", type=Path, help="含相机、方法、EXR 与计时 CSV 的 JSON 文件")
    mode.add_argument("--voxel", action="store_true", help="额外实验：用阶段 6、7 的数据比较体素均值和网络")
    parser.add_argument("--scene", choices=("cornell", "door", "split"), help="体素实验的场景")
    parser.add_argument("--side", choices=(4, 8, 16, 32, 64), type=int, help="体素实验最细级的边长")
    parser.add_argument("--cpu", action="store_true", help="体素实验使用 CPU")
    parser.add_argument("--output", type=Path, help="默认写入 out/10 下的对应目录")
    args = parser.parse_args()
    if not args.voxel and (args.scene or args.side or args.cpu):
        parser.error("--scene、--side、--cpu 只用于 --voxel")
    if args.voxel and args.output:
        parser.error("体素实验自动按场景和网格尺寸保存")
    torch.set_num_threads(min(torch.get_num_threads(), 4))
    try:
        if args.voxel:
            from voxel_baseline import experiment

            experiment(args.scene or "cornell", args.cpu, args.side or 32)
            raise SystemExit(0)
        if args.runs:
            meta, timings, frames = native_runs(args.runs)
            name = "native"
        else:
            path = args.manifest or Path(__file__).with_name("example.json")
            meta, timings, frames = read_manifest(path)
            name = "external" if args.manifest else "example"
        rows = compare(meta, timings, frames)
        report(meta, timings, rows, args.output or output(10) / name)
    except (OSError, RuntimeError, ValueError, KeyError, TypeError, AttributeError) as exc:
        parser.error(str(exc))
