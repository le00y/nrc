"""重放阶段 6 的记录，或用 --native 在 CUDA 上追踪新路径并在线训练。"""

import argparse
import csv
import json
import os
import statistics
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import torch

from features import angles
from noisy import rel_mse
from study_utils import output, save_rgb, write_csv


def prepare():
    source = output(6) / "cornell" / "records.pt"
    if not source.is_file():
        raise SystemExit("先执行 python lab.py 6")
    dump = torch.load(source, weights_only=True, map_location="cpu")
    if len(dump["x"]) < 65536:
        raise SystemExit("记录太少。请用至少 65536 条记录重新做阶段 6。")
    ids = torch.randperm(len(dump["x"]), generator=torch.Generator().manual_seed(7))[:65536]
    raw = dump["x"][ids]
    pos, wo, n, r, kd, ks = raw.split((3, 3, 3, 1, 3, 3), dim=-1)
    features = torch.cat([pos, angles(wo), angles(n), 1 - (-r).exp(), kd, ks], dim=-1)
    path = output(9) / "records.bin"
    with path.open("wb") as stream:
        # NumPy 每行连续，在 GPUMatrix 中对应一列。后面紧接未除反射率的 RGB。
        features.contiguous().numpy().astype("<f4").tofile(stream)
        dump["y"][ids].contiguous().numpy().astype("<f4").tofile(stream)
    assert path.stat().st_size == 65536 * 17 * 4
    print(path)
    return path


def run(exe, jit):
    path = prepare()
    if not exe.is_file():
        raise SystemExit(f"缺少 {exe}；请按 09-nrc-realtime/README.md 编译。")
    results = []
    for encoding in ("triangle", "hash"):
        result = subprocess.run([str(exe.resolve()), str(path), encoding] + (["--jit"] if jit else []),
                                stdout=subprocess.PIPE, text=True, check=True)
        fields = next(x.split() for x in result.stdout.splitlines() if x.startswith("RESULT "))
        _, name, size, query, train, total, example = fields
        print(f"{name}: query={query} ms, train={train} ms, total={total} ms")
        results.append(dict(encoding=name, jit=jit, precision_bytes=int(size), queries=1920 * 1080,
                            records=65536, query_ms=float(query), train_ms=float(train),
                            total_ms=float(total), sample_red=float(example)))
    write_csv(output(9) / ("timing-jit.csv" if jit else "timing.csv"), results)


def timings(rows):
    """每次进程去掉前 5 帧。先合并同一帧的查询与训练，再计算分位数。"""
    if len(rows) < 8:
        raise ValueError("需要至少 8 帧的原生计时")
    result = {}
    for key in rows[0]:
        if key != "frame":
            series = [float(row[key]) for row in rows[5:]]
            if not np.isfinite(series).all() or min(series) < 0:
                raise ValueError(f"无效的耗时或记录数：{key}")
            result[key] = statistics.median(series)
            if key in ("network_ms", "total_ms", "full_ms"):
                result["p95_" + key] = float(np.percentile(series, 95))
    return result


def native(args):
    import OpenEXR

    exe = args.exe.resolve()
    if not exe.is_file():
        raise SystemExit(f"缺少 {exe}，请先构建 room_render。")
    w, h = args.width, args.height
    mode = "jit" if args.jit else "plain"
    folder = output(9) / f"{w}x{h}-{args.encoding}-{mode}"
    folder.mkdir(exist_ok=True)
    trials = []
    for trial in range(1, args.repeat + 1):
        last = trial == args.repeat
        with tempfile.TemporaryDirectory(dir=folder) as tmp:
            # 只在最后一轮生成参考和保留图像，之前各轮保留逐帧计时。
            work = folder if last else Path(tmp)
            subprocess.run([str(exe), str(w), str(h), str(args.frames), str(args.move),
                            str(args.reference if last else 0), args.encoding, mode],
                           cwd=work, check=True)
            with (work / "frames.csv").open(newline="") as stream:
                rows = list(csv.DictReader(stream))
            if [int(r["frame"]) for r in rows] != list(range(args.frames)):
                raise ValueError("帧编号不连续")
            if not last:
                write_csv(folder / f"frames-{trial}.csv", rows)
            trials.append(timings(rows))
    write_csv(folder / "trials.csv", [dict(trial=i, **s) for i, s in enumerate(trials, 1)])
    stats = dict(width=w, height=h, frames=args.frames, move=args.move, reference=args.reference,
                 trials=args.repeat, warmup=5,
                 encoding=args.encoding, jit_inference=args.jit, training_paths=40960, records=65536)
    stats.update({key: statistics.median(t[key] for t in trials) for key in trials[0]})
    buf = np.fromfile(folder / "rgb.bin", dtype="<f4")
    data = buf.reshape(8 if args.reference else 6, h, w, 3)
    if not np.isfinite(data).all() or (data < 0).any():
        raise ArithmeticError("输出包含负数或非有限值，请检查采样、目标与梯度。")
    marks = (args.move - 1, args.move, args.frames - 1)
    names = [f"{frame:03d}-{k}" for k in ("nrc", "full") for frame in marks]
    if args.reference:
        names += ["ref-before", "ref-after"]
    for name, image in zip(names, data, strict=True):
        OpenEXR.File({}, {"RGB": image}).write(str(folder / f"{name}.exr"))
        save_rgb(folder / f"{name}.png", image, (h, w), hdr=True)
    if args.reference:
        for i, image in enumerate(data[:6]):
            ref = data[6 + int(i % 3 != 0)]
            err = rel_mse(torch.from_numpy(image), torch.from_numpy(ref)).mean()
            stats[names[i] + "_relmse"] = err.item()
        dump = output(6) / "cornell" / "records.pt"
        if w == h and dump.is_file():
            warp = torch.load(dump, map_location="cpu", weights_only=True)
            if warp["size"] == w:
                warp_ref = warp["reference"].numpy().reshape(h, w, 3)
                stats["warp_reference_spp"] = warp["reference_spp"]
                stats["warp_native_reference_mse"] = float(np.mean((data[6] - warp_ref)**2))
    text = json.dumps(stats, indent=2, allow_nan=False)
    (folder / "summary.json").write_text(text, encoding="utf-8")
    print(text)
    print(folder)


if __name__ == "__main__":
    default = Path(__file__).resolve().parents[1] / "build" / "nrc-native"
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--prepare-only", action="store_true")
    group.add_argument("--native", action="store_true", help="原生 CUDA 实际追踪、训练和查询")
    parser.add_argument("--jit", action="store_true", help="开启 JIT 融合；原生在线版只融合推理")
    parser.add_argument("--exe", type=Path)
    parser.add_argument("--width", type=int, default=1920)
    parser.add_argument("--height", type=int, default=1080)
    parser.add_argument("--frames", type=int, default=160)
    parser.add_argument("--repeat", type=int, default=1, help="原生模式启动的独立进程数，报告各轮中位数")
    parser.add_argument("--move", type=int, default=100)
    parser.add_argument("--encoding", choices=["triangle", "hash"], default="triangle")
    parser.add_argument("--reference", type=int, default=0, help="计时后独立渲染两种灯位的参考图，每像素采样数")
    args = parser.parse_args()
    if not 1 <= args.repeat <= 20 or (not args.native and args.repeat != 1):
        parser.error("--repeat 仅用于 --native，范围为 1 至 20")
    if args.exe is None:
        binary = "room_render" if args.native else "cache_bench"
        args.exe = (default / "Release" / (binary + ".exe") if os.name == "nt" else default / binary)
    if args.prepare_only:
        prepare()
    elif args.native:
        if not (1 <= args.height <= args.width <= 4096 and 8 <= args.frames <= 10000 and
                1 <= args.move < args.frames - 1 and 0 <= args.reference <= 65536):
            parser.error("宽度应不小于高度，最多 4096；至少 8 帧，移灯前后都要留帧。")
        native(args)
    else:
        run(args.exe, args.jit)
