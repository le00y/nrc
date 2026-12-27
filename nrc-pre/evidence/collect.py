"""从已完成的课程实验抽取小样。默认写入 out/evidence，不覆盖随课数据。"""

import argparse
import csv
import json
import shutil
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def save_rows(path, rows):
    if not rows:
        raise ValueError(f"未找到 {path.name} 所需的实验数据")
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def contact_sheet(path, columns, rows, width, height, *, crop=None):
    """只使用实验 PNG 的原始像素。整倍放大以便检查噪点，不做平滑。"""
    from matplotlib import font_manager

    cjk = next((p for p in (Path("C:/Windows/Fonts/msyh.ttc"),
                            Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"),
                            Path("/System/Library/Fonts/PingFang.ttc")) if p.is_file()), None)
    font = ImageFont.truetype(str(cjk or font_manager.findfont("DejaVu Sans")), 20)
    left, top, gap = 112, 48, 10
    sheet = Image.new("RGB", (left + len(columns) * (width + gap),
                              top + len(rows) * (height + gap)), "#f4f6fa")
    draw = ImageDraw.Draw(sheet)
    for j, (zh, en) in enumerate(columns):
        draw.text((left + j * (width + gap) + width // 2, top // 2), zh if cjk else en,
                  font=font, fill="#112a45", anchor="mm")
    for i, (name, files) in enumerate(rows):
        y = top + i * (height + gap)
        draw.text((left // 2, y + height // 2), name, font=font, fill="#112a45", anchor="mm")
        if len(files) != len(columns):
            raise ValueError("每一行应有相同数量的图像")
        for j, file in enumerate(files):
            with Image.open(file) as src:
                tile = src.crop(crop) if crop else src
                if tile.width * height != tile.height * width:
                    raise ValueError(f"画幅比例不符：{file}")
                sheet.paste(tile.resize((width, height), Image.Resampling.NEAREST),
                            (left + j * (width + gap), y))
    sheet.save(path, optimize=True)


def lesson_sample(raw, dest):
    import torch

    shutil.copyfile(raw / "06/cornell/example.csv", dest / "path.csv")
    model = raw / "07/cornell/paper"
    stats = json.loads((model / "summary.json").read_text())
    if not (stats["passed"] and stats["factor"] and stats["encoding"] == "paper"):
        raise ValueError("先完成 Cornell 场景的 paper 离线验收")
    weights = torch.load(model / "weights.pt", map_location="cpu", weights_only=True)
    np.savez_compressed(dest / "paper.npz", **{k: w.numpy() for k, w in weights.items()})


def illustrations(raw, dest):
    for name in ("noise", "tracking", "flicker"):
        shutil.copyfile(raw / f"05/{name}.png", dest / f"{name}.png")
    shutil.copyfile(raw / "02/loss.png", dest / "optimizers.png")
    names = ("target", "raw", "frequency", "blob", "hash", "tcnn")
    contact_sheet(dest / "encoding.png",
                  [("目标", "Target"), ("坐标", "Raw"), ("频率", "Frequency"),
                   ("单峰", "One-blob"), ("哈希", "Hash"), ("tiny-cuda-nn", "tiny-cuda-nn")],
                  [("1024 px", [raw / f"04/{k}.png" for k in names])],
                  192, 192, crop=(360, 208, 552, 400))
    contact_sheet(dest / "offline.png",
                  [("完整路径 · 1 spp", "Full · 1 spp"), ("首交点预测", "Primary prediction"),
                   ("一跳后查询 · 1 spp", "One bounce · 1 spp"), ("参考 · 4096 spp", "Ref · 4096 spp")],
                  [(scene, [raw / f"07/{scene}/hash/{k}.png"
                            for k in ("full", "primary", "cache", "reference")])
                   for scene in ("cornell", "door")], 288, 288)
    room = raw / "08/split/hash"
    contact_sheet(dest / "split.png",
                  [("参考 · 4096 spp", "Ref · 4096 spp"), ("默认缓存", "NRC"),
                   ("观测网格 · 7", "Support · 7"), ("观测网格 · 8", "Support · 8")],
                  [(f"#{f}", [room / f"{f:03d}-ref.png", room / f"{f:03d}-nrc.png",
                              room / f"support-7/{f:03d}-nrc.png", room / f"support-8/{f:03d}-nrc.png"])
                   for f in (99, 100, 159)], 256, 256)


def data_tables(raw, dest):
    for src, name in (("04/comparison.csv", "encoding"), ("05/results.csv", "noisy"),
                      ("10/native/costs.csv", "costs"), ("10/native/errors.csv", "errors")):
        shutil.copyfile(raw / src, dest / f"{name}.csv")
    trials = []
    for path in sorted((raw / "09").glob("1920x1080-*/trials.csv")):
        trials.extend(dict(method=path.parent.name.split("-", 1)[1], **r) for r in read_csv(path))
    save_rows(dest / "trials.csv", trials)
    save_rows(dest / "voxel.csv", [r for p in sorted((raw / "10/voxel").glob("*/*/summary.csv"))
                                   for r in read_csv(p)])
    offline, online, walls, frozen = [], [], [], []
    for path in sorted((raw / "07").glob("*/*/summary.json")):
        data = json.loads(path.read_text())
        offline.append({k: data.get(k, 128) for k in (
            "scene", "encoding", "finest", "factor", "size", "train_spp", "reference_spp",
            "steps", "batch", "full", "primary", "cache", "full_ms", "cache_ms", "passed")})
    save_rows(dest / "offline.csv", offline)
    for path in sorted((raw / "08").rglob("summary.json")):
        folder = path.parent
        run = folder.relative_to(raw / "08").as_posix()
        data = json.loads(path.read_text())
        if data.get("tag") == "frozen":
            frozen.extend(dict(run=run, **r) for r in read_csv(folder / "frozen.csv"))
            continue
        line = {k: data.get(k, "") for k in (
            "size", "reference", "frames", "move", "tile", "unbiased", "decay", "threshold",
            "before_records", "before_full", "before_nrc", "after_nrc", "recovery_frames",
            "half_response_frames", "full_ms", "nrc_ms", "budget_ms")}
        match = data.get("matched_full", {})
        online.append(dict(run=run, **line, matched_spp=match.get("spp", ""),
                           matched_ms=match.get("ms", ""), matched_error=match.get("relmse", "")))
        if data.get("wall"):
            rows = read_csv(folder / "wall.csv")
            for region, stats in data["wall"].items():
                selected = [r for r in rows if r["region"] == region]
                walls.append(dict(run=run, region=region, before_ref=stats["before"]["ref"],
                                  before_nrc=stats["before"]["nrc"], switch_nrc=stats["switch"]["nrc"],
                                  after_nrc=stats["after"]["nrc"],
                                  peak_nrc=max(float(r["nrc_max"]) for r in selected),
                                  peak_full=max(float(r["full_max"]) for r in selected)))
    save_rows(dest / "online.csv", online)
    save_rows(dest / "walls.csv", walls)
    if frozen:
        save_rows(dest / "frozen.csv", frozen)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, default=ROOT / "out")
    parser.add_argument("--dest", type=Path)
    parser.add_argument("--sample-only", action="store_true", help="只导出一条路径和离线权重")
    args = parser.parse_args()
    destination = args.dest or args.raw / "evidence"
    destination.mkdir(parents=True, exist_ok=True)
    lesson_sample(args.raw, destination)
    if not args.sample_only:
        illustrations(args.raw, destination)
        data_tables(args.raw, destination)
    print(destination)
