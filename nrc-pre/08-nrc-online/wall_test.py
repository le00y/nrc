"""分开测量门前的合法间接光和封闭半室的漏光。只用来评估，不向训练器提供掩码。"""

import statistics

import torch

from noisy import luminance
from roomtrace import ONE_BOUNCE


@torch.no_grad()
def wall_regions(room, reference):
    masks = []
    for side, light in enumerate((-0.35, 0.35)):
        paths = room.trace(ONE_BOUNCE, seed=90 + side, light_x=light)
        surface = paths.indices[:, 0] > 0
        x = paths.rows[0, :, 0] * 2 - 1
        if room.scene == "split":
            # 灯在左侧时取右半室，移灯后反过来。排除隔墙本身和直视灯的像素。
            dark = surface & (x * light < 0) & (x.abs() > 0.0101)
            regions = {"dark": dark, "seam": dark & (x.abs() < 0.1)}
        elif room.scene == "door":
            front = surface & ((paths.rows[0, :, 2] - 0.5).abs() < 1e-5)
            regions = {"front": front & (paths.rows[0, :, 8] > 0.99)}
        else:
            raise ValueError("只有 door 和 split 场景有隔墙")
        regions = {name: mask for name, mask in regions.items() if mask.any()}
        if not regions:
            raise ValueError("没有可供检查的墙面像素，请增大尺寸")
        if room.scene == "split" and reference[side][regions["dark"]].max() > 1e-6:
            raise AssertionError("完整追踪的暗室有光。先检查遮挡和几何，再评价网络。")
        masks.append(regions)
    return masks


def wall_metrics(frame, image, baseline, ref, regions):
    rows = []
    for name, region in regions.items():
        expected = luminance(ref[region])
        approx = luminance(image[region])
        full = luminance(baseline[region])
        rows.append(dict(frame=frame, region=name, pixels=len(expected), ref=expected.mean().item(),
                         full=full.mean().item(), nrc=approx.mean().item(),
                         bias=(approx - expected).mean().item(),
                         mae=(approx - expected).abs().mean().item(),
                         nrc_max=approx.max().item(), full_max=full.max().item()))
    return rows


def wall_summary(rows, start, move, frames):
    stats = {}
    for region in sorted({r["region"] for r in rows}):
        metrics = [r for r in rows if r["region"] == region]
        summary = {}
        for key, a, b in (("before", start, move), ("switch", move, move + 1),
                          ("after", max(move, frames - 20), frames)):
            segment = [r for r in metrics if a <= r["frame"] < b]
            if segment:
                summary[key] = {k: statistics.mean(r[k] for r in segment)
                                for k in ("ref", "full", "nrc", "bias", "mae")}
        stats[region] = summary
    return stats
