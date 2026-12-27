"""各阶段共用相同的坐标、合成信号、图表输出和误差口径。"""

import csv
import os
from pathlib import Path

import numpy as np


def output(stage):
    # 快速检查和正式实验的路径记录、权重与验收结果必须分开。
    name = os.getenv("NRC_RUN", "")
    if name and not name.replace("-", "").replace("_", "").isalnum():
        raise ValueError("NRC_RUN 只接受字母、数字、短横线和下划线")
    folder = Path(__file__).resolve().parent / "out" / name / f"{stage:02d}"
    folder.mkdir(exist_ok=True, parents=True)
    return folder


def image_data(size):
    """逐行取像素中心，生成可重建的线性 RGB 测试信号：圆、斜边、细条纹。"""
    if size < 1:
        raise ValueError("图像边长必须为正")
    axis = (np.arange(size, dtype=np.float32) + 0.5) / size
    u, v = np.meshgrid(axis, axis, indexing="xy")
    circle = (u - 0.32) ** 2 + (v - 0.38) ** 2 < 0.21**2
    wedge = (v > 0.85 - 0.55 * u) & (u > 0.45)
    stripes = 0.5 + 0.5 * np.sin(2 * np.pi * (16 * u + 5 * v))
    rgb = np.stack([0.08 + 0.76 * circle + 0.1 * u, 0.06 + 0.60 * wedge + 0.24 * v,
                    0.10 + 0.32 * (1 - v) + 0.4 * stripes], axis=-1)
    return np.stack([u, v], axis=-1).reshape(-1, 2), rgb.astype(np.float32).reshape(-1, 3)


def save_rgb(path, rgb, size, *, hdr=False):
    from PIL import Image

    height, width = size if isinstance(size, tuple) else (size, size)
    pixels = np.asarray(rgb).reshape(height, width, 3).clip(min=0)
    if hdr:
        pixels = pixels / (1 + pixels)  # 仅供查看；指标始终在线性原值上算
    pixels = np.where(pixels < 0.0031308, pixels * 12.92, 1.055 * pixels**(1 / 2.4) - 0.055)
    Image.fromarray(np.rint(pixels.clip(0, 1) * 255).astype(np.uint8)).save(path)


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def curves(path, rows, x, names, ylabel, *, log=False, marker=None):
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6, 3.4), layout="constrained")
    for name in names:
        ax.plot([r[x] for r in rows], [r[name] for r in rows], label=name)
    if log:
        ax.set_yscale("log")
    if marker is not None:
        ax.axvline(marker, color="0.3", linestyle=":", label="light moved")
    ax.set(xlabel=x, ylabel=ylabel)
    ax.grid(alpha=0.2)
    ax.legend()
    fig.savefig(path, dpi=140)
    plt.close(fig)
