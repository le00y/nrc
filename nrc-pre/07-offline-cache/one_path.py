"""把一条真实的路径从光照回推、表面编码一直跟到显示、自举和损失梯度。"""

import csv
import math
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from cache import RadianceCache
from features import angles, surface_features
from noisy import luminance, relative_l2
from roomtrace import Paths, targets

SAMPLE = Path(__file__).resolve().parents[1] / "evidence"


def read_path(folder):
    # example.csv 为了便于手算，先写路径末端。这里按相机出发的顺序排列。
    with (folder / "path.csv").open(encoding="utf-8-sig", newline="") as f:
        records = sorted(csv.DictReader(f), key=lambda r: int(r["bounce"]))
    if len(records) < 3 or [int(r["bounce"]) for r in records] != list(range(len(records))):
        raise ValueError("需要一条包含至少三个连续顶点的路径")
    if len({r["path"] for r in records}) != 1:
        raise ValueError("不能把多条路径的顶点合并")
    fields = ("px py pz wo_x wo_y wo_z nx ny nz rough kd_r kd_g kd_b ks_r ks_g ks_b "
              "direct_r direct_g direct_b weight_r weight_g weight_b distance prev_pdf "
              "target_r target_g target_b").split()
    data = torch.tensor([[float(r[k]) for k in fields] for r in records], dtype=torch.float32)
    return data[:, :24], data[:, 24:]


def endpoints(rows, threshold=0.01):
    """从记录中的到达距离、法线、出射方向和上一点的 PDF 还原两次终止判断。"""
    cosine = (rows[:, 3:6] * rows[:, 6:9]).sum(1).clamp_min(1e-6)
    area = float(rows[0, 22])**2 / (4 * math.pi * float(cosine[0]))
    radius = 0.0
    stops = []
    for i in range(1, len(rows)):
        radius += float(rows[i, 22]) / math.sqrt(float(rows[i, 23] * cosine[i]))
        if radius**2 > threshold * area:
            stops.append((i, radius**2))
            radius = 0.0
            if len(stops) == 2:
                return area, stops
    raise ValueError("这条路径太短，无法同时演示显示端点与自举端点")


def inspect(folder=SAMPLE):
    rows, labels = read_path(folder)
    full = Paths(rows[:, None], torch.tensor([[len(rows), -1, -1]]), torch.zeros(1, 6))
    values, valid = targets(full)
    torch.testing.assert_close(values[valid], labels)
    print("完整路径：顶点、直接红光、去下一点的红色权重、回推的红色目标")
    for i in reversed(range(len(rows))):
        print(f"  {i}: {rows[i, 16]:.6f}  {rows[i, 19]:.6f}  {values[i, 0, 0]:.6f}")

    area, ((query, first), (boot, second)) = endpoints(rows)
    print(f"参考面积 {area:.6f}，终止阈值 {0.01 * area:.6f}")
    print(f"显示端点 {query}：面积 {first:.6f}；重置后，自举端点 {boot}：面积 {second:.6f}")
    model = RadianceCache("paper").eval()
    with np.load(folder / "paper.npz", allow_pickle=False) as state:
        model.load_state_dict({k: torch.from_numpy(state[k]) for k in state.files})
    x = rows[query:query+1, :16]
    code = surface_features(x)
    padded = F.pad(code, (0, 2), value=1)
    print("出射方向的两个归一化角度：", angles(x[:, 3:6])[0].tolist())
    print("表面记录、语义特征、补齐输入的维数：", x.shape[1], code.shape[1], padded.shape[1])

    # 用一次真实查询核对网络的内部值。只在这一条记录上构建求导图。
    raw = model.net(padded)
    factor = x[:, 10:13] + x[:, 13:16]
    prediction = raw * factor
    torch.testing.assert_close(prediction, model(x))
    print(f"网络红通道 {raw[0, 0]:.6f}，反射率 {factor[0, 0]:.6f}，预测 {prediction[0, 0]:.6f}")

    # 截到自举端点。显示前缀只包含 query 之前的点，boot 的直接光与权重必须清零。
    color, throughput = torch.zeros(3), torch.ones(3)
    for row in rows[:query]:
        color += throughput * row[16:19]
        throughput *= row[19:22]
    short = rows[:boot+1, None].clone()
    short[boot, :, 16:22] = 0
    path = Paths(short, torch.tensor([[boot+1, query, boot]]), torch.cat([color, throughput])[None])
    display = path.resolve(model)
    torch.testing.assert_close(display, color + throughput * prediction.detach().clamp_min(0))
    boot_y, mask = targets(path, model)
    black_y, _ = targets(path, black_tail=True)
    assert not mask[boot, 0] and not boot_y.requires_grad
    print(f"显示红光 {display[0, 0]:.6f}，原单次完整路径 {labels[0, 0]:.6f}")
    print(f"顶点 {query} 的红色目标：完整 {labels[query, 0]:.6f}，"
          f"自举 {boot_y[query, 0, 0]:.6f}，黑尾 {black_y[query, 0, 0]:.6f}")

    # 故意只用一个顶点的自举目标。解析解中的分母固定，梯度再乘反射率。
    loss = relative_l2(prediction, boot_y[query])
    gradient, = torch.autograd.grad(loss, raw)
    denominator = luminance(prediction.detach()).square() + 0.01
    expected = 2 * factor * (prediction.detach() - boot_y[query]) / (3 * denominator)
    torch.testing.assert_close(gradient, expected)
    print(f"单条记录损失 {loss.item():.6f}，对网络红色原始输出的梯度 {gradient[0, 0]:.6f}")
    print("本次只做前向和求导，权重没有更新。")
    return display, boot_y, mask
