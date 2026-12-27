"""在 Warp 上追踪路径，在 PyTorch 中从后往前还原每个顶点的散射辐亮度。"""

import argparse
from dataclasses import dataclass

import numpy as np
import torch
import warp as wp

from scene import make_room
from study_utils import output, save_rgb, write_csv
from torch_fit import device_for
from transport import walk

INTEGRATE, RECORD, ONLINE, ONE_BOUNCE = range(4)
SCENES = ("cornell", "door", "split")


@dataclass
class Paths:
    rows: torch.Tensor       # 深度、路径、24 个浮点数；空槽初始化为零
    indices: torch.Tensor    # 各路径的记录数、显示查询深度、自举深度；无查询用 -1
    prefix: torch.Tensor     # 显示路径累积颜色与到达查询点之前的吞吐量

    @property
    def color(self):
        return self.prefix[:, :3]

    @property
    def weight(self):
        return self.prefix[:, 3:]

    def select(self, keep):
        return Paths(self.rows[:, keep], self.indices[keep], self.prefix[keep])

    @torch.no_grad()
    def resolve(self, model):
        colors = self.color.clone()
        query = self.indices[:, 1].long()
        valid = query >= 0
        features = self.rows[query[valid], valid, :16]
        if len(features):
            # 逐块查询，避免教学版散列表在大分辨率下一次展开所有角点。
            prediction = torch.cat([model(x) for x in features.split(32768)])
            colors[valid] += self.weight[valid] * prediction.clamp_min(0)
        return colors


@torch.no_grad()
def targets(paths, teacher=None, *, black_tail=False):
    """先放入尾部估计，再逐顶点加局部光。自举端点仅用作边界条件。"""
    rows = paths.rows
    lengths, _, boots = paths.indices.T
    channels = torch.zeros_like(rows[:, :, 16:19])
    valid = torch.arange(len(rows), device=rows.device)[:, None] < lengths[None, :]
    boot_mask = boots >= 0
    if teacher is not None or black_tail:
        rays = boot_mask.nonzero().flatten()
        if len(rays):
            depths = boots[rays].long()
            # 论文图 11 的对照：保留相同的短路径，把边界改为黑色，仍排除端点。
            if not black_tail:
                channels[depths, rays] = teacher(rows[depths, rays, :16]).clamp_min(0)
            valid[depths, rays] = False
    elif boot_mask.any():
        raise ValueError("有自举端点，需要提供冻结的尾部预测")
    tail = torch.zeros_like(paths.color)
    for i in reversed(range(len(rows))):
        local = rows[i, :, 16:19]
        weight = rows[i, :, 19:22]
        tail = channels[i] + local + weight * tail
        channels[i] = tail
    return channels, valid


class Room:
    def __init__(self, size, device, scene="cornell"):
        if size <= 0 or scene not in SCENES:
            raise ValueError(f"尺寸须为正，支持的场景：{SCENES}")
        wp.init()
        self.size, self.device, self.scene = size, device, scene
        self.wp_device = "cuda:0" if device.type == "cuda" else "cpu"
        self.mesh, self.materials = make_room(self.wp_device, scene)
        self.light_z = -0.58 if scene == "door" else -0.1
        self.empty = wp.empty((1, 1, 1), dtype=wp.int32, device=self.wp_device)

    def trace(self, mode, seed, *, spp=1, light_x=-0.35, training=None, threshold=0.01,
              support=None):
        if mode not in (INTEGRATE, RECORD, ONLINE, ONE_BOUNCE) or spp < 1 or threshold <= 0:
            raise ValueError("检查追踪模式、每像素采样数和散布阈值")
        count = self.size**2 * spp
        if training is None:
            training = torch.zeros(count, device=self.device, dtype=torch.int32)
        if (training.shape != (count,) or training.dtype != torch.int32 or
                training.device.type != self.device.type or not training.is_contiguous()):
            raise ValueError("训练标记应为每条路径一个 int32")
        if support is not None and (mode != ONLINE or support.ndim != 3 or
                len(set(support.shape)) != 1 or not len(support) or not support.is_contiguous()
                or support.dtype != torch.int32 or support.device != training.device):
            raise ValueError("在线实验的观测标记应为同设备上连续的 int32 立方网格")
        grid = self.empty if support is None else wp.from_torch(support)
        support_size = 0 if support is None else len(support)
        capacity = 0 if mode == INTEGRATE else 12
        indices = torch.empty(count, 3, device=self.device, dtype=torch.int32)
        prefix = torch.empty(count, 6, device=self.device)
        stream = (wp.stream_from_torch(torch.cuda.current_stream(self.device))
                  if self.device.type == "cuda" else None)
        while True:
            # 仅积分时，设备内核不读写 rows。用一个占位元素避免分配全图路径。
            shape = (capacity, count, 24) if capacity else (1, 1, 1)
            rows = torch.zeros(shape, device=self.device)
            buffers = [wp.from_torch(t) for t in (training, rows, indices, prefix)]
            wp.launch(walk, dim=count, device=self.wp_device, stream=stream, inputs=[
                self.mesh.id, self.materials, self.size, seed, light_x, self.light_z,
                mode, threshold, capacity, grid, support_size, *buffers,
            ])
            if not capacity:
                return Paths(rows[:0], indices, prefix)
            # 教学实现允许同步一次读最大长度；需要时用同一种子重放，不截断长路径。
            needed = int(indices[:, 0].max().item())
            if needed <= capacity:
                return Paths(rows[:needed], indices, prefix)
            capacity = needed

    def reference(self, spp, *, seed=40000, light_x=-0.35):
        if spp < 1:
            raise ValueError("每像素采样数须为正")
        color = torch.zeros(self.size**2, 3, device=self.device)
        chunk = max(1, 262144 // self.size**2)
        for start in range(0, spp, chunk):
            n = min(spp - start, chunk)
            paths = self.trace(INTEGRATE, seed + start, spp=n, light_x=light_x)
            color += paths.color.reshape(n, self.size**2, 3).sum(dim=0)
        return color / spp


def write_exr(path, rgb, size):
    import OpenEXR

    pixels = np.ascontiguousarray(rgb.cpu().numpy().reshape(size, size, 3), np.float32)
    OpenEXR.File({}, {"RGB": pixels}).write(str(path))
    with OpenEXR.File(str(path)) as image:
        np.testing.assert_array_equal(image.channels()["RGB"].pixels, pixels)


def explain(paths, values, out):
    """从当前批中取一条短路径，打印红通道，保留 RGB 与散布计算所需的完整数据。"""
    depth = paths.indices[:, 0]
    indirect = values[0, :, 0] - paths.rows[0, :, 16]
    picks = ((depth >= 3) & (depth <= 6) & (indirect > 0.01)).nonzero().flatten()
    ray = picks[0].item() if len(picks) else depth.argmax().item()
    n = depth[ray].item()
    vertices = paths.rows[:n, ray].cpu().tolist()
    radiance = values[:n, ray].cpu().tolist()
    names = ["px", "py", "pz", "wo_x", "wo_y", "wo_z", "nx", "ny", "nz", "rough",
             "kd_r", "kd_g", "kd_b", "ks_r", "ks_g", "ks_b", "direct_r", "direct_g",
             "direct_b", "weight_r", "weight_g", "weight_b", "distance", "prev_pdf",
             "target_r", "target_g", "target_b"]
    print(f"示例路径 {ray}，从最后的散射点开始看红通道：")
    rows = []
    for i in reversed(range(n)):
        v = vertices[i]
        next_r = radiance[i+1][0] if i+1 < n else 0.0
        print(f"  顶点 {i}：直接光 {v[16]:.6f}，权重 {v[19]:.6f}，"
              f"下一个值 {next_r:.6f}，回推值 {radiance[i][0]:.6f}")
        row = dict(path=ray, bounce=i)
        row.update(zip(names, v + radiance[i], strict=True))
        rows.append(row)
    write_csv(out / "example.csv", rows)


def record(room, spp, ref_spp):
    if min(room.size, spp) < 1 or ref_spp < 2:
        raise ValueError("尺寸和训练 spp 须为正，参考至少 2 spp")
    out = output(6) / room.scene
    out.mkdir(exist_ok=True)
    first = room.reference(ref_spp // 2, seed=40000)
    second = room.reference(ref_spp - ref_spp // 2, seed=80000)
    ref = first + (second - first) * ((ref_spp - ref_spp // 2) / ref_spp)
    pair_mse = (first-second).square().mean().item()
    print(f"参考图两组独立样本均值的 MSE：{pair_mse:.6g}")
    write_exr(out / "reference.exr", ref, room.size)
    save_rgb(out / "reference.png", ref.cpu().numpy(), room.size, hdr=True)
    columns = {k: [] for k in ("x", "y", "path", "bounce")}
    chunk = max(1, 32768 // room.size**2)
    max_error = 0.0
    for start in range(0, spp, chunk):
        count = min(spp - start, chunk)
        paths = room.trace(RECORD, seed=2027 + start, spp=count)
        values, mask = targets(paths)
        # 没碰到散射面的射线只可能看见灯或黑色背景，单独保留它们的颜色。
        if len(values):
            reconstructed = torch.where(mask[0, :, None], values[0], paths.color)
            torch.testing.assert_close(reconstructed, paths.color, atol=2e-5, rtol=2e-5)
            max_error = max(max_error, (reconstructed - paths.color).abs().max().item())
            if not start:
                explain(paths, values, out)
        bounce, ray = mask.nonzero(as_tuple=True)
        columns["x"].append(paths.rows[bounce, ray, :16].cpu())
        columns["y"].append(values[bounce, ray].cpu())
        columns["path"].append((ray + start * room.size**2).cpu().int())
        columns["bounce"].append(bounce.cpu().int())
    data = {k: torch.cat(parts) for k, parts in columns.items()}
    if not len(data["x"]):
        raise RuntimeError("没有可训练的散射顶点")
    data.update(scene=room.scene, size=room.size, spp=spp, reference=ref.cpu(),
                reference_spp=ref_spp, reference_pair_mse=pair_mse, max_error=max_error)
    torch.save(data, out / "records.pt")
    print(f"记录数={len(data['x'])}，前向与回推的最大绝对误差={max_error:.6g}")
    print(out)
    return data


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--size", type=int, default=96)
    parser.add_argument("--spp", type=int, default=64)
    parser.add_argument("--reference", type=int, default=4096)
    parser.add_argument("--scene", choices=SCENES, default="cornell")
    args = parser.parse_args()
    record(Room(args.size, device_for(args.cpu), args.scene), args.spp, args.reference)
