"""阶段 0–10 的小输入测试。从 nrc-pre 运行，见 BUILD_AND_VERIFY.md 的 V2。

使用 CPU 和随课数据；不启动渲染器、不训练整幅图、不下载第三方文件。
"""

import tempfile
import unittest
from pathlib import Path

import lab

lab.setup()

import numpy as np
import torch

import benchmark
import numpy_fit
import one_batch
import one_path
import scalar
from cache import RadianceCache, variant
from compare_runs import compare, metric_row, read_manifest, read_rgb, timing_from_csv
from features import HashGrid, frequency, one_blob, surface_features, triangle
from foundations import multiply, slope
from frozen import ErrorParts
from noisy import EMA, luminance, rel_mse, relative_l2
from online import mark_observations, recovery, training_mask
from roomtrace import Paths, targets, write_exr
from voxel_baseline import VoxelMean, cell_id


class Fundamentals(unittest.TestCase):
    def test_matrix_and_derivative(self):
        self.assertEqual(multiply([[1, 2], [-1, 3]], [[2, 0, -1], [1, 3, 1]]),
                         [[4, 6, 1], [1, 9, 4]])
        with self.assertRaises(ValueError):
            multiply([[1, 2]], [[3]])
        self.assertAlmostEqual(slope(lambda x: (2 * x - 5)**2, 3), 4, places=7)

    def test_shared_node_and_repeated_backward(self):
        x = scalar.Value(3)
        y = x * x + x
        y.backward()
        self.assertEqual(x.grad, 7)
        loss = (y - 10)**2
        for _ in range(2):
            loss.backward()
            self.assertEqual(x.grad, 28)

    def test_scalar_vs_torch_and_upstream(self):
        scalar.check_gradients()
        scalar.compare_mlp()

    def test_matrix_gradients_and_three_adam_steps(self):
        numpy_fit.check_gradients()
        one_batch.compare()


class Encodings(unittest.TestCase):
    def test_waves_and_spherical_seam(self):
        x = torch.tensor([[0.0], [0.5], [1.0]])
        torch.testing.assert_close(triangle(x, bands=1)[:, 0], torch.tensor([1., 0., -1.]))
        self.assertEqual(frequency(x.repeat(1, 2)).shape, (3, 32))
        mass = one_blob(x, quartic=True, periodic=True)
        torch.testing.assert_close(mass[0], mass[2])
        torch.testing.assert_close(mass[1], torch.tensor([0., 0.5, 0.5, 0.]))
        torch.testing.assert_close(mass.sum(1), torch.ones(3))
        self.assertLess(one_blob(x)[0].sum().item(), 1)

    def test_four_corner_interpolation_and_gradients(self):
        grid = HashGrid(2, levels=1, features=1, base=1, finest=1, log_size=2)
        with torch.no_grad():
            grid.table[:, 0].copy_(torch.tensor([0., 1., 2., 3.]))
        prediction = grid(torch.tensor([[0.25, 0.75], [1., 1.]]))
        torch.testing.assert_close(prediction[:, 0], torch.tensor([1.75, 3.]))
        prediction[0, 0].backward()
        # 存储顺序按横轴优先，分别对应左下、右下、左上、右上。
        torch.testing.assert_close(grid.table.grad[:, 0],
                                   torch.tensor([0.1875, 0.0625, 0.5625, 0.1875]))

    def test_eight_corners_and_collisions(self):
        # 首级八个角点均有独立地址。第二级容量不足，需要走哈希分支。
        grid = HashGrid(3, levels=2, features=1, base=1, finest=4, log_size=3)
        with torch.no_grad():
            grid.table[:8, 0].copy_(torch.arange(8))
            grid.table[8:, 0].fill_(5)
        y = grid(torch.tensor([[0.5, 0.5, 0.5], [0.3, 0.4, 0.9]]))
        self.assertAlmostEqual(y[0, 0].item(), 3.5)
        torch.testing.assert_close(y[:, 1], torch.full((2,), 5.))
        y.sum().backward()
        torch.testing.assert_close(grid.table.grad.view(2, 8).sum(1), torch.tensor([2., 2.]))

    def test_surface_layout_and_reflectance(self):
        rows, _ = one_path.read_path(one_path.SAMPLE)
        x = rows[:, :16]
        code = surface_features(x)
        self.assertEqual(code.shape, (5, 62))
        torch.testing.assert_close(code[:, -6:], x[:, 10:16])
        model = RadianceCache("hash")
        self.assertEqual(surface_features(x, model.grid).shape, (5, 58))
        black = x.clone()
        black[:, 10:16] = 0
        torch.testing.assert_close(model(black), torch.zeros(5, 3))
        self.assertEqual(variant("hash", 256), "hash-r256")
        with self.assertRaises(ValueError):
            variant("paper", 256)


class Training(unittest.TestCase):
    def test_relative_gradient_stops_at_denominator_and_target(self):
        pred = torch.tensor([[0.2, 0.4, 0.8], [0., 0., 0.]], requires_grad=True)
        target = torch.ones_like(pred, requires_grad=True)
        relative_l2(pred, target).backward()
        # 用固定分母的解析梯度核对，不对随扰动重新计算的分母做中心差分。
        weight = luminance(pred.detach()).square() + 0.01
        expected = 2 * (pred.detach() - 1) / (pred.numel() * weight)
        torch.testing.assert_close(pred.grad, expected)
        self.assertIsNone(target.grad)
        self.assertFalse(torch.isclose(relative_l2(pred, target), rel_mse(pred, target).mean()))

    def test_first_two_ema_updates(self):
        net = torch.nn.Linear(1, 1, bias=False)
        average = EMA(net, decay=0.5)
        with torch.no_grad():
            net.weight.fill_(2.)
            average.update(net)
            self.assertEqual(average.model.weight.item(), 2.)
            net.weight.fill_(4.)
            average.update(net)
        self.assertAlmostEqual(average.model.weight.item(), 10 / 3, places=6)
        self.assertFalse(average.model.weight.requires_grad)
        self.assertEqual(net.weight.item(), 4.)

    def test_frozen_error_parts(self):
        ref = torch.tensor([[0., 0., 0.], [1., 2., 3.]])
        parts = ErrorParts(ref)
        parts.add(ref)
        with self.assertRaises(ValueError):
            parts.result()
        parts.add(ref + 2)
        stats = parts.result()
        # 两张图在每个通道上相差 2。均值偏离参考 1，每个样本也偏离均值 1。
        self.assertAlmostEqual(stats["variance"], stats["mean_error"])
        self.assertAlmostEqual(stats["relmse"], 2 * stats["variance"])
        self.assertAlmostEqual(stats["bias"], 1.)


def three_points():
    """同一条三点路径的两种记录：第一条完整测量，第二条在末点自举。"""
    rows = torch.zeros(3, 2, 24)
    rows[0, :, 16:19] = 0.25
    rows[1, :, 16:19] = 0.4
    rows[2, 0, 16:19] = 2.0
    rows[0, :, 19:22] = 0.5
    rows[1, :, 19:22] = 0.8
    rows[:, 1, :3] = 0.9
    indices = torch.tensor([[3, -1, -1], [3, 1, 2]], dtype=torch.int32)
    prefix = torch.tensor([[1.25, 1.25, 1.25, 0., 0., 0.],
                           [0.25, 0.25, 0.25, 0.5, 0.5, 0.5]])
    return Paths(rows, indices, prefix)


class LightTransport(unittest.TestCase):
    def test_full_bootstrap_and_black_tail(self):
        paths = three_points()
        with self.assertRaises(ValueError):
            targets(paths)
        teacher = torch.nn.Parameter(torch.tensor([[2., 2., 2.]]))
        y, valid = targets(paths, lambda x: teacher.expand(len(x), 3))
        self.assertFalse(y.requires_grad)
        self.assertEqual(valid.tolist(), [[True, True], [True, True], [True, False]])
        torch.testing.assert_close(y[0], torch.full((2, 3), 1.25))
        torch.testing.assert_close(y[1], torch.full((2, 3), 2.))
        black, active = targets(paths, black_tail=True)
        self.assertTrue(torch.equal(active, valid))
        torch.testing.assert_close(black[:, 0], y[:, 0])
        torch.testing.assert_close(black[:, 1, 0], torch.tensor([0.45, 0.4, 0.]))
        display = paths.resolve(lambda x: x.new_full((len(x), 3), 1.8))
        torch.testing.assert_close(display[:, 0], torch.tensor([1.25, 1.15]))

    def test_real_path(self):
        image, values, valid = one_path.inspect()
        self.assertAlmostEqual(image[0, 0].item(), 0.050580, places=5)
        self.assertAlmostEqual(values[1, 0, 0].item(), 0.030582, places=5)
        self.assertEqual(valid[:, 0].tolist(), [True, True, False])

    def test_only_measured_light_can_open_cells(self):
        paths = three_points()
        support = torch.zeros(2, 2, 2, dtype=torch.int32)
        y, mask = targets(paths, lambda x: x.new_full((len(x), 3), 2.))
        mark_observations(support, paths, y, mask)
        self.assertEqual(support.nonzero().tolist(), [[0, 0, 0]])
        support.zero_()
        mark_observations(support, paths, torch.zeros_like(y), mask)
        self.assertEqual(support.sum().item(), 0)

    def test_training_tiles_and_recovery_window(self):
        for chance, label in [(0., 1), (1., 2)]:
            mask = training_mask(12, 3, torch.device("cpu"), unbiased=chance)
            blocks = mask.view(4, 3, 4, 3)
            self.assertTrue(((blocks == label).sum(dim=(1, 3)) == 1).all())
            self.assertEqual(mask.count_nonzero().item(), 16)
        # 让末 20 帧全部处于稳态，避免切换瞬间的高误差进入基准。
        lag, steady = recovery([0.] * 10 + [4.] * 3 + [1.] * 30, 10)
        self.assertEqual((lag, steady), (3, 1.))

    def test_voxel_fallback_and_opposite_faces(self):
        x = torch.zeros(4, 16)
        x[:, 6] = torch.tensor([1., 1., -1., -1.])
        x[:, 10:13] = 0.5
        x[:, 0] = torch.tensor([0.1, 0.4, 0.1, 0.4])
        self.assertNotEqual(cell_id(x, 4)[0].item(), cell_id(x, 4)[2].item())
        radiance = torch.tensor([[1.], [3.], [6.], [8.]]).repeat(1, 3)
        grid = VoxelMean(x, radiance, finest=4, minimum=2)
        # 最细层每格只有一条；退回粗格后，法线相反的记录仍不混合。
        torch.testing.assert_close(grid(x)[:, 0], torch.tensor([2., 2., 7., 7.]))
        x[0, 10] = 0
        with self.assertRaises(ValueError):
            VoxelMean(x, radiance, finest=4)


class Reporting(unittest.TestCase):
    def test_native_timing_warmup(self):
        rows = [dict(frame=i, network_ms=v, total_ms=v + 1)
                for i, v in enumerate([100.] * 5 + [1., 2., 10.])]
        stats = benchmark.timings(rows)
        self.assertEqual(stats["network_ms"], 2.)
        self.assertAlmostEqual(stats["p95_network_ms"], 9.2)
        self.assertEqual(stats["total_ms"], 3.)
        rows[-1]["network_ms"] = float("nan")
        with self.assertRaises(ValueError):
            benchmark.timings(rows)

    def test_exr_and_timing_csv(self):
        with tempfile.TemporaryDirectory() as directory:
            file = Path(directory) / "hdr.exr"
            rgb = torch.tensor([[14., 13., 11.], [-0.1, 0., 0.5], [1., 2., 3.], [0., 0., 0.]])
            write_exr(file, rgb, 2)
            data, _ = read_rgb(file)
            np.testing.assert_array_equal(data.numpy().reshape(-1, 3), rgb.numpy())
            self.assertTrue(all(v == 0 for v in metric_row(data, data).values()))
            with self.assertRaises(ValueError):
                metric_row(data, data[:1])
            table = Path(directory) / "times.csv"
            table.write_text("total_ms\n999\n1\n2\n10\n", encoding="utf-8")
            stats = timing_from_csv(table, warmup=1)
            self.assertEqual(stats["total_ms"], 2.)
            self.assertAlmostEqual(stats["p95_total_ms"], 9.2)
            with self.assertRaises(ValueError):
                timing_from_csv(table, warmup=4)

    def test_example_manifest(self):
        args = read_manifest(lab.ROOT / "10-production" / "example.json")
        rows = compare(*args)
        self.assertEqual(len(rows), 6)
        before = {r["method"]: r["relmse"] for r in rows if r["frame"] == 99}
        self.assertAlmostEqual(before["Full"], 0.34308, delta=0.0001)
        self.assertAlmostEqual(before["NRC-triangle-jit"], 0.18466, delta=0.0001)


if __name__ == "__main__":
    unittest.main()
