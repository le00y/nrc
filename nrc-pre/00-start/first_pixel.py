"""第一课：只用标准库，把一条光路缩成一维，再更新一个可学习的数。"""

import argparse
import importlib.util
import platform
import shutil


def pixel():
    # 第一面墙已经算出直接光。下一面墙的光还要乘本次散射权重。
    direct, scatter = 0.25, 0.5
    tails = [0.0, 4.0]  # 假设等概率：一次挡光，一次看见光源
    paths = [direct + scatter * tail for tail in tails]
    print("两条完整路径：", paths, "像素均值：", sum(paths) / len(paths))
    # 只在同一个点学习一个常数，梯度等于各样本平方误差导数的平均值。
    estimate = 0.0
    for step in range(6):
        gradient = sum(2 * (estimate - tail) for tail in tails) / len(tails)
        print(f"更新前 {step}：缓存={estimate:.4f}  像素={direct + scatter * estimate:.4f}"
              f"  梯度={gradient:+.4f}")
        estimate -= 0.25 * gradient
    print("极限：缓存=2，像素=1.25。缓存里不含第一面墙的直接光或权重。")


def check():
    print("Python", platform.python_version())
    for name in ("nvidia-smi", "nvcc", "cmake", "cl", "nsys", "ncu"):
        print(name, shutil.which(name) or "当前 PATH 未找到")
    ok = False
    if importlib.util.find_spec("torch"):
        import torch

        ok = torch.cuda.is_available()
        print("PyTorch", torch.__version__, "CUDA runtime", torch.version.cuda, "可用", ok)
        if ok:
            print(torch.cuda.get_device_name(), torch.cuda.get_device_capability())
            x = torch.tensor(3.0, device="cuda", requires_grad=True)
            (x * x).backward()
            assert x.grad.item() == 6.0
    if importlib.util.find_spec("warp"):
        import warp as wp

        wp.init()
        print("Warp", wp.__version__, "CUDA", wp.is_cuda_available())
        ok = ok and wp.is_cuda_available()
    else:
        ok = False
    print("tinycudann:", bool(importlib.util.find_spec("tinycudann")), "（阶段 4 可选）")
    if not ok:
        raise SystemExit("尚未通过 GPU 检查。可以先做 CPU 练习，见阶段 0。")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="另检查 CUDA、PyTorch 和 Warp")
    parser.add_argument("--math", action="store_true", help="另做矩阵乘法、中心差分与采样练习")
    args = parser.parse_args()
    if args.check:
        check()
    if args.math:
        from foundations import practice

        practice()
    pixel()
