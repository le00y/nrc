"""只用 NumPy 计算前向、反向和参数更新；画图与保存结果在训练后进行。"""

import argparse
import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np

from study_utils import curves, image_data, output, save_rgb, write_csv


class MLP:
    def __init__(self, widths, seed=9):
        rng = np.random.default_rng(seed)
        self.params = []
        for n_in, n_out in zip(widths[:-1], widths[1:]):
            w = rng.normal(0, np.sqrt(2 / n_in), (n_in, n_out))
            b = rng.normal(0, 0.10, (1, n_out))
            self.params.extend([w, b])

    def forward(self, x):
        self.inputs = []
        for i in range(0, len(self.params), 2):
            self.inputs.append(x)
            w, b = self.params[i : i + 2]
            x = x @ w + b
            if i + 2 < len(self.params):
                x = np.maximum(0, x)
        return x

    def backward(self, grad):
        """grad 是损失对预测的导数；按与 params 相同的顺序返回梯度。"""
        grads = [None] * len(self.params)
        for i in reversed(range(0, len(self.params), 2)):
            h = self.inputs[i // 2]
            grads[i] = h.T @ grad
            grads[i + 1] = grad.sum(axis=0, keepdims=True)
            if i:
                grad = (grad @ self.params[i].T) * (h > 0)
        return grads


class Adam:
    def __init__(self, params):
        self.t = 0
        self.m = [np.zeros_like(p) for p in params]
        self.v = [np.zeros_like(p) for p in params]

    def step(self, params, grads, lr):
        self.t += 1
        for i, (p, g) in enumerate(zip(params, grads)):
            self.m[i] = 0.9 * self.m[i] + 0.1 * g
            self.v[i] = 0.999 * self.v[i] + 0.001 * g * g
            mean = self.m[i] / (1 - 0.9**self.t)
            square = self.v[i] / (1 - 0.999**self.t)
            p -= lr * mean / (np.sqrt(square) + 1e-8)


def step(net, x, target, optimizer, lr):
    residual = net.forward(x) - target
    grads = net.backward(2 * residual / residual.size)
    if optimizer is None:  # SGD
        for param, grad in zip(net.params, grads):
            param -= lr * grad
    else:
        optimizer.step(net.params, grads, lr)
    return np.mean(residual**2)


def check_gradients():
    net = MLP([2, 4, 3])
    x, target = image_data(3)
    residual = net.forward(x) - target
    grads = net.backward(2 * residual / residual.size)
    errors = []
    for p, g in zip(net.params, grads):
        for index in np.ndindex(p.shape):
            original, delta = p[index], 1e-6
            p[index] = original + delta
            plus = np.mean((net.forward(x) - target) ** 2)
            p[index] = original - delta
            minus = np.mean((net.forward(x) - target) ** 2)
            p[index] = original
            errors.append(abs((plus - minus) / (2 * delta) - g[index]))
    print(f"中心差分检查：{len(errors)} 个参数，最大绝对误差 {max(errors):.3g}")
    assert max(errors) < 1e-6


def fit_curve(steps):
    out = output(2)
    x = np.linspace(0, 1, 256).reshape(-1, 1)
    test = (np.arange(1024).reshape(-1, 1) + 0.5) / 1024
    target = x * np.sin(10 * x)
    truth = test * np.sin(10 * test)
    predictions = {"x": test, "target": truth}
    history = {}
    for name, rate in (("SGD", 0.01), ("Adam", 0.003)):
        net = MLP([1, 64, 64, 1])
        opt = Adam(net.params) if name == "Adam" else None
        rng = np.random.default_rng(33)
        for t in range(steps):
            batch = rng.integers(len(x), size=64)
            lr = rate * (0.1 if t >= 0.8 * steps else 1.0)
            step(net, 2 * x[batch] - 1, target[batch], opt, lr)
            if t % 20 == 0 or t == steps - 1:
                mse = np.mean((net.forward(2 * test - 1) - truth) ** 2)
                history.setdefault(t + 1, {"step": t + 1})[name] = mse
        predictions[name] = net.forward(2 * test - 1)
        print(f"{name}：独立中点网格 MSE={mse:.7g}")
    values = [dict(zip(predictions, vals)) for vals in zip(*(x.flat for x in predictions.values()))]
    rows = list(history.values())
    write_csv(out / "loss.csv", rows)
    curves(out / "loss.png", rows, "step", ["SGD", "Adam"], "MSE", log=True)
    curves(out / "fit.png", values, "x", ["target", "SGD", "Adam"], "value")
    return mse


def fit_image(steps, size):
    uv, rgb = image_data(size)
    net = MLP([2, 64, 64, 64, 3])
    optimizer = Adam(net.params)
    rng = np.random.default_rng(73)
    for t in range(steps):
        batch = rng.integers(len(uv), size=256)
        step(net, 2 * uv[batch] - 1, rgb[batch], optimizer, 0.002)
    predicted = net.forward(2 * uv - 1)
    print(f"原始坐标拟合图像 MSE={np.mean((predicted - rgb)**2):.6f}")
    save_rgb(output(2) / "target.png", rgb, size)
    save_rgb(output(2) / "prediction.png", predicted, size)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=3000)
    parser.add_argument("--size", type=int, default=128)
    args = parser.parse_args()
    if min(args.steps, args.size) < 1:
        parser.error("步数和图像边长必须为正")
    check_gradients()
    fit_curve(args.steps)
    fit_image(args.steps, args.size)
