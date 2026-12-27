"""同一批坐标、同一组初值。比较 NumPy 手写、PyTorch 自动求导与 Adam 更新。"""

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from numpy_fit import Adam, MLP
from scalar import MLP as ScalarMLP, demo_samples


def compare():
    # 两条样本，每条有两个输入、三个输出。与阶段 1 的 compare_mlp 对应。
    x, y = (torch.tensor(a, dtype=torch.float64) for a in zip(*demo_samples(), strict=True))
    data = TensorDataset(x, y)
    batches = DataLoader(data, batch_size=2, shuffle=False)
    manual = MLP([2, 4, 3])
    scalar = ScalarMLP([2, 4, 3])
    # 把阶段 1 每个神经元的标量权重填入阶段 2 的矩阵，每个神经元占一列。
    for i, layer in enumerate(scalar.layers):
        for j, unit in enumerate(layer.units):
            manual.params[2*i][:, j] = [w.data for w in unit.weights]
            manual.params[2*i+1][0, j] = unit.bias.data
    auto = nn.Sequential(nn.Linear(2, 4), nn.ReLU(), nn.Linear(4, 3)).double()

    def views():
        # NumPy 的权重按列表示神经元，PyTorch 按行存储。
        for layer in (auto[0], auto[2]):
            yield layer.weight, layer.weight.T
            yield layer.bias, layer.bias[None, :]

    with torch.no_grad():
        for p, (_, view) in zip(manual.params, views(), strict=True):
            view.copy_(torch.from_numpy(p))  # 拷贝后，两边独立修改参数
    opt = torch.optim.Adam(auto.parameters(), lr=0.003)
    hand = Adam(manual.params)
    for step in range(1, 4):
        features, targets = next(iter(batches))
        opt.zero_grad(set_to_none=True)
        hidden = auto[:2](features)
        prediction = auto[2](hidden)
        loss = nn.functional.mse_loss(prediction, targets)
        loss.backward()

        residual = manual.forward(features.numpy()) - targets.numpy()
        gradients = manual.backward(2 * residual / residual.size)
        np.testing.assert_allclose(prediction.detach().numpy(), residual + targets.numpy(), atol=1e-12)
        for expected, (p, _) in zip(gradients, views(), strict=True):
            grad = p.grad.T if p.ndim == 2 else p.grad[None, :]
            np.testing.assert_allclose(grad.numpy(), expected, atol=1e-12, rtol=1e-10)
        if step == 1:
            print("输入 → 隐藏层 → 预测 → 损失：", *(tuple(t.shape) for t in
                  (features, hidden, prediction, loss)))
            print("第一条预测：", prediction[0].detach().tolist())
            print("首层第一个权重的梯度：", auto[0].weight.grad[0, 0].item())

        first = auto[0].weight[0, 0].item()
        opt.step()
        hand.step(manual.params, gradients, 0.003)
        for expected, (_, actual) in zip(manual.params, views(), strict=True):
            np.testing.assert_allclose(actual.detach().numpy(), expected, atol=1e-12, rtol=1e-10)
        print(f"步 {step}：更新前 MSE={loss.item():.8f}，第一个权重 "
              f"{first:.8f} → {auto[0].weight[0, 0].item():.8f}")
    print("三步的预测、27 个参数的梯度和更新后参数均与 NumPy 一致。")
