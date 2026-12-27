"""与原版 micrograd 对读：每条边直接存局部导数，节点只保存一次。"""

import argparse
import math
import random


class Value:
    def __init__(self, data, edges=()):
        self.data = float(data)
        self.grad = 0.0
        self.edges = edges

    @staticmethod
    def wrap(x):
        return x if isinstance(x, Value) else Value(x)

    def __add__(self, other):
        other = Value.wrap(other)
        return Value(self.data + other.data, ((self, 1.0), (other, 1.0)))

    __radd__ = __add__

    def __mul__(self, other):
        other = Value.wrap(other)
        return Value(self.data * other.data, ((self, other.data), (other, self.data)))

    __rmul__ = __mul__

    def __pow__(self, power):
        if not isinstance(power, (float, int)):
            raise TypeError("这里只实现常数指数")
        slope = 0.0 if power == 0 else power * self.data ** (power - 1)
        return Value(self.data**power, ((self, slope),))

    def __neg__(self):
        return self * -1.0

    def __sub__(self, other):
        return self + (-other)

    def __rsub__(self, other):
        return other + (-self)

    def __truediv__(self, other):
        return self * Value.wrap(other) ** -1

    def __rtruediv__(self, other):
        return other * self**-1

    def exp(self):
        y = math.exp(self.data)
        return Value(y, ((self, y),))

    def tanh(self):
        y = math.tanh(self.data)
        return Value(y, ((self, 1 - y * y),))

    def relu(self):
        return Value(max(0.0, self.data), ((self, float(self.data > 0)),))

    def backward(self):
        order, seen = [], set()

        def visit(node):
            if node in seen:
                return
            seen.add(node)
            for parent, _ in node.edges:
                visit(parent)
            order.append(node)

        visit(self)
        # 本实现每次清空整个可达图。PyTorch 和原版 micrograd 需显式清空参数梯度。
        for node in order:
            node.grad = 0.0
        self.grad = 1.0
        for node in reversed(order):
            for parent, local in node.edges:
                parent.grad += node.grad * local


def expressions():
    return [
        lambda x, y: x * x + x * y + x,
        lambda x, y: (x * y - 0.2).tanh() + (x - y).exp(),
        lambda x, y: (x**3 - 2 * y) / (1 + y**2),
        lambda x, y: (x - y).relu() * (x + y).relu() + 2 / (3 - x),
        lambda x, y: ((x + y).tanh() * (x - y).exp() + y**2) ** 2,
    ]


def check_gradients():
    import torch

    rng = random.Random(17)
    worst = 0.0
    for i, f in enumerate(expressions(), start=1):
        errors = []
        for _ in range(10):
            inputs = [rng.uniform(-1.0, 1.0) for _ in range(2)]
            a, b = map(Value, inputs)
            x, y = [torch.tensor(v, dtype=torch.float64, requires_grad=True) for v in inputs]
            output, ref = f(a, b), f(x, y)
            output.backward()
            ref.backward()
            errors.extend([abs(output.data - ref.item()), abs(a.grad - x.grad.item()),
                           abs(b.grad - y.grad.item())])
        print(f"表达式 {i}：前向和梯度最大绝对误差 {max(errors):.3g}")
        worst = max(worst, max(errors))
    assert worst < 1e-6


class Neuron:
    """输入是标量列表。一个神经元有一组权重和一个偏置。"""

    def __init__(self, count, rng):
        self.weights = [Value(rng.uniform(-1, 1)) for _ in range(count)]
        self.bias = Value(0)

    def __call__(self, x):
        total = self.bias
        for weight, feature in zip(self.weights, x, strict=True):
            total = total + weight * feature
        return total

    def parameters(self):
        return [*self.weights, self.bias]


class Layer:
    def __init__(self, inputs, outputs, activate, rng):
        self.units = [Neuron(inputs, rng) for _ in range(outputs)]
        self.activate = activate

    def __call__(self, x):
        values = [unit(x) for unit in self.units]
        return [v.relu() for v in values] if self.activate else values

    def parameters(self):
        return [p for unit in self.units for p in unit.parameters()]


class MLP:
    def __init__(self, widths, seed=6):
        rng = random.Random(seed)
        self.layers = [Layer(a, b, i < len(widths) - 2, rng)
                       for i, (a, b) in enumerate(zip(widths, widths[1:]))]

    def __call__(self, x):
        for layer in self.layers:
            x = layer(x)
        return x

    def parameters(self):
        return [p for layer in self.layers for p in layer.parameters()]


def demo_samples():
    return [([0.2, 0.4], [0.8, 0.1, 0.2]), ([0.9, 0.1], [0.2, 0.5, 0.7])]


def compare_mlp():
    """用相同初值和两条数据，对照上游网络全部 27 个参数的梯度。"""
    from micrograd.nn import MLP as OriginalMLP

    random.seed(6)
    reference = OriginalMLP(2, [4, 3])
    model = MLP([2, 4, 3])
    samples = demo_samples()

    def objective(net):
        return sum((p - t)**2 for x, y in samples for p, t in zip(net(x), y, strict=True)) / 6

    loss, expected = objective(model), objective(reference)
    loss.backward()
    expected.backward()
    pairs = list(zip(model.parameters(), reference.parameters(), strict=True))
    assert len(pairs) == 27 and all(a.data == b.data for a, b in pairs)
    worst = max(abs(a.grad - b.grad) for a, b in pairs)
    assert abs(loss.data - expected.data) < 1e-10 and worst < 1e-10
    print(f"本课 MLP 与原版 micrograd：MSE={loss.data:.8f}，27 个参数最大梯度误差 {worst:.3g}")


def moons():
    """直接使用已抓取的原版 Neuron、Layer 和 MLP，训练一个小型二分类器。"""
    import matplotlib.pyplot as plt
    import numpy as np
    from micrograd.nn import MLP as OriginalMLP
    from sklearn.datasets import make_moons
    from study_utils import output

    x, labels = make_moons(n_samples=80, noise=0.06, random_state=23)
    y = (2 * labels - 1).tolist()
    random.seed(6)
    net = OriginalMLP(2, [12, 12, 1])
    samples = x.tolist()
    # 小批量训练，训练目标为铰链损失，分数与类别同号且绝对值足够大时停止施压。
    for step in range(700):
        batch = random.sample(range(len(y)), 16)
        loss = sum((1 - y[i] * net(samples[i])).relu() for i in batch) / len(batch)
        net.zero_grad()
        loss.backward()
        for p in net.parameters():
            p.data -= 0.12 * (1 - 0.9 * step / 700) * p.grad
    # 原版标量图不适合整图推理。按原权重做相同的 NumPy 批量运算。
    def scores(points):
        for layer in net.layers:
            w = np.array([[v.data for v in n.w] for n in layer.neurons])
            b = np.array([n.b.data for n in layer.neurons])
            points = points @ w.T + b
            if layer.neurons[0].nonlin:
                points = np.maximum(0, points)
        return points[:, 0]

    np.testing.assert_allclose(scores(x), [net(row).data for row in samples], atol=1e-9)
    print(f"双月训练集准确率：{np.mean((scores(x) > 0) == labels):.1%}")
    u, v = np.meshgrid(np.linspace(-1.5, 2.5, 160), np.linspace(-1, 1.5, 100))
    field = scores(np.stack((u.ravel(), v.ravel()), axis=1)).reshape(u.shape)
    limit = max(float(np.abs(field).max()), 1.0)
    plt.contourf(u, v, field, [-limit, 0, limit], cmap="coolwarm", alpha=0.35)
    plt.scatter(*x.T, c=labels, edgecolors="k", cmap="coolwarm")
    plt.savefig(output(1) / "moons.png", dpi=140)
    plt.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--moons", action="store_true", help="再用上游 MLP 训练双月数据")
    args = parser.parse_args()
    x = Value(3)
    y = x * x + x
    y.backward()
    print("共享输入：", y.data, "梯度：", x.grad)
    assert x.grad == 7
    check_gradients()
    compare_mlp()
    if args.moons:
        moons()
