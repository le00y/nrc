"""阶段 0 的数学练习。只用 Python 计算；装有 NumPy 时再用它交叉核对。"""

import math


def multiply(left, right):
    if not left or not left[0] or not right or not right[0]:
        raise ValueError("两个矩阵都要有非空的行和列")
    if any(len(row) != len(right) for row in left):
        raise ValueError("左矩阵的列数必须等于右矩阵的行数")
    columns = list(zip(*right, strict=True))
    return [[sum(a * b for a, b in zip(row, col, strict=True)) for col in columns]
            for row in left]


def slope(f, x, h=1e-5):
    if h <= 0:
        raise ValueError("差分步长须为正")
    return (f(x + h) - f(x - h)) / (2 * h)


def practice():
    batch = [[1, 2], [-1, 3]]
    weights = [[2, 0, -1], [1, 3, 1]]
    got = multiply(batch, weights)
    print("两个样本，各有三个输出：", got)
    assert got == [[4, 6, 1], [1, 9, 4]]
    try:
        import numpy as np
    except ImportError:
        print("未安装 NumPy。已对照手算值。")
    else:
        np.testing.assert_array_equal(got, np.array(batch) @ np.array(weights))
        print("NumPy 矩阵乘法对照通过。")

    for name, f, x, expected in [
        ("平方", lambda t: t * t, 3, 6),
        ("正弦", math.sin, 0, 1),
        ("复合平方损失", lambda t: (2 * t - 5)**2, 3, 4),
    ]:
        actual = slope(f, x)
        print(f"{name}：差分 {actual:.9f}，手算 {expected}")
        assert math.isclose(actual, expected, abs_tol=1e-8)

    # 枚举采样器的两个分支。分别以 1/4、3/4 的概率选择挡光和见光。
    contributions = [0.0, 2.0]
    probabilities = [0.25, 0.75]
    samples = [v / p for v, p in zip(contributions, probabilities, strict=True)]
    mean = sum(v * p for v, p in zip(samples, probabilities, strict=True))
    print("改变采样概率后，两种估计值：", samples, "期望：", mean)
    assert mean == sum(contributions)


if __name__ == "__main__":
    practice()
