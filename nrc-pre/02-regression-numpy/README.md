# 2 · 手写一个能拟合函数的网络（NumPy）

[上一课](../01-micrograd/README.md) · 第 4 周 · [总目录](../README.md) · [下一课](../03-pytorch-fit/README.md)

**本课的问题**：如何同时训练许多条记录？从 [numpy_fit.py](numpy_fit.py) 的 `forward` 开始。网络的计算只依赖 NumPy，画图和写 PNG 在训练结束后进行。

需要先看更小的例子时，直接运行上游的 `python sources/tutorials/beginner_source/examples_tensor/polynomial_numpy.py`。它用四个标量调节一条三次曲线。先找 [grad_y_pred 和 grad_b](../sources/tutorials/beginner_source/examples_tensor/polynomial_numpy.py)。对每个样本，预测梯度乘上输入，再加总，就得到一次项系数的梯度。这与下面的矩阵算法相同。上游计算**误差平方和**，本课用**均值**，二者需要的学习率会不同。

## 2.1 看懂形状就是看懂前向

> **构建与验证**：无需构建。改动矩阵反传或优化器后，先做[小批次检查 V2](../BUILD_AND_VERIFY.md#v2)。中心差分检查梯度，三步对照检查参数更新。两项通过后再做整图拟合。

$$
Z=XW+\mathbf{1}b,\qquad H=\max(0,Z).
$$

其中：

- $X$ 是二维输入矩阵，形状为 $B\times D$。$B$ 是批中的记录数，$D$ 是每条记录的特征数。这里的 $\times$ 分隔行数和列数。
- $W$ 是形状为 $D\times K$ 的权重，$K$ 是输出通道数。每一列描述一个神经元。$b$ 是一行偏置，长度为 $K$。
- $\mathbf{1}$ 是长度为 $B$ 的全 1 列向量，表示每行都加同一组偏置。NumPy 的广播（broadcasting）省去了真正复制这列数据。
- $Z$ 是激活前的矩阵，$H$ 是隐藏层输出。$\max$ 在每个元素上取较大值。两者的形状都是 $B\times K$。

例子：64 条二维坐标输入 32 个神经元。权重是 2 行 32 列，每个神经元只看同一行里的两个坐标。输出是 64 行 32 列。**一批里的点之间暂时没有交换信息**，但它们共享这 32 套权重。

为什么需要 ReLU？连续两次“乘矩阵再加偏置”仍能合并为一次仿射变换。ReLU 允许输入跨过阈值时换一段斜率。多个折点可以拼出曲线。线性输出层不要再加 ReLU，否则负半波永远拟合不出。

## 2.2 标量的反向规则怎样变成矩阵

$$
J=\frac{1}{BC}\sum_{i=1}^{B}\sum_{c=1}^{C}(P_{ic}-T_{ic})^2,\qquad
\frac{\partial J}{\partial P}=\frac{2(P-T)}{BC}.
$$

其中 $J$ 是均方误差（Mean Squared Error，MSE），$C$ 是最终输出通道数，$P$ 是预测矩阵，$T$ 是目标矩阵。$i$ 遍历记录，$c$ 遍历通道，$\sum$ 表示求和。$\partial J/\partial P$ 表示所有预测元素的偏导组成的同形矩阵。例子中单变量用 1 个通道，图像用 3 个。代码的 `residual.size` 已包含两维，之后不要再除一次批大小。

$$
G=\frac{\partial J}{\partial H}\odot [Z>0],\qquad
\frac{\partial J}{\partial W}=X^\mathsf{T}G,\quad
\frac{\partial J}{\partial b}=\mathbf{1}^\mathsf{T}G,\quad
\frac{\partial J}{\partial X}=GW^\mathsf{T}.
$$

其中 $G$ 是损失对激活前矩阵的梯度，$\odot$ 表示逐元素相乘，$[Z>0]$ 是布尔掩码，正值位置取 1，其余取 0。上标 $\mathsf{T}$ 表示矩阵转置。对权重、偏置和输入的偏导形状分别和它们自身相同。末层没有激活门，直接用预测梯度。

**逐项解释 `backward`**：

1. 权重的一个元素在每行都用到了。把那一列输入和相应列的梯度逐项乘再相加，正是左侧转置的矩阵乘法。
2. 所有行共享同一个偏置。反向必须沿行求和。`keepdims=True` 保留一行，避免把列方向搞反。
3. 每条输入流向多个输出。把输出的梯度按连接权重传回来，再加总，得到输入梯度。
4. 代码先处理最后一层，再用本层输入是否大于零，穿过上一层 ReLU。前向缓存的 `inputs` 每次调用都会覆盖，必须在对应前向之后立即反传。

**手算**：两条单通道样本，输入分别为 1 和 2，权重 2，偏置 0，目标分别为 1 和 5。预测为 2 和 4，MSE 为 1，预测梯度为正 1、负 1。权重梯度为负 1，偏置梯度为 0。学习率 0.1 时权重升到 2.1，损失降为 0.925。若算成 0.85，重新检查第二个残差和平均分母。

## 2.3 先写随机梯度下降，再写 Adam

$$
w_t=w_{t-1}-\eta g_t.
$$

其中 $t$ 是从 1 开始的训练步数，$w_t$ 是某个参数更新后的值，$w_{t-1}$ 是更新前的值，$g_t$ 是当前小批次对它的梯度，$\eta$ 是学习率。这是随机梯度下降（Stochastic Gradient Descent，SGD）。

$$
m_t=\beta_1m_{t-1}+(1-\beta_1)g_t,\qquad
v_t=\beta_2v_{t-1}+(1-\beta_2)g_t^2.
$$

其中 $m_t$ 跟踪梯度的一阶矩，表示近期方向；$v_t$ 跟踪梯度平方的均值，表示近期尺度。$\beta_1$、$\beta_2$ 是旧值的保留比例，示例取 0.9 和 0.999。两种状态都从零开始，每个参数单独保存。

$$
\hat m_t=\frac{m_t}{1-\beta_1^t},\qquad
\hat v_t=\frac{v_t}{1-\beta_2^t},\qquad
w_t=w_{t-1}-\eta\,\frac{\hat m_t}{\sqrt{\hat v_t}+\epsilon}.
$$

其中 $\hat m_t$ 和 $\hat v_t$ 是修正零初值偏差后的两种估计，$\sqrt{\cdot}$ 表示平方根，$\epsilon$ 是防止除零的小数，示例取 $10^{-8}$。这就是自适应矩估计（Adaptive Moment Estimation，Adam）的基本更新。把第一步的梯度取为 2，修正后一阶矩为 2、二阶矩为 4，实际步幅接近学习率。这里的平滑对象是梯度，阶段 5 的平滑对象是权重。

## 2.4 从曲线到图像

$$
y(x)=x\sin(10x),\qquad 0\le x\le 1.
$$

其中 $x$ 是一维坐标，$y$ 是待拟合的连续输出，$\sin$ 使用弧度。训练用 256 个含端点的坐标，在另外 1024 个像素中心位置评估。网络收到的是重新映射到负 1 至正 1 的坐标，目标仍按原坐标计算。

```powershell
python lab.py 2
```

先读 `out/02/loss.csv`，然后看 `loss.png` 和 `fit.png`。SGD 与 Adam 从相同权重和同一批次序列出发，各自使用固定的初始学习率。它们的曲线比较的是这两套设置。再看 `target.png`、`prediction.png`。图中每个像素的横纵坐标用来预测三个通道。代码对所有像素进行重建；这项指标不评价新图像泛化能力。

先学会大色块、细条纹仍模糊，常与频谱偏置（spectral bias）有关。也要排除像素中心错位、训练不足、容量不足。阶段 4 固定图案，改变输入编码来检验原因。

## 阅读路线与过关条件

| 资料 | 带着什么问题读 |
|---|---|
| CS231n [第 1 部分](https://cs231n.github.io/neural-networks-1/)、[第 2 部分](https://cs231n.github.io/neural-networks-2/)、[第 3 部分](https://cs231n.github.io/neural-networks-3/) | 非线性如何增加表达力？为什么要缩放输入和初始化权重？怎样做梯度检查、调学习率？ |
| Simon J. D. Prince，[Understanding Deep Learning](https://udlbook.github.io/udlbook/)，[第 3 章](../sources/udlbook/Notebooks/Chap03/)、[第 4 章](../sources/udlbook/Notebooks/Chap04/) | 用几个折点画浅层网络；再看复合函数怎样产生更多分段 |
| [第 5 章最小二乘](../sources/udlbook/Notebooks/Chap05/5_1_Least_Squares_Loss.ipynb)、[第 6 章](../sources/udlbook/Notebooks/Chap06/)、[第 7 章](../sources/udlbook/Notebooks/Chap07/) | 为什么选平方误差？SGD、动量和 Adam 存哪些状态？反向传播与初始化怎样配合？ |

- [ ] 27 个参数都能通过中心差分检查，最大绝对误差低于 $10^{-6}$。
- [ ] 一维曲线在独立网格上的 MSE 低于 $10^{-4}$。能指出图像中哪种空间频率最先丢失。
- [ ] 改变一个因素：删掉所有隐藏层非线性，或者不做偏置求和。先预测失败方式，再运行自己的副本。
