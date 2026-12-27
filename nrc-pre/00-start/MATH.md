# 数学预备课 · 看懂一层网络、一次更新和一次随机采样

[回到阶段 0](README.md) · [完整练习代码](foundations.py) · [神经网络视频笔记](../VIDEOS.md)

先用纸笔做下面三题。能完成就直接进阶段 1。某一步卡住时，再按后面的时间点选看视频。运行 `python lab.py 0 --math` 核对结果。

## 题 1：两个坐标怎样变成两组三通道输出？

$$
X=\begin{bmatrix}1&2\\-1&3\end{bmatrix},\quad
W=\begin{bmatrix}2&0&-1\\1&3&1\end{bmatrix},\qquad
Y=XW=\begin{bmatrix}4&6&1\\1&9&4\end{bmatrix}.
$$

其中 $X$ 是按行存的两条样本，每行是一个二维坐标。$W$ 是同一组可调节的权重，每列负责一个输出。$Y$ 是两条样本的输出。方括号表示按行列排列的矩阵。相邻两个矩阵表示矩阵乘法。

要算第一条样本的第三个通道，取左边第一行和右边第三列。把对应元素相乘后相加，得到负 1 加 2，结果为 1。这个操作叫点积（dot product）。同一列还会用于第二条样本。所以**一个参数的变化可以改变很多样本的预测**。

$$
Y_{ij}=\sum_{k=1}^{D}X_{ik}W_{kj}.
$$

其中 $i$ 是样本的行号，$j$ 是输出的列号，$k$ 是输入特征编号，$D$ 是输入特征数，这里是 2。下标给出元素的行和列，$\sum$ 表示把指定范围内的各项相加。公式从 1 开始编号，Python 从 0 开始。

`multiply` 用 `zip(*right, strict=True)` 依次拿出右侧的每一列。内层 `zip` 将它和一行配对，`sum` 完成点积。用 NumPy 的 `@` 可一次做完所有点积。`*` 在 NumPy 中是逐元素相乘。渲染器中拿吞吐量乘 RGB 辐亮度就用后一种运算。

**自测**：一次输入 16,384 条表面记录，每条补齐为 64 维。给每条计算 64 个输出。权重表有多少个数？不计偏置，共 4096 个。输出有 1,048,576 个数。增加记录数只增加这次的计算量和激活存储。

## 题 2：为什么损失为 1 时，梯度却是 4？

$$
z=2w-5,\qquad J=z^2,\qquad
\frac{\mathrm dJ}{\mathrm dw}=
\frac{\mathrm dJ}{\mathrm dz}\frac{\mathrm dz}{\mathrm dw}
=2z\cdot 2.
$$

其中 $w$ 是待改的权重，$z$ 是响应和目标之差，$J$ 是平方损失。$\mathrm dJ/\mathrm dw$ 表示权重有微小变化时损失的局部变化率；右边两个导数按相同规则分别对残差和权重求导。$\cdot$ 在这里表示标量乘法。

取权重 3，残差为 1。把权重增大 0.001，残差就增大 0.002，损失从 1 变为 1.004004。损失改变量约为权重改变量的 4 倍。只要权重附近足够平滑，就可以用中心差分（central difference）近似它：

$$
f'(x)\approx\frac{f(x+h)-f(x-h)}{2h}.
$$

其中 $f$ 表示被检查的函数，$x$ 是检查点，$f'$ 是导数，$h$ 是两侧各取的正步长，$\approx$ 表示近似相等。`slope` 依次检查平方、正弦和上面的复合损失。试把步长改为 1 和 $10^{-18}$。太大会跨过局部曲率，太小时相邻数在有限精度下可能完全相同。

若每次按梯度的反方向走 0.1 倍梯度，权重从 3 变为 2.6，损失变为 0.04。把许多参数的偏导按原形状排起来就得到梯度。反向传播用链式法则（chain rule）同时求所有参数的偏导。下节还要处理同一参数经过多条边的情况。

## 题 3：如果更常采到灯，为什么亮度不该增加？

把某个积分拆成两个小区域。挡光区贡献 0，见光区贡献 2。完整求和就是 2。如果每次只选一个区域，就按选中它的概率缩放结果。

$$
Z=\frac{a_I}{p_I},\qquad
\mathbb E[Z]=\sum_{i=1}^{2}p_i\frac{a_i}{p_i}
=\sum_{i=1}^{2}a_i.
$$

其中 $I$ 是随机选中的区域编号，$a_i$ 是第 $i$ 个区域对总和的贡献，$p_i$ 是选中它的概率，两项均为正且和为 1。$Z$ 是单次估计，$\mathbb E$ 表示对所有可能结果按概率加权求平均，即期望（expectation）。这里的下标 $i$ 用来编号区域。

| 采到灯的概率 | 挡光时返回 | 见光时返回 | 均值 | 单次方差 |
|---:|---:|---:|---:|---:|
| 1/2 | 0 | 4 | 2 | 4 |
| 3/4 | 0 | 8/3 | 2 | 4/3 |

方差（variance）是结果与期望之差的平方的期望。第二行中，采到灯的概率提高，见光时的估计值随之降低。均值保持，随机波动减小。误把见光时的 4 保留在第二行会得到 3。**网络即使完美学到错误标签的均值，也救不回这项偏差。**

$$
\bar Z_N=\frac{1}{N}\sum_{j=1}^N Z_j,\qquad
\operatorname{Var}(\bar Z_N)=\frac{\sigma^2}{N}.
$$

其中 $N$ 是独立同分布的样本数，$j$ 是样本编号，$Z_j$ 是一次估计，$\bar Z_N$ 是样本平均值，$\operatorname{Var}$ 表示方差，$\sigma^2$ 是单次估计的有限方差。独立性使交叉协方差为零。取平方根，采样数增为四倍时，均值的标准差减半。若每次都重用同一条随机路径，这个推断就不成立。

## 逐集笔记：线性代数的本质（Essence of Linear Algebra）

按 [3Blue1Brown 英文字幕与视频链接](https://github.com/3b1b/captions/tree/9aef876b0ed62ce4f099c0a2f0e7a52e8d1058c9/2016)核对。前七集是参考计划的范围。再加两个短主题，帮助从二维图形变换过渡到神经元。视频用列向量，本课批量代码沿行放样本。两种写法要一起转置输入、权重和输出。

| 集数与原片 | 视频中的推导和跳转点 | 对照实验 |
|---|---|---|
| 1 [向量（Vectors）](https://youtu.be/fNk_zzaMoSs) | 几何箭头、数据列表和抽象对象可以描述同一个向量。[04:36](https://youtu.be/fNk_zzaMoSs?t=276) 先首尾相接做加法，再把伸缩和反向写成标量乘法。 | 写出一条法线和一条颜色记录。两者都有三个数，只有法线通常要求单位长度。 |
| 2 [线性组合、张成空间和基（Linear combinations, span, and basis vectors）](https://youtu.be/k7RM-ot2NWY) | 坐标是基向量的缩放系数。[03:29](https://youtu.be/k7RM-ot2NWY?t=209) 枚举所有系数得到张成空间。共线时只能铺出一条线；在三维里，第三个独立方向才能离开平面。 | 若只用两列完全相同的特征，单层线性预测能否多表达一个独立方向？不能。 |
| 3 [线性变换与矩阵（Linear transformations and matrices）](https://youtu.be/kYB8IZa5AuE) | 用网格运动观察原点、直线和平行性。[04:45](https://youtu.be/kYB8IZa5AuE?t=285) 只追踪两根基向量的去处，就能拼出任意向量的变换。 | 将二维单位基分别传给题 1 的行向量版本，会得到权重矩阵的两行。 |
| 4 [矩阵乘法就是复合（Matrix multiplication as composition）](https://youtu.be/XkY2DOUCWMU) | 先旋转再错切，从基向量的最终位置得到乘积。[07:43](https://youtu.be/XkY2DOUCWMU?t=463) 交换顺序会改变结果；保留顺序而改变分组则不影响复合。 | 两个相邻线性层可以合并。中间加入 ReLU 后，负输入分量会被截断，通常无法合并。 |
| 5 [三维变换（Three-dimensional linear transformations）](https://youtu.be/rHLEWRxRGiM) | [01:34](https://youtu.be/rHLEWRxRGiM?t=94) 追踪三根基向量。九个数决定线性变换。组合两次变换的方法与平面相同。 | 把着色点局部切线、次切线、法线排成三列，解释半球方向如何转到世界空间。 |
| 6 [行列式（The determinant）](https://youtu.be/Ip3X9LOh2dk) | 从局部小格观察有向面积缩放。[03:57](https://youtu.be/Ip3X9LOh2dk?t=237) 翻转改变符号，降维使面积为零，三维改看体积。 | 两条坐标轴各放大两倍时面积放大四倍。换采样变量时，单位面积上的密度也要跟着换。 |
| 7 [逆矩阵、秩、列空间和零空间（Inverse matrices, column space and null space）](https://youtu.be/uQhTuRlWMxw) | 把方程看成寻找某个输出的原像。可逆时倒放变换即可。[08:15](https://youtu.be/uQhTuRlWMxw?t=495) 若空间被压扁，用秩描述可达维数，零空间刻画哪些差别消失了。 | 把 64 个特征投影为 3 个颜色。同色点能有不同特征，训练时无法靠直接求逆恢复所有权重。 |
| 补充 [非方阵（Nonsquare matrices）](https://youtu.be/v8VSDg_WQlA) | [02:17](https://youtu.be/v8VSDg_WQlA?t=137) 从列数读输入维数，从行数读输出维数；举例说明平面怎样嵌入三维，怎样投影到数轴。 | 查看 PyTorch 的 `nn.Linear(2, 64).weight.shape`。对照题 1 中按行放样本时使用的权重方向。 |
| 补充 [点积与对偶（Dot products and duality）](https://youtu.be/LyGKycYT2v0) | [02:43](https://youtu.be/LyGKycYT2v0?t=163) 把逐项相乘求和解释成有符号投影乘长度；再把映到数轴的线性函数对应到一个向量。 | 解释法线与光方向的点积，以及权重与输入的点积。前者在单位长度下给余弦，后者一般还受长度影响。 |

## 逐集笔记：微积分的本质（Essence of Calculus）

来源：[3Blue1Brown 2017 年英文字幕和视频链接](https://github.com/3b1b/captions/tree/9aef876b0ed62ce4f099c0a2f0e7a52e8d1058c9/2017)。

| 集数与原片 | 视频中的推导和跳转点 | 对照实验 |
|---|---|---|
| 1 [微积分的核心问题（The essence of calculus）](https://youtu.be/WUvTyaaNkzM) | 把圆拆成薄圆环，再排成近似三角形。把很多小贡献相加得到累积量。[14:17](https://youtu.be/WUvTyaaNkzM?t=857) 略微增加上界，新增加的面积又给出原函数的局部信息。 | 阶段 4 对一个箱子取核的积分，利用两端累积量之差即可算出。 |
| 2 [导数的悖论（The paradox of the derivative）](https://youtu.be/9vKqVkMQHKk) | 汽车在一个时间段上的平均速度对应割线斜率。[05:22](https://youtu.be/9vKqVkMQHKk?t=322) 让时间段变小，研究比值的极限。在立方函数上展开并消去高阶小量。 | 用不同非零步长运行 `slope`。在折点处左右斜率可以不同。 |
| 3 [从几何理解求导公式（Derivative formulas through geometry）](https://youtu.be/S0_qX4VJhMQ) | [03:06](https://youtu.be/S0_qX4VJhMQ?t=186) 正方形边长增加时，多出两条细带和一个小角。推广到幂函数，再用定面积矩形和单位圆解释倒数与正弦。 | 题 2 的平方项为什么要乘二？两个输入边各贡献一次。 |
| 4 [链式法则和乘积法则（Visualizing the chain rule and product rule）](https://youtu.be/YG15m2VwSjA) | 相加时局部变化相加。[06:10](https://youtu.be/YG15m2VwSjA?t=370) 处理长宽同时变化的矩形，保留两条细带。[11:06](https://youtu.be/YG15m2VwSjA?t=666) 复合函数逐层传递扰动，变化倍率沿同一路径相乘。 | 回到题 2，把导数的两个因子标在边上，再读[阶段 1](../01-micrograd/README.md)的共享节点。 |
