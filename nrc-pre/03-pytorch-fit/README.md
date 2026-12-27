# 3 · 读懂一次 PyTorch 训练

[上一课](../02-regression-numpy/README.md) · 第 5–6 周 · [总目录](../README.md) · [下一课](../04-encodings/README.md)

先读 [Karpathy 第 3 讲](../VIDEOS.md#v6) 的小批次与验证，再读[第 4 讲](../VIDEOS.md#v7)的初始化和诊断。上游 [Part 2](../sources/nn-zero-to-hero/lectures/makemore/makemore_part2_mlp.ipynb) 的 `emb = C[X]` 可以当成纹理查表理解。[Part 3](../sources/nn-zero-to-hero/lectures/makemore/makemore_part3_bn.ipynb) 中搜索 `visualize histograms`。笔记本里读取的 `names.txt` 来自[这里](../sources/makemore/names.txt)。只读诊断代码无需准备字符数据。

## 3.1 把上节的数组换成张量

> **构建与验证**：使用 PyTorch 预编译包时无需构建。重写训练循环后先做[两条样本对照 V2](../BUILD_AND_VERIFY.md#v2)，确认更新顺序。换显卡后，计时前先做[环境检查 V1](../BUILD_AND_VERIFY.md#v1)。

张量（tensor）在这里就是带形状、数据类型和设备信息的多维数组，还能记录产生它的运算。先区分三种对象：

| 对象 | 谁产生它 | 你需要做什么 |
|---|---|---|
| 输入和目标 | 坐标生成器或路径追踪器 | 放到同一设备。通常不对它们求导 |
| 参数（`nn.Parameter`） | 网络层 | 给优化器注册；更新后跨批次保留 |
| 激活值和损失 | 本次前向运算 | 反向传播需要它们；记录日志时不要保留整张计算图 |

`nn.Module` 管理子层、参数和缓冲区。`nn.Sequential` 按顺序调用子层。普通 Python 列表里的子层不会自动注册，手写多层时改用 `nn.ModuleList`。`model.parameters()` 返回可训练参数；`model.state_dict()` 还包括需要保存的缓冲区。

**矩阵朝向**：上节 NumPy 把输出神经元放在权重的列上；`nn.Linear(2, 64)` 将权重保存为 64 行 2 列，前向自动转置。移植 NumPy 参数时要转置；偏置保持长度 64。观察 `restored[0].weight[0, 0]` 就是在读第一层第一个输出对第一个输入的系数。

### 先用两条坐标核对三种写法

```powershell
python lab.py 1
python lab.py 3 --one-batch
```

打开 [one_batch.py](one_batch.py)。它在 CPU 上用双精度计算。两条记录和初始参数来自阶段 1。`TensorDataset` 按行把输入与目标配成一对，`DataLoader` 一次取两对。第一批的形状依次为 `(2, 2)`、`(2, 4)`、`(2, 3)`、`()`。最后的空括号表示损失是一个标量。第一条预测约为红 0.0232、绿 0.2436、蓝 −0.3221。未训练的线性输出可以是负数。

1. 代码把每个神经元的权重放入阶段 2 矩阵的一列，再复制给 PyTorch 的一行。`copy_` 在关闭梯度记录的上下文里写入初值。若两个优化器共用同一块参数存储，第一次更新后就无法独立对照。
2. `loss.backward()` 后，第一层第一个权重仍是 0.58668，梯度约为正 0.23012。第一次 Adam 更新后，它降至 0.58368。回到上一课的偏差修正，解释为什么改变量接近学习率 0.003。
3. 三步更新前的 MSE 依次为 0.367125、0.360501、0.353831。程序逐步核对 NumPy 和 PyTorch 的前向值、27 个梯度和全部新参数。第一步的损失应与阶段 1 完全对应。

**原版代码怎么读**：依次执行下列脚本，找到每次删掉的手写逻辑。均使用抓取的 [PyTorch Tutorials](../sources/tutorials/README.md) 原文件。部分文档字符串在 Python 3.13 会报转义字符警告。

```powershell
python sources/tutorials/beginner_source/examples_tensor/polynomial_tensor.py
python sources/tutorials/beginner_source/examples_autograd/polynomial_autograd.py
python sources/tutorials/beginner_source/examples_nn/polynomial_nn.py
python sources/tutorials/beginner_source/examples_nn/polynomial_optim.py
```

从[手写梯度](../sources/tutorials/beginner_source/examples_tensor/polynomial_tensor.py)到[自动求导](../sources/tutorials/beginner_source/examples_autograd/polynomial_autograd.py)，再到[注册层](../sources/tutorials/beginner_source/examples_nn/polynomial_nn.py)和[优化器](../sources/tutorials/beginner_source/examples_nn/polynomial_optim.py)。锁定版本的第二个脚本开头说明仍写正弦，实际标签用 `torch.exp(x)`。最后一个用 RMSprop。比较的是实现分工，不能直接横比这几个脚本的损失数值。

## 3.2 从空白文件写出训练循环

先看[完整可运行文件](torch_fit.py)的 `train` 函数。把混合精度和日志暂时折叠，主干只有这些动作：

```python
model = mlp(2).to(device)
optimizer = torch.optim.Adam(model.parameters(), lr=0.002)
for step in range(steps):
    ids = torch.randint(len(x), (batch,), device=device)
    optimizer.zero_grad(set_to_none=True)
    prediction = model(x[ids])
    loss = torch.nn.functional.mse_loss(prediction, target[ids])
    loss.backward()
    optimizer.step()
```

这里的 `mlp`、`x`、`target` 等来自同一个脚本。这段是阅读用的主干，运行完整脚本即可。

1. **创建网络一次**。放在循环里会每步重置。创建优化器也只做一次，避免丢掉 Adam 的历史。
2. 一组索引同时选坐标和答案。这里所有数据已在显存里，直接取行。数据放不下时再用 `Dataset` 和 `DataLoader` 分批加载。不要对输入和标签分别洗牌。
3. 清除上一批梯度。`set_to_none=True` 可区分从未收到梯度与收到零梯度。
4. 前向在批次上得到三通道预测。`prediction.shape` 必须与 `target[ids].shape` 完全相同；只差一个轴也可能触发错误广播。
5. 把误差变成一个标量。默认 MSE 对样本和通道一起平均。
6. `backward()` 根据记录的运算计算梯度。查看参数的 `.grad`。默认中间张量不会保留 `.grad`，若要查看，在反向之前调用 `retain_grad()`。
7. `step()` 读取梯度并修改权重。**只调用反向不会学习**。完成这一步才开始下一次前向。

## 3.3 五层宽 64：怎样判断训练是否健康

本实验与论文一样有五个隐藏层，每层 64 个 ReLU，最后一个线性层输出 RGB。为让二维原始坐标更容易产生折点，这里保留偏置。阶段 7 的论文结构关闭偏置。

$$
\operatorname{Var}(w)\approx\frac{2}{d_{\rm in}},\qquad
\sigma_w\approx\sqrt{\frac{2}{d_{\rm in}}}.
$$

其中 $\operatorname{Var}(w)$ 是单个初始权重 $w$ 的方差，$d_{\rm in}$ 是该神经元收到的输入数，$\sigma_w$ 是初始化标准差。$\approx$ 表示近似，$\sqrt{\cdot}$ 表示开平方。这个估计假设不同项近似独立、权重均值为零、激活前分布近似对称。点积会把多项的二阶矩累加，ReLU 大致挡掉一半的二阶矩，所以系数为 2。输入数为 64 时标准差约 0.177。末层没有 ReLU，示例单独使用较小的 Xavier 初始化。

$$
R=\frac{\lVert W_{\rm after}-W_{\rm before}\rVert_F}
        {\max(\lVert W_{\rm before}\rVert_F,\epsilon)}.
$$

其中 $R$ 是一次实际更新相对原权重的比例，$W_{\rm before}$、$W_{\rm after}$ 是更新前后的权重矩阵，$\lVert\cdot\rVert_F$ 是所有元素平方和的平方根，即弗罗贝尼乌斯范数（Frobenius norm）。$\max$ 选较大值，$\epsilon$ 是防止分母为零的小量。比例长期为零可能是参数漏注册；突然很大可能是学习率或输入尺度有误。不要仅凭单步比值断定训练失败。

```powershell
python lab.py 3
python lab.py 3 --cpu --batch 512 --steps 100
```

第二行是可选的 CPU 快速检查，会覆盖同名的 FP32 输出。默认每步 16,384 条输入。读 `out/03/`：

- `fp32-loss.csv`、`fp32-loss.png`：总体下降和局部波动。**先试一个固定小批次**，再看随机批次。
- `fp32-hist.png`、`fp32-layers.csv`：最后一批上，梯度在更新前取得，激活在更新后重新计算。`zero_fraction` 看整体稀疏度，`zero_columns` 看整批都关闭的神经元。换许多批次仍关闭才值得怀疑。
- `fp32.pt`：保存权重、优化器、精度缩放器和步数。新建网络后恢复权重，对照相同输入断言输出一致。精确断点续训还要恢复随机数状态、采样器位置和学习率调度状态。
- `timing.csv`：同样的随机序列，比较单精度（FP32）与自动混合精度（Automatic Mixed Precision，AMP）。默认前 20 步预热；计时前后同步，包含取样、训练和少量日志，不含画图读盘。

`autocast` 让合适的乘法使用半精度（FP16），损失回到 FP32。`GradScaler` 放大反向信号以减小下溢；读取梯度范数前先反缩放。出现无穷值时可能跳过更新。小网络的调度成本可能高于半精度节约的时间。阶段 9 才会系统减少这类开销。

**推理的两个开关**：`eval()` 改变丢弃法（Dropout）、批归一化等层的行为；`no_grad()` 关闭计算图记录。两者职责不同。当前网络没有这两种层，仍按标准流程切换。

## 过关与排错

- [ ] 10 分钟内重写主干。能指出哪里清梯度、哪里求导、哪里更新。
- [ ] 去掉一次 `optimizer.step()`，确认梯度仍存在，权重改变量变成零。
- [ ] 记录每层梯度和激活分布，比较两种精度。检查点重新加载后的结果通过数值断言。

**按问题查本地代码**：[张量索引与内存共享](../sources/tutorials/beginner_source/basics/tensorqs_tutorial.py) · [样本如何组成批次](../sources/tutorials/beginner_source/basics/data_tutorial.py) · [如何注册子层](../sources/tutorials/beginner_source/basics/buildmodel_tutorial.py) · [自动求导](../sources/tutorials/beginner_source/basics/autogradqs_tutorial.py) · [训练与测试循环](../sources/tutorials/beginner_source/basics/optimization_tutorial.py) · [自动混合精度](../sources/tutorials/recipes_source/recipes/amp_recipe.py) · [权重加载](../sources/tutorials/beginner_source/basics/saveloadrun_tutorial.py)。部分官方脚本会用到 TorchVision 或下载数据集，只读时无需安装。

进阶选读：[TensorBoard 日志](../sources/tutorials/recipes_source/recipes/tensorboard_with_pytorch.py)把步数和标量写到事件文件；[torch.compile](../sources/tutorials/intermediate_source/torch_compile_tutorial.py)尝试捕获张量计算图并生成优化代码。比较编译前后时要单列首次编译开销，把打印、读文件和 `.item()` 放到被编译函数外。本课默认把数值保留在 CSV，便于独立重算。延伸阅读：[PyTorch 基础](https://docs.pytorch.org/tutorials/beginner/basics/intro.html) · [Prince 第 7 章](../sources/udlbook/Notebooks/Chap07/)。
