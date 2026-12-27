# 逐集笔记：看完能写哪一行代码？

[课程入口](README.md) · [术语表](GLOSSARY.md) · [论文导读](PAPER.md)

前七节对应计划明确指定的七个视频。最后两节是论文作者提供的演示和报告。时间是**跳转点**，不需要连续看完。每一节先讲原视频，再单列迁移到神经辐射度缓存（Neural Radiance Caching，NRC）时要改的地方。

核对依据：3Blue1Brown 的[原始字幕库](https://github.com/3b1b/captions/tree/9aef876b0ed62ce4f099c0a2f0e7a52e8d1058c9/2017)与视频章节；Andrej Karpathy 的[课程目录](https://karpathy.ai/zero-to-hero.html)、视频章节和配套笔记本。第 1、3 讲还核对了自动字幕；第 4 讲自动字幕请求受限，该讲依据章节和作者笔记本归纳。论文配套视频依据原片中的画面、图表与字幕卡总结。这里没有逐字转载字幕。

<a id="v1"></a>
## 1 · 一个神经网络究竟算什么？（But what is a neural network?）

[3Blue1Brown，第 1 章，18:40](https://youtu.be/aircAruvnKk) · [阶段 0](00-start/README.md)

**问题**：同一个数字，两个人写出来的像素差很多，怎样得到同一个答案？

- [02:42](https://youtu.be/aircAruvnKk?t=162) 把一张 28 乘 28 的灰度图摊开。输入层有 784 个数。两个隐藏层各有 16 个数，输出层的 10 个数分别对应数字 0 到 9。图里亮起来的圆点表示本次输入产生的激活值（activation）。
- [05:31](https://youtu.be/aircAruvnKk?t=331) 用边缘、线段、圆环解释分层的动机。可以假设靠前的神经元检测局部特征，后面再组合。这个假设能帮助理解架构，训练并不保证每个神经元都能这样命名。
- [08:38](https://youtu.be/aircAruvnKk?t=518) 给一条边两侧的像素设置正负权重。只有亮暗排列合适时，加权和才大。偏置（bias）移动触发阈值。非线性函数决定该把多大的响应传下去。
- [11:34](https://youtu.be/aircAruvnKk?t=694) 这张网有 12,960 个权重和 42 个偏置。**图像每次改变，参数在一次推理期间保持不变。** [13:26](https://youtu.be/aircAruvnKk?t=806) 用矩阵乘法一次计算整层。[17:03](https://youtu.be/aircAruvnKk?t=1023) 补充整流线性单元（ReLU）和 Sigmoid 的区别。

**迁移**：渲染器递交一条表面记录，网络回答这个点朝指定方向的三个线性颜色通道。一个批次里可以有许多彼此无关的表面点。无需先构造整幅图。

**暂停练习**：把输出层改为三个颜色通道，上一层保留 16 个激活值。有偏置时需要几个输出层参数？每通道 16 个权重和一个偏置，一共 51 个。高动态范围的预测允许大于 1，末层不套 Sigmoid。

<a id="v2"></a>
## 2 · 参数怎样自己变化？（Gradient descent, how neural networks learn）

[3Blue1Brown，第 2 章，20:33](https://youtu.be/IHZwWFHWa-w) · [阶段 0 的单像素实验](00-start/first_pixel.py)

- [01:49](https://youtu.be/IHZwWFHWa-w?t=109) 收集输入和期望答案。用训练集调参数，用模型没有看过的例子检查泛化（generalization）。随机初始化时输出往往很差。
- [03:01](https://youtu.be/IHZwWFHWa-w?t=181) 每个输出与目标做差、平方、求和，再在样本间平均。这个标量称为代价或损失（cost / loss）。只有对错的指示值通常不能告诉你细微改动该往哪边走。
- [06:55](https://youtu.be/IHZwWFHWa-w?t=415) 把代价画成山谷。一个参数看斜率；很多参数把各方向的斜率排在一起，就得到梯度（gradient）。负梯度给出欧氏距离下局部下降最快的方向。走多远还要指定学习率（learning rate）。
- [11:18](https://youtu.be/IHZwWFHWa-w?t=678) 梯度各分量的大小反映局部敏感度。步子太大可能跨过谷底。局部下降不保证到达全局最低点。
- [13:01](https://youtu.be/IHZwWFHWa-w?t=781) 查看学到的权重和网络面对陌生噪声时的输出。分类准确并不证明内部形成了人想象中的特征。后段还讨论如何入门和从实验中学习。

**迁移**：把同一面墙的两次路径采样当作两个不同答案。样本分别为 0 和 4 时，最小平方损失对应预测 2。此时平均损失仍为 4。**有噪声时，训练损失不为零可以是正确结果。**

**暂停练习**：若把两次采样先各自裁到 1，再平均会得到 0.5。这个实验说明为什么训练标签必须保留线性高动态范围（High Dynamic Range，HDR）。

<a id="v3"></a>
## 3 · 谁该为误差负责？（Backpropagation, intuitively）

[3Blue1Brown，第 3 章，12:47](https://youtu.be/Ilg3gGewQ5U) · [阶段 1](01-micrograd/README.md)

- [03:07](https://youtu.be/Ilg3gGewQ5U?t=187) 先只看一个训练例子。提高正确输出有三种局部办法：提高它的偏置、改变进入它的权重、改变上一层的激活。上一层激活是计算结果。想改变它，还须继续向前面的层追溯。
- 如果一个输入当前特别大，对应权重稍动就能显著改变加权和。如果连接权重为负，增大输入反而会压低输出。可见“该改多少”和“该往哪边改”由不同的局部量控制。
- 同一个隐藏单元连接多个输出。它们可能提出相反的调整要求。所有分支的贡献要相加。对一个样本得到一组建议，再合并不同样本的建议。
- [09:33](https://youtu.be/Ilg3gGewQ5U?t=573) 随机打乱，切成小批次（mini-batch），用一批估计总体梯度。每步便宜，但方向有噪声。

**迁移**：红、绿、蓝三个输出会共同调整一个隐藏层。哈希表中的同一个特征也可能服务于多个位置。共享参数须累加梯度。另一方面，计算光路的训练标签时只累积光能，不需要对场景求导。

**暂停练习**：同一参数从两条分支收到正 3 和负 2 的梯度。合并后是正 1；用梯度下降时该参数会减小。直接覆盖只留下负 2，会走反方向。

<a id="v4"></a>
## 4 · 把直觉写成链式法则（Backpropagation calculus）

[3Blue1Brown，第 4 章，10:17](https://youtu.be/tIeHLnjs5U8) · [标量实现](01-micrograd/scalar.py)

- [00:38](https://youtu.be/tIeHLnjs5U8?t=38) 先缩小到每层只有一个神经元。最后一个权重改变加权和，加权和改变激活，激活改变代价。分别问“上游变一点，下游变化多少”。
- [03:56](https://youtu.be/tIeHLnjs5U8?t=236) 三段敏感度相乘。对平方误差、激活函数、线性层分别求导。把激活前的量单独命名，便于重复使用中间值。
- [05:39](https://youtu.be/tIeHLnjs5U8?t=339) 改为对偏置求导，最后一段局部导数为 1；对上一层激活求导，最后一段换成对应权重。这次得到的结果正好能继续交给上一层。
- [06:42](https://youtu.be/tIeHLnjs5U8?t=402) 恢复多个神经元。沿同一路径乘局部导数，沿不同路径加贡献。处理全数据时再按定义平均。

**迁移**：在缓存里，网络先输出一个去掉反射率影响的值。乘回材质反射率后再算损失，这个乘法也会参加反向传播。反射率越小，同样的输出改变量对像素影响越小。

**暂停练习**：输入是 2，权重是 3，偏置是负 1。经过 ReLU 后得到 5，目标是 4。平方误差对输出的导数为 2，对权重的导数为 4，对偏置的导数为 2。若把偏置改成负 7，ReLU 的输入为负，两项梯度都变成零。

<a id="v5"></a>
## 5 · 从零搭反向传播引擎（The spelled-out intro to neural networks and backpropagation: building micrograd）

[Zero to Hero，第 1 讲，约 2 小时 25 分](https://youtu.be/VMj-3S1tku0) · [前半本](sources/nn-zero-to-hero/lectures/micrograd/micrograd_lecture_first_half_roughly.ipynb) · [后半本](sources/nn-zero-to-hero/lectures/micrograd/micrograd_lecture_second_half_roughly.ipynb)

| 跳转 | 视频做了什么 | 在本地复现什么 |
|---|---|---|
| [08:08](https://youtu.be/VMj-3S1tku0?t=488)、[14:12](https://youtu.be/VMj-3S1tku0?t=852) | 微调一个输入，观察函数值变化；再固定其余输入看偏导 | 同一个小表达式先手算，再做中心差分 |
| [19:09](https://youtu.be/VMj-3S1tku0?t=1149)、[32:10](https://youtu.be/VMj-3S1tku0?t=1930) | `Value` 封装标量，运算产生新节点，记录父节点。手动把最终标量对各节点的导数填回图中 | 读 [engine.py](sources/micrograd/micrograd/engine.py) 的 `__add__`、`__mul__`；画图可看 [trace_graph](sources/micrograd/trace_graph.ipynb) |
| [51:10](https://youtu.be/VMj-3S1tku0?t=3070)、[52:52](https://youtu.be/VMj-3S1tku0?t=3172) | 沿梯度改少量参数。把多项式换成带双曲正切（tanh）的神经元 | 分清“让输出变大”和“让误差变小”分别要朝哪个方向走 |
| [1:09:02](https://youtu.be/VMj-3S1tku0?t=4142)、[1:17:32](https://youtu.be/VMj-3S1tku0?t=4652) | 每个运算保存自己的反向函数。先构建拓扑序，再倒序执行，使下游贡献先到齐 | 读 `backward` 中的 `build_topo`；本地练习用边上的局部导数代替闭包 |
| [1:22:28](https://youtu.be/VMj-3S1tku0?t=4948) | 同一节点参加多次运算时，覆盖梯度会丢掉先前贡献 | 对输入 3 测试“平方再加自身”，答案 7。区分“节点访问一次”和“每条边都贡献一次” |
| [1:27:05](https://youtu.be/VMj-3S1tku0?t=5225)、[1:39:31](https://youtu.be/VMj-3S1tku0?t=5971) | 用指数、加减乘除分解 tanh，并对照 PyTorch | 运行 `python lab.py 1`，比较数值和两个输入的梯度 |
| [1:43:55](https://youtu.be/VMj-3S1tku0?t=6235) 至 [2:01:12](https://youtu.be/VMj-3S1tku0?t=7272) | 从神经元搭出层和多层感知机（MLP）。构造小数据集，写损失，收集参数，重复清梯度、反传、更新 | 读 [nn.py](sources/micrograd/micrograd/nn.py)，运行 `python lab.py 1 --moons` |
| [2:16:46](https://youtu.be/VMj-3S1tku0?t=8206)、[2:21:10](https://youtu.be/VMj-3S1tku0?t=8470) | 回看成品仓库，追踪 PyTorch 的导数实现 | 课堂和成品有差异。成品示例用 ReLU，`exp`、`tanh` 在本地练习另写 |

**迁移**：后面张量变大，仍只需记录每个算子的输入和反向规则。能用一条标量链解释梯度，就能检查相对损失中哪一条边必须切断。

<a id="v6"></a>
## 6 · 训练一个多层感知机（Building makemore Part 2: MLP）

[Zero to Hero，第 3 讲，约 1 小时 15 分](https://youtu.be/TCH_1BHY58I) · [作者笔记本](sources/nn-zero-to-hero/lectures/makemore/makemore_part2_mlp.ipynb) · [阶段 3](03-pytorch-fit/README.md)

课程总编号是第 3 讲，系列内部编号是 Part 2。例子用前三个字符预测下一个字符。这里只需要理解样本、批次、网络和验证。

1. [01:48](https://youtu.be/TCH_1BHY58I?t=108) 至 [09:03](https://youtu.be/TCH_1BHY58I?t=543)：先定义训练对。名字从左向右滑动，每个窗口对应一个目标。换成渲染器后，一个窗口对应一条顶点记录，一个目标对应从该点估计的散射辐亮度。
2. [12:19](https://youtu.be/TCH_1BHY58I?t=739)：输入字符编号只是地址。查嵌入表（embedding table）得到可训练向量。[18:35](https://youtu.be/TCH_1BHY58I?t=1115) 把几个向量拼成一行，理解存储（storage）、视图（view）和批维。阶段 4 将从查一个表项改为插值多个表项。
3. [29:15](https://youtu.be/TCH_1BHY58I?t=1755) 至 [32:49](https://youtu.be/TCH_1BHY58I?t=1969)：比较手写概率与交叉熵（cross-entropy）实现，说明数值稳定性。NRC 输出三个可同时很亮的连续通道，不能把它们归一成总和为 1 的概率。
4. [37:56](https://youtu.be/TCH_1BHY58I?t=2276)：先让网络记住一个小批次。如果记不住，先查索引、形状、学习率和参数更新。相同输入对应不同标签时，误差下限可能大于零。[41:25](https://youtu.be/TCH_1BHY58I?t=2485) 再换随机小批次。
5. [45:40](https://youtu.be/TCH_1BHY58I?t=2740)：扫描学习率，观察损失从下降到不稳定的范围。[53:20](https://youtu.be/TCH_1BHY58I?t=3200) 留出验证集调参数，测试集留到最后。若先把同一个名字切成多个窗口再随机分组，可能高估泛化能力；光路也有同样的问题。
6. [1:00:49](https://youtu.be/TCH_1BHY58I?t=3649) 之后改变隐藏层宽度和嵌入维度，画嵌入图，最后采样生成名字。把它迁移成“固定训练步数，只改编码，比较独立参考误差”。

**暂停练习**：同一像素的 64 条路径随机分到两个集合，能检验什么？能检验同一相机位置下对独立噪声样本的拟合。要测新视角，必须另外留出相机位置。

<a id="v7"></a>
## 7 · 网络为什么学不动？（Building makemore Part 3: Activations & Gradients, BatchNorm）

[Zero to Hero，第 4 讲，约 1 小时 55 分](https://youtu.be/P6sfmUTpUmc) · [作者笔记本](sources/nn-zero-to-hero/lectures/makemore/makemore_part3_bn.ipynb) · [本地诊断](03-pytorch-fit/torch_fit.py)

| 跳转 | 视频里的诊断 | NRC 场景中怎么查 |
|---|---|---|
| [04:19](https://youtu.be/P6sfmUTpUmc?t=259) | 训练初始损失过大。随机网络一开始就很确信某个错误类别。缩小最后一层的初始响应 | 和常数预测、首批目标均值比较。查看 HDR 极值、网络初值和输入尺度 |
| [12:59](https://youtu.be/P6sfmUTpUmc?t=779) | tanh 两端饱和，导数接近零。看激活直方图和神经元在整批中的响应 | ReLU 重点看始终不激活的列。单次约一半为零不等于一半神经元死亡 |
| [27:53](https://youtu.be/P6sfmUTpUmc?t=1673) | 连接数变多时，加权和的方差会变。按扇入（fan-in）选择初始化尺度，讨论何恺明初始化（Kaiming initialization） | 检查前五层的激活尺度是否逐层变小或放大 |
| [40:40](https://youtu.be/P6sfmUTpUmc?t=2440) 至 1:14:10 | 批归一化（Batch Normalization）用批统计量调整中间值，推理时使用累计统计。后面以残差网络（ResNet）为例 | 按计划可跳过这段。原版 NRC 不需要批归一化 |
| [1:18:35](https://youtu.be/P6sfmUTpUmc?t=4715) | 把代码重构成层；保留中间输出便于检查 | 将 `Linear`、`ReLU` 串起来，记录层名和形状 |
| [1:26:51](https://youtu.be/P6sfmUTpUmc?t=5211)、[1:30:54](https://youtu.be/P6sfmUTpUmc?t=5454) | 画前向激活和反向梯度直方图。再移除非线性做对照 | 只堆线性层仍等价于一层仿射变换，无法靠深度创造折点 |
| [1:36:15](https://youtu.be/P6sfmUTpUmc?t=5775)、[1:39:55](https://youtu.be/P6sfmUTpUmc?t=5995) | 看参数、梯度和实际更新相对参数本身的量级。在后段加入批归一化重看这些图 | 用 Adam 时直接比较更新前后的权重。梯度乘学习率只对最简单的 SGD 给出实际步幅 |

**暂停练习**：损失曲线不动时，按次序看输入范围、每层激活、参数梯度、更新前后权重。如果梯度有限且非零，权重却完全不变，先检查参数有没有交给优化器、是否漏调更新、半精度是否跳步。

<a id="v8"></a>
## 8 · 论文补充视频（Real-time Neural Radiance Caching for Path Tracing）

[NVIDIA Research 原片，约 3:22](https://d1qx31qr3h6wln.cloudfront.net/publications/nrc-video.mp4) · [项目页](https://research.nvidia.com/publication/2021-06_real-time-neural-radiance-caching-path-tracing)

- 前约 50 秒：在机械结构和室内场景切换路径追踪、直接光重采样和缓存。先留意暗部和间接反射的颗粒。直接光时空储层重采样（ReSTIR）与 NRC 解决光路的不同部分。
- 约 00:55：再次显示动画，这次叠加去噪器。评价缓存本身时需单独看去噪前的结果。
- 约 01:20–02:20：在沙发、茶几、花瓶和墙面上，先把首个交点的缓存预测直接画出来，再把缓存放在短路径的末端。前者能暴露学习误差，后者能保留首个表面的细节。留意画面中的重置（RESET）标记。
- 约 02:25 起：灯光、几何和视角发生变化时，观察缓存如何重新适应。最后一段标明每像素 256 次采样、每帧约 3 秒，用于观察时间稳定性。不能用它估计实时帧率。

**复现**：阶段 7 并排输出首交点预测、追一跳再查询、完整路径和高采样参考；阶段 8 移灯后逐帧记录误差。

<a id="v9"></a>
## 9 · 作者报告：从路径到 GPU（GTC 2021）

[Thomas Müller，作者保存的报告，约 30 分钟](https://tom94.net/data/publications/mueller21realtime/mueller21realtime-gtc.mp4) · [GTC 页面](https://www.nvidia.com/en-us/on-demand/session/gtcspring21-e31307/)

- **约 00–04 分**：比较长路径、辐照度探针和预测反射光的缓存。用同一场景逐步加上 ReSTIR 和 NRC，观察噪声变化。
- **约 04–08 分**：相机先发短路径，约百分之几继续追踪以收集样本。训练后缀上的光向前面顶点传递。动态场景需要频繁更新；渲染时可用平滑后的权重降低抖动。
- **约 08–15 分**：在首交点直接显示缓存，对照静态房间、街道、机器和动态照明的参考图。观察颜色、自遮挡，也要找沿坐标轴的条纹。只看正常渲染会掩盖一部分误差。
- **约 15–17 分**：镜面反射的方向集中，漫反射散布更快。锥体足够宽时再查缓存。阈值控制路径长度与近似误差。
- **约 17–24 分**：窄网络让一个线程块分批计算多层，避免反复把中间激活写回显存。性能图将追踪、查询、训练分开。理解加速时须同时计算“省了多少追踪”和“增加多少网络开销”。
- **约 24–30 分**：讨论体散射、采样、去噪和减少条纹的输入编码，最后谈到其他能复用小网络的任务，如有符号距离场（Signed Distance Field，SDF）。

**检验**：若网络花 3 毫秒，缩短路径只省 1 毫秒，整帧就会慢 2 毫秒。此时可以研究相同耗时的画质优势，不能只用网络吞吐率宣称整帧加速。
