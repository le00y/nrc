# 0 · 先算一个像素，再装工具

[总目录](../README.md) · 第 1 周 · [下一课：一个数怎样反传](../01-micrograd/README.md)

你会写路径追踪器里的函数。现在假设有一个函数 `query(surface, outgoing)`，它输出一个表面点向给定方向反射的线性 RGB 辐亮度（radiance）。灯移动后，答案也要变。能不能一边渲染，一边用刚追过的路径改进这个函数？这就是神经辐射度缓存（Neural Radiance Caching，NRC）的出发点。

## 第一次运行：不装任何第三方包

以下命令都从 `nrc-pre` 目录执行。第一次进入时，从仓库根目录运行：

```powershell
cd nrc-pre
python lab.py 0
```

打开 [first_pixel.py](first_pixel.py)。先遮住运行结果，自己填这张表。为了能手算，只看红色通道。所有数值使用相同的线性辐亮度单位，权重无量纲。

| 路径 | 第一面墙的直接光 | 第一面至第二面的散射权重 | 第二面墙朝第一面的光 | 到相机的值 |
|---|---:|---:|---:|---:|
| A：第二面没采到灯 | 0.25 | 0.5 | 0 | 0.25 |
| B：第二面采到灯 | 0.25 | 0.5 | 4 | 2.25 |
| 两条等概率路径的平均 | 0.25 | 0.5 | 2 | 1.25 |

**把缓存放在第二面墙上。** 如果它每次回答 2，就不必再用一次随机采样在 0 和 4 之间碰运气。若它回答 1.8，像素变成 1.15。这个像素很稳定，却比正确均值暗 0.10。这就是用偏差（bias）换方差（variance）。真实路径还有首段采样、可见性等其他噪声，缓存只替代尾部。

现在学一个数。最简单的“网络”只有一个可修改的参数。让它分别与两个答案比较：

$$
J(w)=\frac{(w-0)^2+(w-4)^2}{2},\qquad
J'(w)=2w-4,\qquad
w_{\text{new}}=w-\eta J'(w).
$$

其中：

- $w$ 是当前缓存值。$J$ 是两个样本的平均平方损失，$J'$ 是损失对缓存值的导数。平方让正负误差不能抵消。
- $w_{\text{new}}$ 是更新后的参数。$\eta$ 是学习率，实验里取 0.25。这里的“新”表示一次优化之后。

初始猜测是 0。导数为负 4，说明把猜测提高一点能减小损失。第一次更新得到 1，第二次得到 1.5。继续做就会接近 2。**前向计算**产生猜测，**损失**衡量猜错多少，**反向计算**求导，**优化器**修改参数。四者分工到阶段 8 仍然一样。

> 自己改一行：把更新中的 0.25 改成 1.0。猜测会在 0 和 4 之间往返。把学习率改回去，再把两个样本都改成 4，观察网络是否还收敛到 2。程序末尾的原例说明只适用于原始参数。

## 先备知识自检

若对矩阵方向、局部斜率或按概率加权还不熟，先读[数学预备课](MATH.md)，运行 `python lab.py 0 --math`。里面有 13 个短视频的逐集笔记、三道带答案的计算题。全程可以只用 Python 标准库。

1. **数组与矩阵**：一条记录是长度固定的向量。一批记录按行叠起来。给每行应用相同的一组点积，就是矩阵乘法。最后一个轴存特征，第一轴存记录。阶段 2 会从一条点积推完整批次。
2. **导数与偏导数**：只动一个参数，其余量固定。输出改变量除以参数改变量，步子足够小时就是局部斜率。多个参数各有一个偏导数，把它们排在一起就是梯度。阶段 1 用数字验证它。
3. **期望与采样**：期望是按概率加权的平均。独立重复采样能减小样本均值的方差。样本量增至四倍，有限方差下标准误差减半。系统性漏算的光不会因此回来。阶段 5 解释有噪声的标签，阶段 6 解释概率密度。
4. **训练与推理**：训练（training）可以改权重；推理（inference）只使用当前权重算答案。样本输入按查询而变，权重由许多查询共享。**一个网络能表示许多点的函数**，所以不需要为每个表面点单独训练一个网络。

## 第一周的阅读顺序

1. 先读[论文导读的第一遍](../PAPER.md)，看论文图 1、图 2、图 4。把尚不懂的词在[术语表](../GLOSSARY.md)里找出来，不必先推公式。
2. 依次读或看 [3Blue1Brown 第 1 章](../VIDEOS.md#v1)、[第 2 章](../VIDEOS.md#v2)、[第 3 章](../VIDEOS.md#v3)、[第 4 章](../VIDEOS.md#v4)。每一章都有一题可以心算。
3. 看[论文配套演示](../VIDEOS.md#v8)。在沙发场景里分辨“首交点直接显示预测”和“追踪后再查询”。这是阶段 7 的两个不同输出。
4. 本仓库已有 Git 和分阶段目录。不要在 `nrc-pre` 内再初始化版本库。[源码索引](../sources/README.md)说明哪些文件已经抓取、如何补齐与核验。

## 在 Windows 上建立独立环境

> **构建与验证**：单像素和数学练习无需构建。首次使用显卡，或更换驱动、解释器后，再做[环境检查 V1](../BUILD_AND_VERIFY.md#v1)。只用 CPU 时跳过下面最后一行。

本目录的实验使用 Python 3.13；纯 Python 例子可用 3.11 或更新版本。下面给出 PowerShell 命令。若已有本目录的 `.venv`，直接激活并检查即可。不要让根项目的 `uv sync` 覆盖实验环境。

```powershell
uv venv --python 3.13 .venv
.\.venv\Scripts\Activate.ps1
uv pip install -r requirements.txt
uv pip install torch --index-url https://download.pytorch.org/whl/cu132
python lab.py 0 --check
```

- 若 PowerShell 限制脚本，省略激活。把安装命令改成 `uv pip install --python .venv\Scripts\python.exe -r requirements.txt`，第二条安装命令也带上同样的 `--python`，运行时用 `.\.venv\Scripts\python.exe lab.py 0 --check`。无需改系统策略。
- 上面的 PyTorch 索引沿用根项目的 CUDA 13.2 版本。先用 `nvidia-smi` 看驱动。其他系统按 [PyTorch 安装页](https://pytorch.org/get-started/locally/)选择匹配的包。要在无显卡环境先做数学实验，可以把索引改成 `https://download.pytorch.org/whl/cpu`。CPU 不能通过 GPU 验收。
- 预编译 PyTorch 包携带对应的 CUDA 运行库。`torch.version.cuda` 表示该包的构建版本；`nvcc --version` 表示本机 CUDA Toolkit 版本；`nvidia-smi` 的 CUDA 字段表示驱动支持的版本。它们不必显示完全相同的数字。
- 从源码安装阶段 4 的可选 `tinycudann` 绑定，或编译阶段 9 的原生程序时，需要 C++ 工具链。安装 [Visual Studio](https://visualstudio.microsoft.com/downloads/) 的“使用 C++ 的桌面开发”，包括 Windows SDK、MSVC、CMake。按 [CUDA Toolkit](https://developer.nvidia.com/cuda-downloads) 对照受支持的主机编译器。计划建议 Visual Studio 2022；本机使用已有的更新版本，细节见[实测](../RESULTS.md)。
- `cl` 只在开发者终端可见是常见情况。`python lab.py 0 --check` 还会实际在 GPU 上做一次自动求导，并检查 [NVIDIA Warp](https://nvidia.github.io/warp/) 能否识别 GPU。`tinycudann` 到阶段 4 再装。

## 过关

- [ ] 能说出单像素实验里标签是 0 和 4，缓存应答 2，像素均值是 1.25。能解释三者为什么不同。
- [ ] 能用自己的话解释术语表中前 15 个词。能指出训练和查询分别读写什么。
- [ ] 用 GPU 时，`torch.cuda.is_available()` 为真，标量反传通过，Warp 报告 CUDA 可用。缺 GPU 时先完成阶段 1–5 的小规模练习。

[下一课：为什么一个参数会收到多份梯度？](../01-micrograd/README.md)
