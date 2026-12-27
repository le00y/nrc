# 从一个像素学会神经辐射度缓存（Neural Radiance Caching，NRC）

这套课面向会编程、有图形学基础、还没训练过神经网络的读者。按[原学习计划](../docs/NRC-plan.md)从阶段 0 走到 10，每周约 10–15 小时。只学习渲染需要的回归、优化和采样知识。

**第一件事：算出墙上有多少光。** 相机射线打到白墙，白墙直接得到 0.25 单位红光。往下一面墙的反射权重是 0.5。第二面墙有一半机会返回 0，另一半返回 4。完整路径会给像素 0.25 或 2.25。若缓存能在第二面墙回答平均值 **2**，这个像素就得到 **1.25**。把 1.25 存进第二面墙会怎样？下一次查询又乘一次权重并加一次直接光，结果就错了。

这个例子包含了整门课的三个问题：**缓存应当回答什么？如何从随机光路学到这个答案？什么时候可以省掉剩下的光路？**

## 第一次学习

从仓库根目录打开 PowerShell。以下两条实验只需 Python 3.11 或更新版本，无需下载模型、编译或安装第三方包。

```powershell
cd nrc-pre
python lab.py 0
python lab.py 0 --math
```

1. 对照[阶段 0](00-start/README.md)的两条路径。第一次更新后，缓存从 0 变成 1。程序只做六步，末行给的是收敛极限。
2. 做[三道数学预备题](00-start/MATH.md)：矩阵乘法、链式法则、按概率加权。哪道题卡住就看该节对应的视频。
3. 看[论文图 2 的导读](PAPER.md#first)和[神经网络四章笔记](VIDEOS.md#v1)。第一次只要分清显示路径和训练路径。
4. 进入阶段 1 前，按[环境说明](00-start/README.md)准备 Python 包。此工作区已有 `.venv` 时，可直接用 `.\.venv\Scripts\python.exe` 替代下文的 `python`。不要覆盖已有实验环境。

此后命令默认从 `nrc-pre/` 执行。`python lab.py` 列出实验入口，`python lab.py 8 --help` 列出第 8 阶段的参数。**只读教程和随课图表时，无需构建或验证。** [构建与验证清单](BUILD_AND_VERIFY.md)按学习阶段列出何时需要执行、依赖和通过标准。

## 课程地图

每课先读“问题”和算例，再打开源代码中的指定函数。自己写一遍后，比较中间值。最后看该课的检查点。周数是建议进度。

| 周 | 阶段与讲义 | 最先打开的代码 | 学完能回答的问题 |
|---|---|---|---|
| 1 | [0 · 单像素与数学](00-start/README.md) | [pixel](00-start/first_pixel.py) | 为什么缓存值是 2，像素是 1.25？ |
| 2–3 | [1 · 标量反向传播](01-micrograd/README.md) | [原版 micrograd](sources/micrograd/micrograd/engine.py) → [Value.backward](01-micrograd/scalar.py) | 一个参数使用两次，梯度怎样合并？ |
| 4 | [2 · 用 NumPy 手写回归](02-regression-numpy/README.md) | [MLP.backward 与 Adam.step](02-regression-numpy/numpy_fit.py) | 一批坐标怎样共同改变权重？ |
| 5–6 | [3 · PyTorch 训练与诊断](03-pytorch-fit/README.md) | [两条记录](03-pytorch-fit/one_batch.py) → [训练循环](03-pytorch-fit/torch_fit.py) | 为什么有梯度，参数却可能没动？ |
| 7–8 | [4 · 输入编码](04-encodings/README.md) | [surface_features](04-encodings/features.py) → [图像实验](04-encodings/compare.py) | 16 个表面分量怎样变成 62 维特征？ |
| 9 | [5 · 有噪目标和时间变化](05-noisy-online/README.md) | [relative_l2、EMA](05-noisy-online/noisy.py) | 为什么要断开分母的梯度？闪烁少了会付出什么代价？ |
| 10–11 | [6 · 记录光路](06-tracer/README.md) | [walk](06-tracer/transport.py) → [targets](06-tracer/roomtrace.py) | 同一条路径上，五个散射点为何有五个不同标签？ |
| 12–13 | [7 · 离线缓存](07-offline-cache/README.md) | [单路径重放](07-offline-cache/one_path.py) → [RadianceCache](07-offline-cache/cache.py) | 为何首交点预测很平滑，一跳查询仍有噪点？ |
| 14–16 | [8 · 在线 NRC](08-nrc-online/README.md) | [four_steps、main](08-nrc-online/online.py) → [冻结实验](08-nrc-online/frozen.py) | 如何以短路径学习多次反射？怎样判断漏光？ |
| 17–20 | [9 · 原生 C++ / CUDA](09-nrc-realtime/README.md) | [render](09-nrc-realtime/render.cu) → [追踪与回推](09-nrc-realtime/paths.cuh) | 网络只花 1 毫秒，为什么整帧仍会变慢？ |
| 21–22 | [10 · 对读 RTXGI 与 SHaRC](10-production/README.md) | [图像与耗时比较](10-production/compare_runs.py) → [报告模板](10-production/REPORT.md) | 神经网络、体素均值与生产缓存各自保存什么？ |

## 两条贯穿课程的算例

**算例一：两条坐标，27 个参数。** 在阶段 1 逐个求导，阶段 2 把输入写成矩阵，阶段 3 用同一组初值执行三次更新。第一次更新前，三种写法的均方误差都应约为 0.367125。初学者可把断点放在 `loss.backward()` 与 `opt.step()` 之间。

```powershell
python lab.py 1
python lab.py 2
python lab.py 3 --one-batch
```

**算例二：一条光路，五个散射点。** 随课提供[真实路径](evidence/path.csv)、[离线权重](evidence/paper.npz)和[小型 CUDA 渲染结果](10-production/example/)。装好阶段 0 的 Python 包后，下列命令在 CPU 上即可运行，无需先生成百万条记录。第一条演示训练目标怎么来，第二条用线性图像重算误差。

```powershell
python lab.py 7 --one-path
python lab.py 10
```

先从图中每行的最后一列辨认灯、阴影和墙面，再看其余三列。首交点预测很平滑；一跳查询保留了首段随机采样。两者的误差不能混用。

![康奈尔箱和门洞房间，依次为完整单样本路径、首交点预测、一跳查询和高采样参考](evidence/offline.png)

### 准备自己训练时

先完成阶段 1–5。阶段 6 生成训练记录；阶段 7 用独立随机种子评估缓存；**阶段 7 验收通过后再做阶段 8**。重放随课样本不会生成验收文件。以下是缩小后的 CPU 练习，图像质量与运行时间不能用来替代正式实验。

```powershell
$env:NRC_RUN = 'small'
python lab.py 6 --cpu --size 32 --spp 24 --reference 256
python lab.py 7 --cpu --encoding paper --steps 500 --batch 1024 --repeats 8
```

先看 `out/small/07/cornell/paper/summary.json` 的 `passed` 和同目录的四张图。若为 `false`，按[阶段 7 排错](07-offline-cache/README.md)检查标签、编码和训练步数。通过后，在同一终端继续：

```powershell
python lab.py 8 --cpu --encoding paper --size 32 --tile 2 --frames 60 --move 35 --reference 256
Remove-Item Env:NRC_RUN
```

`NRC_RUN` 给实验分目录。未设置时写入 `out/阶段号/`，设置为 `small` 时写入 `out/small/阶段号/`。重跑相同配置会覆盖同名输出。保留第一次结果时，换一个名称并从依赖的最早阶段重跑；阶段 8 单独改超参数时可用 `--tag`。`evidence/` 是随课样本，常规实验不会写到这里。

## 按需要查阅

| 需要 | 去哪里 |
|---|---|
| 查英文缩写、区分同名概念 | [术语表](GLOSSARY.md) |
| 看视频总结、跳到具体片段 | [13 个数学视频](00-start/MATH.md) · [7 个神经网络视频和 2 个作者视频](VIDEOS.md) |
| 从论文图表定位到函数 | [论文导读及两篇扩展](PAPER.md) |
| 找直接抓取的作者原件、固定版本和许可 | [21 个仓库的源码索引](sources/README.md) · [346 个文件的清单](sources.lock.json) |
| 看真实数字、反例和适用范围 | [实测报告](RESULTS.md) · [小样与数据字典](evidence/README.md) |
| 换机器、改代码、准备性能报告 | [何时构建和验证](BUILD_AND_VERIFY.md) · [跨阶段测试](tests/test_lessons.py) |

**范围**：2021 年论文用频率特征编码位置，2022 年的扩展改用了多分辨率哈希网格。课程同时实现两种。阶段 9 用自写 CUDA 求交器和 `tiny-cuda-nn`。阶段 10 讲解 NVIDIA 的公开接口和着色器。随课性能数字来自教学实现；官方 RTXGI 样例和 SHaRC 的实测仍待完成。
