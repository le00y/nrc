# 6 · 从一条光路生成多条训练记录

[上一课](../05-noisy-online/README.md) · 第 10–11 周 · [课程入口](../README.md) · [下一课](../07-offline-cache/README.md)

先回答一个容易出错的问题：**如果相机到墙的权重是 0.2，墙本身朝相机的辐亮度是 3，给墙的训练标签填多少？** 填 3。乘了前面权重的 0.6 是该项对像素的贡献。下次相机经过另一种材质看同一点，前面的权重可能完全不同。

## 6.1 运行与读代码

> **构建与验证**：首次追踪或改动设备代码后，Warp 自动编译（[B1](../BUILD_AND_VERIFY.md#build)）。改动求交、采样或光照记账后，先用[小图检查 V3](../BUILD_AND_VERIFY.md#v3)核对路径回推，再生成数百万条记录。

```powershell
python lab.py 6
python lab.py 6 --scene door
python lab.py 6 --scene split
```

每行独立运行。默认图像为 96 乘 96，固定像素中心。每像素用 64 条路径生成标签，另用 4096 条路径生成参考。`spp` 是每像素采样数（samples per pixel）。先快速读一个小例子可以用 `python lab.py 6 --cpu --size 24 --spp 4 --reference 32`。小例子会覆盖同一场景的输出，正式对比前重跑默认命令。

| 文件 | 先找什么 | 要验证的事实 |
|---|---|---|
| [scene.py](scene.py) | `quad`、`box`、`make_room` | 每个四边形有两个三角形，材质索引按三角形排列。坐标单位约定为米，Y 轴向上 |
| [transport.py](transport.py) | `walk` 中的 `hit`、`direct`、`weight`、`beta` | 一次最近交点查询，接一次灯采样，再决定是否去下一点 |
| [roomtrace.py](roomtrace.py) | `Room.trace`、`targets`、`explain`、`record` | 前向记录，反向回推，逐路径断言，最后才把有效数据压紧 |
| [Warp 光线示例](../sources/warp/warp/examples/core/example_raycast.py) | `wp.Mesh`、`wp.mesh_query_ray` | 网格对象必须在内核执行期间存活；命中返回 `face` 和距离 `t` |
| [Warp 与 PyTorch](../sources/warp/warp/_src/torch.py) | `from_torch`、`stream_from_torch` | 同一设备上共享张量存储。共用 CUDA 流（stream）使写后读按顺序执行 |

三个场景都由脚本构造。相机横移 3 毫米，避免一整排像素中心恰好落在墙的共边上。场景正面敞开，环境为黑色。

| 场景 | 装置 | 先预测结果 |
|---|---|---|
| `cornell` | 仿康奈尔箱（Cornell box）。左墙红、右墙绿，右侧高箱有光泽 | 白墙上能看到其他表面反射的颜色。光泽箱对视角更敏感 |
| `door` | 隔墙位于深度零处。灯在门后，墙正面背向灯 | 门前仍有光。部分路径经过门洞反射回来。把这里全部压黑会丢掉有效能量 |
| `split` | 沿房间中线放一堵无门的墙。灯完全在一侧，摄像机能看见两侧 | 没放灯的半间房没有任何供光路径，必须全黑。移灯后暗室换边 |

`split` 是额外的漏光检查。最初用单层三角形隔墙紧贴房间边缘，完整追踪图就出现过亮点。现在用 2 厘米厚的盒子，向地板、顶棚和后墙各嵌入 1 毫米。先让参考图通过几何检查，再讨论缓存的空间误差。普通场景无法只靠“很暗”来断言某点的真值一定为零。

## 6.2 网络到底近似哪一项

辐射通量（radiant flux）是单位时间传递的能量。辐照度（irradiance）描述单位面积接收的通量。辐亮度（radiance）还区分方向，并按垂直于光线的投影面积计量。

$$
L=\frac{\mathrm d^2\Phi}{|\mathbf n\cdot\omega|\,\mathrm dA\,\mathrm d\omega}.
$$

其中 $L$ 是辐亮度，单位为 $\mathrm{W}/(\mathrm{m}^2\,\mathrm{sr})$；$\mathrm W$ 是瓦，$\mathrm m$ 是米，$\mathrm{sr}$ 是球面度。$\Phi$ 是通量，$\mathrm d^2\Phi$ 是小面积和小方向范围内的通量。$\mathbf n$ 是表面单位法线，$\omega$ 是单位方向，$\cdot$ 表示点积，竖线表示绝对值。$\mathrm dA$ 是微小面积，$\mathrm d\omega$ 是微小立体角。投影因子就是余弦的绝对值。教学场景用相对线性 RGB 表示这类量，没有做绝对光度标定。

$$
L_o(\mathbf x,\omega_o)=L_e(\mathbf x,\omega_o)+L_s(\mathbf x,\omega_o),\qquad
L_s=\int_{\Omega^+} f_r(\mathbf x,\omega_i,\omega_o)
       L_i(\mathbf x,\omega_i)\,(\mathbf n\cdot\omega_i)\,\mathrm d\omega_i.
$$

其中 $\mathbf x$ 是表面位置，$\omega_o$ 是从当前点指向上一个顶点的出射方向，$\omega_i$ 是从当前点指向来光来源的方向。$L_o$ 是总出射辐亮度，$L_e$ 是自发光，$L_s$ 是散射辐亮度，$L_i$ 是入射辐亮度。$\Omega^+$ 表示法线一侧的半球，$\int$ 表示将其上各小块贡献相加。$f_r$ 是双向反射分布函数（Bidirectional Reflectance Distribution Function，BRDF），单位为每球面度。这里只考虑反射；同时处理透射时常用更一般的双向散射分布函数（BSDF）。

论文训练的是 **$L_s$**。本场景把灯和非发光材质分开。非发光面没有自发光，因此训练标签包括该面的直接反射和间接反射。光线看到灯时按下文的采样策略处理。注意 `wo = -rd`：相机发出的射线朝向表面，而出射方向朝回看。

## 6.3 为什么路径里总要除以概率密度

$$
I=\int_\Omega g(u)\,\mathrm du,\qquad
\widehat I=\frac1N\sum_{j=1}^N\frac{g(U_j)}{p(U_j)},\qquad U_j\sim p.
$$

其中 $I$ 是想求的积分，$\Omega$ 是积分区域，$u$ 是积分变量，$g$ 是被积函数。$\widehat I$ 是蒙特卡洛（Monte Carlo）估计，$N$ 是样本数，$j$ 是样本序号，$U_j$ 是按概率密度函数（Probability Density Function，PDF）$p$ 采得的样本；$\sim$ 表示“按此分布采样”。求和符号 $\sum$ 把样本贡献相加。凡是有非零贡献的位置，采样策略都必须能覆盖。

直觉：若某片方向被抽中的机会变大，就要降低它每次出现的权重。取期望时，采样密度和分母抵消。连续 PDF 是单位面积或单位立体角上的密度，数值可以大于 1。同一个方向的面积密度与立体角密度必须先换到同一个测度才能比较。

对朗伯反射（Lambertian reflection），选余弦加权半球采样：

$$
f_r=\frac{\rho_d}{\pi},\qquad p_\omega=\frac{c_i}{\pi},\qquad
w=\frac{f_r\,c_i}{p_\omega}=\rho_d .
$$

其中 $\rho_d$ 是三通道漫反射率，$\pi$ 是圆周率，$c_i$ 是入射方向与法线的正余弦，$p_\omega$ 是按立体角计的采样密度。$w$ 是本次散射的无量纲 RGB 权重。这个等式适用于半球内且未做轮盘赌补偿的样本。**检查点**：纯漫反射第一跳的 `weight` 应等于 `kd`，不应多一个余弦或圆周率。

### 光泽反射：把采样函数和求值函数对上

`sample_direction` 在局部坐标系中采样。漫反射采下一条方向，光泽分支采微表面半向量（half vector）再反射。`bsdf` 总是计算完整材质及完整混合密度。光泽箱使用各向同性 GGX（Trowbridge–Reitz）分布和史密斯（Smith）遮蔽近似。

$$
\mathbf h=\frac{\omega_o+\omega_i}{\|\omega_o+\omega_i\|},\qquad
a=r^2,\qquad D(\mathbf h)=
\frac{a^2}{\pi[1+(a^2-1)c_h^2]^2}.
$$

其中 $\mathbf h$ 是可产生这次反射的单位微表面法线，$\|\cdot\|$ 是向量长度，$r$ 是粗糙度，$a$ 是本例使用的 GGX 宽度，$D$ 是微表面法线分布函数，$c_h$ 是法线和半向量的正余弦。代码中的 `distribution` 先计算宽度的平方。粗糙度 0.4 先变成宽度 0.16，随后才得到 0.0256。

$$
G_1(c)=\frac{2c}{c+\sqrt{a^2+(1-a^2)c^2}},\qquad
F=F_0+(1-F_0)(1-c_{oh})^5,\qquad
f_r=\frac{\rho_d}{\pi}+\frac{D\,G_1(c_i)G_1(c_o)\,F}{4c_ic_o}.
$$

其中 $G_1$ 是单方向的可见比例近似，$c$ 是传入该函数的正余弦，$\sqrt{\cdot}$ 是平方根。$c_o$ 是出射方向与法线的正余弦，$c_{oh}$ 是出射方向与半向量的正点积，$F_0$ 是正入射镜面反射率，$F$ 是施利克（Schlick）菲涅耳近似。最后一式是本课的简化相加材质。它没有完整的多次微表面散射补偿。纯漫反射面直接跳过整个镜面分支。

$$
p_{\rm mix}=\tfrac12\frac{c_i}{\pi}+\tfrac12\frac{D(\mathbf h)c_h}{4c_{oh}}.
$$

其中 $p_{\rm mix}$ 是光泽箱选中该方向的总密度。每种分支各选一半。分母里的 $4c_{oh}$ 来自把半向量密度换成反射方向密度。两个分支都能生成这个方向，所以即使抽到漫反射分支也要用总密度。采到背面方向时本次继续项为零，代码结束路径。这里采普通法线分布；换成可见法线采样（VNDF）时须一起改 PDF。

## 6.4 直接光、轮盘赌和不重复计光

在每个非发光交点，额外向灯选一个点并发出阴影射线。这是下一事件估计（Next-Event Estimation，NEE）。灯为水平矩形，面积均匀采样。

$$
d=V\, L_{\rm lamp}\,f_r\,\frac{A\,c_i c_l}{s^2}.
$$

其中 $d$ 是该顶点的一次直接光估计；$V$ 是可见性，无遮挡为 1，有遮挡为 0；$L_{\rm lamp}$ 是灯的发射辐亮度；$A$ 是灯的面积，这里为 0.288 平方米；$c_l$ 是灯法线与灯指向表面方向的正余弦；$s$ 是到采样点的距离。面积均匀采样时密度为 $1/A$，转换到立体角带来 $c_l/s^2$。`sample_lamp` 用偏移后的起点测试遮挡，光度计算仍使用原交点。

- 相机直接看到灯：写灯的发光值。此处没有要学习的散射顶点。
- 表面已采过灯，随后 BSDF 射线又打到同一盏灯：本例的直接光完全由 NEE 估计，延长路径不再加一份发光。没采中或被挡时也执行这条规则。
- 若以后加入理想镜面、环境发光或多重重要性采样（Multiple Importance Sampling，MIS），必须重新划分贡献。理想镜面的唯一方向一般无法用普通面光源采样覆盖。对照 [PBRT `PathIntegrator::Li` 和 `SampleLd`](../sources/pbrt-v4/src/pbrt/cpu/integrators.cpp) 的发光命中和权重。

从第三个散射点开始，本例用俄罗斯轮盘赌（Russian roulette）节省长路径工作：

$$
w_j=\frac{f_{r,j}\,c_{i,j}}{p_{\omega,j}\,q_j},\qquad
\beta_0=\mathbf 1,\qquad \beta_{j+1}=\beta_j\odot w_j .
$$

这里下标 $j$ 改为从 0 开始的散射顶点编号。$q_j$ 是进入下一段的生存概率，前两点取 1，之后取 0.72。上式的权重只用于存活样本；终止时没有下一段。$\beta_j$ 是从相机到达该点前积累的吞吐量（throughput），$\mathbf 1$ 是三个通道都为 1 的向量，$\odot$ 是逐通道乘法。存活比例与放大的权重在期望上抵消。当前点的直接光在轮盘赌前已经计算，不能再除以生存概率。

## 6.5 一条路径的两种计算顺序

$$
Y_m=d_m,\qquad Y_j=d_j+w_j\odot Y_{j+1},\qquad
C=\sum_{j=0}^{m}\beta_j\odot d_j=Y_0 .
$$

其中 $m$ 是这条路径最后一个散射点的下标，$Y_j$ 是给第 $j$ 个散射点的训练目标，$C$ 是这一条相机样本对像素的贡献。这里假设路径有散射点，且终端为黑色环境、已用 NEE 处理过的灯、无效方向或轮盘赌终止。**有缓存自举端点时，最后一项要换成阶段 8 的边界值。**

手算一遍：三个顶点直接光依次为 0.25、0.4、2，前两段权重为 0.5、0.8。回推得到 2、2、1.25。正向则累加 0.25、0.2、0.8。相机结果相同，三个顶点标签分别为 1.25、2、2。把同一个相机结果写到所有顶点会混进前面墙的颜色。

| `rows` 最后一轴，右端不含 | 存储内容 | 用途 |
|---|---|---|
| `0:3` | 归一化位置 | 世界坐标从负 1 到正 1，平移缩放到 0 至 1 |
| `3:6`、`6:9` | 指向前一点的单位向量、朝向该半球的单位法线 | 到阶段 4 的 `angles` 才转为球面坐标 |
| `9`、`10:13`、`13:16` | 粗糙度、漫反射率、正入射镜面反射率 | 至此共 16 个输入标量 |
| `16:19`、`19:22` | 当前点直接光、通往下一点的局部权重 | 回推目标。不要当成网络输入 |
| `22`、`23` | 到达本点的距离、上一点选方向的 PDF | 用于复核路径散布。首点的 PDF 为占位值 |

运行后先打开 `out/06/cornell/example.csv`。行按从深到浅排列，红通道有 `direct_r`、`weight_r`、`target_r`。先遮住最后三列，从最末一跳逐行算，再和控制台对照。

这里有一条[本机采到的完整路径](../evidence/path.csv)。下表只显示红通道，保留六位小数。

| 顶点编号 | 直接光 | 本段权重 | 从下一点得到 | 本点目标 |
|---:|---:|---:|---:|---:|
| 4 | 0.010232 | 0.138889 | 0 | 0.010232 |
| 3 | 0.068456 | 1.000000 | 0.010232 | 0.078688 |
| 2 | 0 | 0.944444 | 0.078688 | 0.074317 |
| 1 | 0.011934 | 0.720000 | 0.074317 | 0.065442 |
| 0 | 0 | 0.680000 | 0.065442 | 0.044501 |

顶点 2 看不到这次采到的灯点。它仍得到红光，因为后面还有反射。它的权重 0.944444 约等于反射率 0.68 除以生存概率 0.72。最后一个顶点也有非零权重：它采出了方向，但射线后续没有可计入的散射贡献。若改为在顶点 1 查询，保留顶点 0 的权重 0.68，拿缓存预测替换表里的 0.065442。这个单次标签与大量样本的均值通常不同。

`rows` 前两轴依次是深度和路径编号。`Room.trace` 先预留 12 层，若最长路径更长，则原种子重放到足够容量。`targets` 从深到浅同时处理许多条路径；空槽都为零。`mask.nonzero()` 取出实际顶点。最终的 `records.pt` 保存 `x`、`y`、`path`、`bounce`、`reference` 和实验元数据。按 `path` 和 `bounce` 分组才能重建顺序。`reference.exr` 保留线性浮点值，程序重读并逐元素检查；`reference.png` 只供观察。

## 6.6 验收和上游对读

1. 每条有散射顶点的路径分别核对 `values[0]` 和 `paths.color`，不能只比较整张图均值。绝对和相对容差各取 $2\times10^{-5}$。这项检查可发现回推错位。若正反两处共用了同一错误 PDF，仍可能一起通过。
2. 比较两份独立的半采样参考图。若两份样本数相等且方差有限，两图差的 MSE 的期望约为合并参考相对真值 MSE 的四倍。查看差异大的像素；增加采样并检查亮斑和暗角。4096 spp 是预算，不能单独证明收敛。
3. 关闭缓存观察门前墙。门外仍可通过真实反射被照亮。判断漏光要看相对高采样参考的系统偏亮，不能把有颜色都当作漏光。[阶段 9](../09-nrc-realtime/README.md)还有独立解析求交实现，可交叉核对参考图。

**按疑问查书**：

- [PBRT 第 4 章：Radiometry, Spectra, and Color](https://pbr-book.org/4ed/Radiometry,_Spectra,_and_Color) → 光量的单位是什么？[第 2 章：Monte Carlo Integration](https://pbr-book.org/4ed/Monte_Carlo_Integration) → 为什么要除以密度？[第 13 章：A Better Path Tracer](https://pbr-book.org/4ed/Light_Transport_I_Surface_Reflection/A_Better_Path_Tracer) → 哪些路径贡献由哪种策略估计？
- [微表面理论](https://pbr-book.org/4ed/Reflection_Models/Roughness_Using_Microfacet_Theory) → 对照 [PBRT 的分布和遮蔽](../sources/pbrt-v4/src/pbrt/util/scattering.h)、[材质](../sources/pbrt-v4/src/pbrt/bxdfs.h)、[采样函数](../sources/pbrt-v4/src/pbrt/util/sampling.h)和[面积光](../sources/pbrt-v4/src/pbrt/lights.cpp)。书的粗糙度映射和可见法线采样与本例不同。
- 想复习递归写法时看 [Ray Tracing in One Weekend](https://raytracing.github.io/) 的[第一册](../sources/raytracing.github.io/src/InOneWeekend/camera.h)和[第三册](../sources/raytracing.github.io/src/TheRestOfYourLife/camera.h) `ray_color`。第三册把光源与材质采样混成一个 PDF，本例各采一次并分开记账。两册对应的 `main.cc` 均可独立编译，见[源码索引](../sources/README.md)。
- 原计划还列了卡内基梅隆大学（Carnegie Mellon University，CMU）15-468 的课件。核对时多个公开入口不可用。可从达特茅斯学院（Dartmouth College）[CS 87/287 课程表](https://cs87-dartmouth.github.io/Fall2025/schedule.html)查找采样、材质和光源的课件，对照上述 PBRT 小节。本课的推导与实验不依赖这两门课的访问权限。
