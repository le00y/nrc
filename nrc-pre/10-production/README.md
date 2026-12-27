# 10 · 对读 RTXGI、NRC 与 SHaRC

[上一课](../09-nrc-realtime/README.md) · 第 21–22 周 · [总目录](../README.md) · [一页报告模板](REPORT.md)

**这一课先做可验证的比较，再读生产代码。** 使用 [RTXGI 2.9.0](https://github.com/NVIDIA-RTX/RTXGI/tree/04372d7f91bb3a0444f9fd95d3f34381ea4e3b39) 对应的两个子模块：[NRC](https://github.com/NVIDIA-RTX/NRC/tree/7de30e4eb2a1a27118eb9a6acf5f715d757240c0) 和 [SHaRC](https://github.com/NVIDIA-RTX/SHARC/tree/4e21b585c33c83d723ca9a1e11bbb1090d145793)。当前工作区已抓取公开的头文件、着色器、指南和样例入口。新检出的仓库如果缺少这些文件，请先看[源码恢复说明](../sources/README.md)。

**验证范围**：已跑通本课的线性图像比较、阶段 9 原生结果比较和下述教学体素实验。未运行 NVIDIA 官方 Pathtracer 样例。SDK 的使用受[许可](https://github.com/NVIDIA-RTX/RTXGI/blob/04372d7f91bb3a0444f9fd95d3f34381ea4e3b39/License.md)约束，使用者须自行确认。以下官方配置来自公开文件，官方耗时和画质保留待测。

## 10.1 第一次比较：只需 Python 环境

> **构建与验证**：查看随课样例和比较已有图像无需构建。只有实际采集官方结果时才需要[构建 B4](../BUILD_AND_VERIFY.md#build)。导入任意外部图像和计时表前，按[采集检查 V7](../BUILD_AND_VERIFY.md#v7)统一比较条件。

```powershell
python -X utf8 lab.py 10
```

程序读取[样例清单](example.json)、[逐帧计时](example/frames.csv)和 8 张小型线性 EXR。它们来自本机运行 `python lab.py 9 --native --width 96 --height 96 --jit --reference 4096`。第 99 帧用旧灯位参考，第 100、159 帧用新灯位参考。无需 CUDA，也不用等候训练。打开 `out/10/example/report.md`，再看 `errors.csv` 与 `costs.csv`。

- 第 99 帧，完整路径和三角波缓存的相对均方误差（relMSE）约为 0.34308 和 0.18466。把参考图本身交给同一个指标应得到 0。
- `bias` 为待测图减参考图的平均亮度差。正负抵消时，亮度偏差接近零，仍可能有噪点或错位。`mae` 为所有像素、所有 RGB 通道的平均绝对误差。
- 比较程序沿用[阶段 7](../07-offline-cache/README.md)定义的 relMSE。它拒绝缺通道、非有限数、窗口不匹配和自动缩放。图像内容是否已做曝光、伽马转换或去噪，仍须由采集者检查。

做过阶段 9 后可将几组原生结果并排。至少给一组，每组都要有同样的参考采样数和灯光时间线。下例只比较两种位置编码。

```powershell
python lab.py 10 --runs out/09/1920x1080-triangle-jit out/09/1920x1080-hash-jit
```

固定种子时，独立完整追踪的参考图应逐像素相同。若不相同，检查相机、版本和灯位。`--runs` 用第一组的完整路径基线。比较实际捕获的 SDK 图像时使用第 10.5 节的 `--manifest`。

### 补充实验：去掉网络，能留下多少效果？

```powershell
python lab.py 10 --voxel
python lab.py 10 --voxel --side 8
python lab.py 10 --voxel --side 64
python lab.py 10 --voxel --scene door
```

每个场景要先做阶段 6 和阶段 7 的默认哈希版本。打开 [voxel_baseline.py](voxel_baseline.py)。这一小实验有意用**稠密体素表**，让每个被合并的样本都容易追踪。

1. 使用同一批训练记录。将位置离散到三维格子，按法线主轴和符号分成六类。两面朝向相反的墙不会共用一个桶。这里只适用于本课的轴对齐场景。
2. 每个格子累加去掉反射率的 RGB 和计数，最后求平均。当前材质的每个颜色通道都有正反射率。若遇到零通道，程序停止，不能直接做除法。
3. 默认最细层每轴 32 格。依次缩到 16、8、4、2、1 格。查询优先选至少有 8 次观测的最细格，再乘回当前材质反射率。若连该法线方向都没有足够数据，就报告缺样本。
4. 让表和网络使用同一个一跳追踪器、16 组相同的独立种子和同一参考。轮换完整追踪、体素表与网络的计时顺序。比较 `out/10/voxel/场景/边长/summary.csv` 及两张 `*-primary.png`。计时不含离线建表与训练，不能代表在线更新开销。

这个表按位置和法线近似局部均值。它没有连续方向输入、哈希冲突处理、动态历史或反射锥判断。**它的数字只能标为教学体素均值（Voxel Mean）**。真正的空间哈希辐亮度缓存（Spatially Hashed Radiance Cache，SHaRC）要按后面步骤单独测量。

## 10.2 查证每个设置来自哪里

先读 [NrcGuide.md](../sources/RTXGI/Docs/NrcGuide.md) 的算法概览、配置、查询与训练、调试。继而对照 [NrcCommon.h](../sources/NRC/Include/NrcCommon.h) 中 `ContextSettings` 和 `FrameSettings` 的初值。最后读 [UI.h](../sources/RTXGI/Samples/Pathtracer/UI.h) 与 [Pathtracer.cpp](../sources/RTXGI/Samples/Pathtracer/Pathtracer.cpp) 对这些值的覆盖。只读第一份文件会误判样例的实际预算。

| 比较项 | 本课阶段 8 / 9 | SDK 接口与 Pathtracer 样例 |
|---|---|---|
| 输入 | 世界位置、出射方向、法线、粗糙度、漫反射和镜面反射率 | [`NrcSurfaceAttributes`](../sources/NRC/Include/NrcStructures.h) 提供相应属性和 `isDeltaLobe`；着色器先调用 `NrcEncodePosition`，打包法线和视向 |
| 位置编码 | 2021 的三角波，或 2022 的多分辨率哈希变体 | `sceneBoundsMin/Max` 与 `smallestResolvableFeatureSize` 参与配置。样例取 0.01 个场景单位。[变更记录](../sources/RTXGI/Changelog.md)涉及内部哈希网格；公开接口不能确定全部层数、表长、参数和核实现 |
| 缓存目标 | 乘回反射率，包含查询点直接反射 | `learnIrradiance`、`includeDirectLighting` 接口初值均为关；样例界面默认均开。开关会影响查询权重和下一事件估计（NEE）的位置 |
| 训练预算 | 阶段 8 上限四批，每批 16,384；阶段 9 重采样成固定四批 | 接口默认 4 批，每批 16K 条。样例实际设 `numTrainingIterations=1`，理想预算约 16K 条 |
| 路径比例 | 阶段 8 每块提升一条，阶段 9 另发 40,960 条；无偏路径概率均为 1/16 | `proportionUnbiased` 初值 0.0625。`proportionPrimarySegmentsToTrainOn` 初值 0.05，样例设 0.02。后者控制首段参与训练的比例，不能解读成训练像素占比 |
| 终止 | 论文的面积散布，阈值系数 0.01。训练后缀重新累计 | 两个半径阈值初值均为 0.1，样例都从界面取 0.01。着色器检查半径，且有跳过理想镜面和透射窗口的逻辑 |
| 长路径 | 阶段 8 按需重放；阶段 9 八槽后折叠贡献 | `maxPathVertices` 默认 8。更新着色器受容量上限约束。被标成无偏的路径可跳过散布终止，最终记录还受自训练设置控制 |
| 分辨率 | 阶段 8 共用画面前缀；阶段 9 显示与训练分开发射，训练条数固定 | 样例用 `ComputeIdealTrainingDimensions(frameDimensions, 0)` 估算分配尺寸，再按实际训练迭代数计算 `usedTrainingDimensions`。显示查询用实际渲染尺寸。指南示例 274 × 154 只说明一组资源估算 |
| 学习率 | 本课在线 Adam 用 0.003，EMA 衰减 0.99 | `FrameSettings.learningRate` 初值 0.01。不能从变量名推断库中每个优化细节 |

### 同样是 0.01，为什么终止位置可能不同？

打开 [Nrc.hlsli](../sources/NRC/Include/Nrc.hlsli) 的 `NrcUpdateOnHit` 和 `NrcEvaluateTerminationHeuristic`。单看非离散散射段，公开着色器先计算首段半径，再逐段增加半径：

$$
r_0=\frac{d_1}{\sqrt{\mu_1/(4\pi)}},\qquad
r\leftarrow r+\frac{d_i}{\sqrt{\mu_i p_i}},\qquad
r>h\,r_0 .
$$

其中 $r_0$ 是着色器保存的首段基准半径，$d_1$ 是相机距首交点的距离，$\mu_1$ 是首点视向与着色法线点积的绝对值，$\pi$ 是圆周率。$r$ 是当前累计半径，起始为零，$\leftarrow$ 表示更新。$d_i$ 是到第 $i$ 个命中点的段长，$\mu_i$ 是该点的到达余弦绝对值，$p_i$ 是上一点选方向的立体角密度，$h$ 是 SDK 的半径阈值。$\sqrt{\cdot}$ 表示正平方根。最后一项是比较条件。

阶段 8 的首段**面积**分母含有圆周率的四倍。这里的基准**半径**使用其倒数，随后比较线性半径。即使界面数字相同，两种规则也不等价。先取一条固定路径，把每段的距离、PDF、余弦代入两边，最后比较首次触发的顶点。

## 10.3 顺着一帧读公开调用

### NRC：先记录端点，再执行网络

1. [NrcIntegration.cpp](../sources/RTXGI/Samples/Shared/Nrc/NrcIntegration.cpp)：搜索 `VerifySignature`、`Initialize`、`GetBuffersAllocationInfo`、`GetBuffers`。确认加载的库、设备和资源由谁持有。Vulkan 还要在创建设备时声明所需扩展和特性。接口分别见 [D3D12](../sources/NRC/Include/NrcD3d12.h) 和 [Vulkan](../sources/NRC/Include/NrcVk.h)。
2. [Pathtracer.cpp](../sources/RTXGI/Samples/Pathtracer/Pathtracer.cpp) 约第 718–775 行：场景边界、分辨率等上下文设置改变时才 `Configure` 并重建绑定。每帧 `BeginFrame`，再 `PopulateShaderConstants`。分配的训练范围应覆盖实际写入范围。
3. [Pathtracer.hlsl](../sources/RTXGI/Samples/Pathtracer/Shaders/Pathtracer.hlsl)：从 `NrcCreateContext` 开始。每个样本创建 `NrcCreatePathState`，写样本号。命中后组装表面属性并调用 `NrcUpdateOnHit`。若返回 `TerminateImmediately` 就停止；若返回 `TerminateAfterDirectLighting`，先完成当前点的直接光。重复执行两者会多算光。
4. 继续采样时检查 `NrcCanUseRussianRoulette`，用 `NrcSetBrdfPdf` 写本次选方向的密度。未命中调用 `NrcUpdateOnMiss`。退出循环后 `NrcWriteFinalPathInfo` 收尾。查 [Nrc.hlsli](../sources/NRC/Include/Nrc.hlsli) 对 `throughput`、`radiance` 和路径标志的修改。不要额外乘一次相机吞吐量。
5. 指南概览按低分辨率更新、全分辨率查询讲解。**锁定样例实际先发 `NrcQueryPathtracingPass`，再发 `NrcUpdatePathtracingPass`**。两次光线生成之间没有数据依赖。它们完成后，`NrcQueryPropagateTrain` 调用 `QueryAndTrain`，`NrcResolve` 合成，最后 `EndFrame`。第一个标记的范围还包含嵌套的更新标记，分析时间线时避免重复相加。

先用 `DirectCacheView` 检查首点预测，再查看 `PrimaryVertexTrainingRadiance` 和 `QueryIndex`。冻结训练可区分输入变化与权重变化；降低 `selfTrainingAttenuation` 可排查自举导致的持续变亮。完整诊断模式见指南的 *Debugging*。网络与内部合成内核随动态链接库（DLL）分发，用户能直接检查的是接口、资源、路径状态和调用时序。

### SHaRC：直接维护空间中的统计量

读 [SharcGuide.md](../sources/RTXGI/Docs/SharcGuide.md)、[HashGridCommon.h](../sources/SHARC/include/HashGridCommon.h)、[SharcCommon.h](../sources/SHARC/include/SharcCommon.h)。

| 步骤 | 函数或标记 | 检查点 |
|---|---|---|
| 更新 | `SharcUpdate`、`SharcInit`、`SharcUpdateHit`、`SharcUpdateMiss` | 以世界位置、法线等建立键。沿路径传播贡献，写哈希项和累积缓冲。样例默认每轴缩小 5 倍 |
| 合并 | `SharcResolve`、[SharcResolve.hlsl](../sources/RTXGI/Samples/Pathtracer/Shaders/SharcResolve.hlsl) | 将本帧样本与历史值合并，处理过期记录。样例界面默认累积 20 帧、过期 60 帧。检查离群亮点过滤是否开启 |
| 查询 | `SharcQuery`、`SharcGetCachedRadiance` | 样例先检查段长是否大于体素对角线，以及按上一点粗糙度估算的足迹是否大于体素尺寸。查询有效才终止，否则继续追踪 |

哈希网格神经编码存一组**需要学习的特征**，最终颜色还要经过网络。SHaRC 存**可以直接重建光照的统计量**，无需反向传播。SHaRC 还支持可选的方向编码、材质分解和快速响应模式。比较时记录实际启用的宏、体素尺度、历史长度和占用率，不能仅凭“都在用哈希表”判断两者的行为。

## 10.4 官方构建和同场景采集步骤

下列命令来自[上游快速开始](../sources/RTXGI/Docs/QuickStart.md)、[构建配置](../sources/RTXGI/CMakeLists.txt)和样例参数解析，**本机未执行官方构建**。先自行阅读 SDK、字体、素材和依赖许可。上游[环境说明](../sources/RTXGI/Readme.md)列出 Visual Studio 2022、CMake 4.5.0、Git LFS、Vulkan SDK 1.4.363.1、Windows SDK 10.0.20348.0 或更新版本。顶层构建脚本的最低 CMake 版本为 3.19；这不足以保证所有依赖都支持旧版本。本机 CMake 为 4.3.4。

在确认有权使用后，准备完整克隆与大文件存储（Git Large File Storage，Git LFS）素材。先检出主项目版本，再初始化对应子模块。

```powershell
git lfs version
git clone --no-checkout https://github.com/NVIDIA-RTX/RTXGI.git build/RTXGI
git -C build/RTXGI checkout --detach 04372d7f91bb3a0444f9fd95d3f34381ea4e3b39
git -C build/RTXGI submodule update --init --recursive
git -C build/RTXGI submodule foreach --recursive "git lfs pull"
git -C build/RTXGI submodule status --recursive
cmake -S build/RTXGI -B build/RTXGI/build -G "Visual Studio 17 2022" -A x64
cmake --build build/RTXGI/build --config Release --target Pathtracer --parallel 3
```

配置过程还会下载依赖。保留 SDK 的 DLL 签名检查。若样例缺少 NRC 按钮，先核对目标平台、`ENABLE_NRC`、库文件和设备支持。程序位于 `build/RTXGI/Bin/架构目录/`。以下为三次独立启动，各次测量结束后先退出应用。需要 Vulkan 时三组都加 `-vk`。

```powershell
$pt = (Get-ChildItem build/RTXGI/Bin -Recurse -Filter Pathtracer.exe | Select-Object -First 1).FullName
$common = @('-scene','bistro','-camera','0','-noaccumulation','-noautoexposure','-width','1920','-height','1080')
& $pt @common
& $pt @common -nrc
& $pt @common -sharc
```

**采集协议**：

1. 在三个进程分别确认界面技术选择为关闭、NRC、SHaRC。固定同一相机位姿和灯位。关闭抖动（jitter）、升频、去噪、自动曝光和跨帧图像累积。固定每像素采样数、反射上限、直接光策略、Shader Execution Reordering（SER）开关。记录实际内部渲染分辨率。
2. 先在缓存关闭、静态相机下用独立随机种子计算高采样参考。保存色调映射前的浮点值。可对同一灯位的多个独立单帧在线性空间取平均。移灯实验要各存一张参考。检查两份独立半样本参考是否接近。
3. 从相同初始条件重新开始，每种方法先预热 100 帧，再至少采集 100 帧。每行计时都用相同的 GPU 时间戳边界。记录整帧，并额外分析 `ReferencePathTracer`、`NrcQueryPropagateTrain`、`NrcResolve` 和三个 SHaRC 标记。库把网络推理、传播和训练合在一个调用时，不能虚构拆分值。
4. 采集**未经色调映射的** `m_renderTargets->outPathTracer`，NRC 路径须等 `Resolve` 完成。若工具没有 EXR 导出功能，先把这张浮点纹理回读到暂存资源并按真实行跨度拷贝 RGB，再参照[本课的 EXR 写法](../06-tracer/roomtrace.py)保存。回读放在计时外。样例启动参数本身不导出 EXR 或时间表。普通窗口截图已丢失 HDR 信息。
5. 在同一构图检查阴影、反射、薄墙、过期历史。最好保留多组静止帧，再用脚本在同一帧改变灯光，逐帧看恢复过程。相同采样数和相近耗时是两项独立实验；后者可另加一档完整路径采样数，保留其实际时间。

## 10.5 把捕获交给比较程序

将 [capture.template.json](capture.template.json) 复制到捕获目录，按实际信息填值。`frames` 的每一项包含唯一非负帧号、对应参考图和所有方法的图。`methods` 中每个方法指向自己的计时 CSV，路径相对清单文件。CSV 首行列名默认为 `total_ms`，下面每行一个有限的正毫秒值。若文件已经剔除预热，将 `warmup` 设为 0。确认 EXR 是同一单位和颜色空间的线性 RGB 后，才把 `linear_rgb` 改为 `true`。

```powershell
python lab.py 10 --manifest out/captures/bistro.json --output out/10/bistro
```

检查 [compare_runs.py](compare_runs.py) 生成的两张表，按[一页报告模板](REPORT.md)写结论。没有实测的办法，写“待测”和缺少的证据。不能把本课 Cornell 的帧时间与 NVIDIA Bistro 样例的帧时间直接排成高低。

## 选读：把网络放进着色器

从 [RTX Neural Shaders（RTXNS）推理示例](../sources/RTXNS/samples/SimpleInferencing/SimpleInferencing.slang) 看 Slang 协作向量（Cooperative Vectors，`CoopVec`）怎样表示一个线程的特征。再对照[训练着色器](../sources/RTXNS/samples/SimpleTraining/SimpleTraining_Training.slang)和[优化器](../sources/RTXNS/samples/SimpleTraining/SimpleTraining_Optimizer.slang)：前者显式保存激活、计算梯度，后者在 `adam_cs` 中读写一阶矩和二阶矩。这里的关键问题是能否在原渲染管线内执行网络，减少中间缓冲和跨接口调度。具体支持情况取决于设备、驱动、编译器与图形 API。

**过关**：能独立说明什么由应用写入、什么由库推断、哪些设置来自样例；能指出两种缓存的不同失效方式；能拿原始 EXR 和计时重算一页报告。下一步可读[论文导读末尾的无偏扩展](../PAPER.md)。
