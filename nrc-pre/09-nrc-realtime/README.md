# 9 · 将缓存搬进 C++ 和 CUDA

[上一课](../08-nrc-online/README.md) · 第 17–20 周 · [总目录](../README.md) · [下一课](../10-production/README.md)

本课要回答两个可分别测量的问题：**网络一帧花多少时间？加上网络以后，渲染一帧要多久？** 先看[实测表](../RESULTS.md)，再看下面两条执行路径。只读论文算法时，可先跳过编译，顺着第 9.3 节读一条路径。

| 入口 | 数据从哪里来 | 每帧做什么 | 可以回答的问题 |
|---|---|---|---|
| `python lab.py 9` → [cache_bench.cu](cache_bench.cu) | 阶段 6 的固定顶点记录 | 重放 2,073,600 个输入、更新四批。没有求交，直接预测辐亮度 | 编码和网络本身在这个批量下有多快？ |
| `python lab.py 9 --native` → [render.cu](render.cu) | 本帧新追的光路 | 追踪、推理、回推标签、训练、合成。移动光源，单独跑完整追踪基线 | 换成真实输入和反射率分解后，还能达到目标吗？ |

原生程序离屏渲染，输出线性 OpenEXR、预览和计时。场景为程序构建的康奈尔箱（Cornell box），仅有矩形和轴对齐盒。无需安装 OptiX。没有窗口、显示提交、帧间抗锯齿、去噪和通用模型加载。帧耗时只覆盖下文列出的 GPU 工作。

## 9.1 先准备依赖，再编译

> **构建与验证**：只准备重放数据时无需构建。首次运行原生程序或改过 CUDA 源码、头文件和工具链后，做[构建 B3](../BUILD_AND_VERIFY.md#build)和[小图检查 V5](../BUILD_AND_VERIFY.md#v5)。需要报告速度时再做[正式计时 V6](../BUILD_AND_VERIFY.md#v6)。

以下命令从 `nrc-pre` 运行。先完成[阶段 0](../00-start/README.md)的 Python 环境。已有 `build/tiny-cuda-nn` 时先验证版本，避免覆盖本地修改。`sources/tiny-cuda-nn` 是小份可对读源码；构建还需要 CUTLASS、fmt 和 CMakeRC 子模块。

```powershell
git clone --no-checkout https://github.com/NVlabs/tiny-cuda-nn.git build/tiny-cuda-nn
git -C build/tiny-cuda-nn checkout --detach 3daa6e5b8b8e0fa17971a1a20acfbb3754494b38
git -C build/tiny-cuda-nn submodule update --init --recursive
git -C build/tiny-cuda-nn rev-parse HEAD
git -C build/tiny-cuda-nn submodule status --recursive
python -c "import torch; print(torch.cuda.get_device_capability())"
```

用实际输出选择计算能力（compute capability）。例如输出 `(8, 9)`，就填 `89`。下例第一组适合装有 Visual Studio 2022 且主机编译器受 CUDA 支持的环境。第二组是本机的实测配置。**二选一**。生成器或编译器不同，要换全新的构建目录，再用 `--exe` 指向对应的程序。

```powershell
cmake -S 09-nrc-realtime -B build/nrc-native -G "Visual Studio 17 2022" -A x64 -DTCNN_CUDA_ARCHITECTURES=89
```

```powershell
cmake -S 09-nrc-realtime -B build/nrc-native -G "Visual Studio 18 2026" -T "version=14.50.35717" -A x64 -DTCNN_CUDA_ARCHITECTURES=89
```

```powershell
cmake --build build/nrc-native --config Release --target room_render cache_bench mlp_learning_an_image --parallel 3
python lab.py 9 --native --width 96 --height 96 --jit --reference 4096
```

最后一行不需要阶段 6 的数据。若已做过阶段 6，且尺寸相同，程序会附加两套独立渲染器参考图的 MSE。先跑这个小场景，再跑 1080p。路径追踪代码只支持宽度不小于高度的画幅。使用单配置生成器的系统要在配置时加 `-DCMAKE_BUILD_TYPE=Release`，可用 `--exe` 指定产物路径。

**常见编译问题**：

- 本机 CUDA Toolkit 13.3 配合默认 MSVC 14.52 时，`cudafe++` 返回 `0xC0000005`。选择已安装的 MSVC 14.50.35717 后通过。此处记录一次观察，其他驱动和工具链应先检查自己的构建日志。
- [CMakeLists.txt](CMakeLists.txt) 开启运行时编译（Runtime Compilation，RTC）、传入 CUDA 主机端 `/utf-8`，并显式列出 Visual Studio 对 `.cuh` 的依赖。若只改了相机或材质，确认控制台有 `Compiling CUDA source file ...render.cu`，否则使用 `--clean-first` 重编后重新核对小图。
- `FullyFusedMLP` 依赖受支持的半精度设备与足够的共享内存。`network.cuh` 在编译时检查每个网络分量占 2 字节。遇到共享内存不足，先看 [tiny-cuda-nn 说明](../sources/tiny-cuda-nn/README.md)。改变网络实现或宽度后另记参数。
- `--jit` 需要库和设备支持。上游库可能在编译出错后自动回退。本实验会检查该状态并报错。可省去 `--jit` 单独测普通模式。普通模式仍使用全融合多层感知机。

### 可选：给阶段 4 装 `tinycudann` 绑定

原生 C++ 程序无需 Python 绑定。绑定构建要先安装与显卡匹配的 PyTorch。使用 x64 的 Visual Studio Developer PowerShell，并激活阶段 0 的环境。对本机组合，先选相同的主机工具集。若当前已是正确的开发终端，跳过第一个代码块。

```powershell
$vs = 'C:\Program Files\Microsoft Visual Studio\18\Professional'
Import-Module "$vs\Common7\Tools\Microsoft.VisualStudio.DevShell.dll"
Enter-VsDevShell -VsInstallPath $vs -SkipAutomaticLocation -DevCmdArguments '-arch=x64 -host_arch=x64 -vcvars_ver=14.50'
```

上游 [setup.py](../sources/tiny-cuda-nn/bindings/torch/setup.py) 对 Windows 主机源文件使用和 CUDA 源文件相同的 C++ 标准。本机 PyTorch 头文件需要 C++20。遇到该错误时，只在 `build/tiny-cuda-nn/bindings/torch/setup.py` 的 Windows 分支将 `base_cflags` 设为 `["/std:c++20", "/utf-8"]`，保留 `.cu` 的 C++17。`sources/` 中的原件不改。可以用 `git -C build/tiny-cuda-nn diff -- bindings/torch/setup.py` 核对唯一改动。

```powershell
uv pip install --python .venv/Scripts/python.exe "setuptools>=77.0.3,<81" wheel ninja commentjson imageio
$env:TCNN_CUDA_ARCHITECTURES = '89'
$env:MAX_JOBS = '3'
$env:DISTUTILS_USE_SDK = '1'
$env:_CL_ = '/bigobj /utf-8'
$env:VSLANG = '1033'
uv pip install --python .venv/Scripts/python.exe --no-build-isolation build/tiny-cuda-nn/bindings/torch
python -c "import torch, tinycudann as t; print(t.supports_jit_fusion())"
python lab.py 4 --size 1024 --steps 1200 --batch 16384 --tcnn
```

**先直接跑上游样例**。用完整克隆里的图片和配置。C++ 和 Python 入口默认都训练一千万步，下面显式指定 100 步做连通性检查。它们在当前目录生成文件，因此单独建输出目录。

```powershell
New-Item -ItemType Directory -Force out/09/sample | Out-Null
Push-Location out/09/sample
$src = '../../../build/tiny-cuda-nn'
& ../../../build/nrc-native/mlp_learning_an_image.exe "$src/data/images/albert.jpg" "$src/data/config_hash.json" 100 native.jpg
python -X utf8 "$src/samples/mlp_learning_an_image_pytorch.py" "$src/data/images/albert.jpg" "$src/data/config_hash.json" 100 torch.jpg
Pop-Location
```

源码对照：[原版 C++ 样例](../sources/tiny-cuda-nn/samples/mlp_learning_an_image.cu) 的 `GPUMatrix` 和 `training_step` → [Python 样例](../sources/tiny-cuda-nn/samples/mlp_learning_an_image_pytorch.py) 的 `Image.forward` 和 `NetworkWithInputEncoding` → [阶段 4](../04-encodings/compare.py) 的 `cuda_model`。原版对连续坐标做纹理插值，本课在固定像素中心测重建误差。100 步样例的照片不能直接和阶段 4 的合成图比 PSNR。Windows 终端重定向输出时，`-X utf8` 可避免样例打印微秒符号触发 GBK 编码错误。

## 9.2 一条记录怎样进入网络

从 [benchmark.py 的 `prepare`](benchmark.py) 和 [room.cuh 的 `pack`](room.cuh) 两边一起读：

1. 取归一化位置 3 个数。出射方向和法线各用方位角、极角两个数，粗糙度压缩为 1 个数。最后加漫反射和镜面反射各 3 个数，共 **14 个单精度分量，56 字节**。相机权重单独存放。
2. `GPUMatrix<float>` 的默认布局是列主序（column-major）。矩阵有 14 行，每列是一条记录。Python 中一条记录占连续的一行，两者的**实际字节顺序一致**。`reinterpret_cast` 只改变视图。`float3` 换成额外对齐的结构会改变跨度，静态断言会拒绝它。
3. [network.cuh 的 `make_model`](network.cuh) 用 `Composite` 按顺序应用 `TriangleWave` 或 `HashGrid`、`OneBlob`、`Identity`。位置用 12 个频带，或 16 级每级两个特征的哈希网格。后者每级最多 8192 个槽，基准分辨率 4，最高名义分辨率 128。其余属性编码后共 26 维。
4. 语义输入是 62 或 58 维。库按后续网络要求补齐；看 [composite.h](../sources/tiny-cuda-nn/include/tiny-cuda-nn/encodings/composite.h) 的 `set_padded_output_width` 和 [identity.h](../sources/tiny-cuda-nn/include/tiny-cuda-nn/encodings/identity.h) 对填充通道写 1 的分支。阶段 7 对哈希变体直接使用 58 维，且只环绕方位角。库的 [oneblob.h](../sources/tiny-cuda-nn/include/tiny-cuda-nn/encodings/oneblob.h) 有不同边界路径。两套模型要各自训练。
5. 另一个对齐要求作用在**样本数**。此版本 `BATCH_SIZE_GRANULARITY` 为 256。`render.cu` 将显示槽数向上补齐，尾槽清零，合成只访问真实像素。没有查询的路径也占推理槽，但其终点权重为零。例：宽 97、高 96，共 9312 个像素，分配 9472 个槽。

**手算内存**：1080p 为一帧 2,073,600 个像素，仅显示输入就占约 110.74 MiB。每通道半精度、64 个分量的中间层若整帧写出一次，要约 253.13 MiB，下一层还要读回。减少这部分搬运非常重要。

## 9.3 跟着 GPU 跑一帧

先在 [render.cu](render.cu) 找六个事件 `start → traced → queried → prepared → trained → done`。中间有五段。全部使用同一条 CUDA 流（stream）组织先后依赖。主机只发命令。记录计数、标签、激活、网络权重、Adam 状态和 EMA 权重在设备端更新。

| 时间列 | 设备端发生的事 | 对应的 Python 操作 |
|---|---|---|
| `trace_ms` | [paths.cuh](paths.cuh) 的 `trace<Update>` 随机选 40,960 条训练路径，`trace<Query>` 每像素发一条显示路径 | `Room.trace(ONLINE)`。Python 共用前缀，原生版独立采两组 |
| `query_ms` | `inference` 计算显示端点和训练尾端两组预测。二者都读更新前的平滑权重 | `resolve` 和 `targets` 里对 `ema.model` 的查询 |
| `propagate_ms` | `propagate` 倒序算目标，重采样并打乱索引 | `targets`、有效掩码和 `randperm` |
| `train_ms` | 每批 16,384 条，调用四次 `training_step`；每步含损失、反传、Adam 和 EMA | `four_steps` |
| `resolve_ms` | 用前缀、终点权重和已保存的预测合成图像。负预测裁到零 | `Paths.resolve` 里的加权合成 |

第 99、100、159 帧完成后，把三个快照复制到另一个显存区域。快照拷贝在分段计时外。整段序列结束之后才把数据读回 CPU，另跑独立完整追踪和两张高采样参考。显示路径和 1 spp 完整基线沿用同一随机种子。参考图使用其他随机序列。

### 从几何到显示端点

[room.cuh](room.cuh) 里的 `intersect` 利用房间的结构算射线从盒体离开的距离。正面敞开，射向开口的光线返回黑环境。`box` 按三个坐标轴分别求进入和离开区间，取最晚进入和最早离开位置；区间非空才命中。阴影线只需检查箱子。相机横移、灯面积、材质、GGX 混合密度、轮盘赌和阶段 6 一致。宽屏取正方画面中央的水平带。两套求交器和随机数生成器不同，应比较高采样统计量。

[paths.cuh](paths.cuh) 里 `trace<Full>` 一直追到自然终止或轮盘赌结束。`trace<Query>` 在[阶段 8 的散布条件](../08-nrc-online/README.md)第一次满足时写出 `Prefix` 和端点。`trace<Update>` 第一次满足时重置半径；第二次满足时可用旧预测补尾。每条训练路径有十六分之一概率继续做完整追踪。

### 变长路径怎样变成定长训练批次？

每个训练线程最多存八个顶点。数组按深度分组，因此相邻线程在同一深度写相邻槽。若还有第九个顶点，把它的直接光和权重折进第八个槽：

$$
d'_8=d_8+w_8\odot d_9,\qquad w'_8=w_8\odot w_9.
$$

其中 $d_8,d_9$ 是从 1 数起第八、第九个散射点的局部直接光，$w_8,w_9$ 是这两点继续追踪的局部 RGB 权重，$\odot$ 表示逐通道乘法，$d'_8,w'_8$ 是折叠后的第八槽。再来一个顶点就重复该操作。前八个标签仍含后续贡献，较深的位置不再独立生成监督记录。**限制记录槽数和强行截断光路的结果不同。**

每条训练路径用一次 `atomicAdd` 取得无重叠的有效记录区间。`propagate` 在下一个内核启动，所有线程此时都能读到最终总数。它用同一套分界点把有效记录映射到固定的 65,536 个目的槽。举例：有效记录 8 条、预算 4 条时，抽取约一半。反过来，只有 4 条、预算 8 条时，每条可能重复。最后用奇数 40503 乘线性索引，再按帧平移并对 65,536 取余。奇数与这个二的幂互素，所以目的槽不会相互覆盖。

这和论文中的随机打乱、阶段 8 的无放回四批存在差别。`available` 比预算小时，重复样本不会提供新的独立信息。原子分配的次序可能因调度变化，训练结果不保证逐位一致。

## 9.4 自定义损失为什么要再乘一次反射率

在 [paths.cuh 的 `factored_loss`](paths.cuh) 中，只考虑一条记录的一个颜色通道：

$$
p_{ic}=a_{ic}z_{ic},\qquad
D_i=\operatorname{sg}\!\big(\ell(\mathbf p_i)\big)^2+0.01,\qquad
\frac{\partial\mathcal L}{\partial z_{ic}}=
\frac{2a_{ic}(p_{ic}-y_{ic})}{3ND_i}.
$$

其中 $i$ 是记录索引，$c$ 是颜色通道，$z_{ic}$ 是原始网络输出，$a_{ic}$ 是漫反射与镜面反射之和，$p_{ic}$ 是乘回反射率的预测，$\mathbf p_i$ 是整条 RGB 预测。$\ell$ 是[阶段 5 的亮度函数](../05-noisy-online/README.md)，$\operatorname{sg}$ 表示停止梯度，$D_i$ 是三个通道共用的分母。$\mathcal L$ 是批量相对平方损失，$y_{ic}$ 是目标，$N$ 是批大小。$\partial\mathcal L/\partial z_{ic}$ 是反传给原始输出的偏导。

例：三个通道都预测 0.5，目标均为 0.25，反射率都是 0.25，一次只训练一条记录。分母为 0.26。单通道输出梯度约为 0.16026。少乘一次反射率，更新信号就放大四倍。`scale` 是库为降低半精度下溢风险传入的损失缩放系数。计算残差、分母、乘法时用单精度，最后写入半精度梯度。实际输出跨度 `stride` 可能大于 3，额外通道的损失和梯度必须清零。

读 [trainer.h](../sources/tiny-cuda-nn/include/tiny-cuda-nn/trainer.h) 的 `training_step`、[Adam](../sources/tiny-cuda-nn/include/tiny-cuda-nn/optimizers/adam.h) 和 [EMA](../sources/tiny-cuda-nn/include/tiny-cuda-nn/optimizers/ema.h)。外层 EMA 包装内层 Adam。在线版调用自定义 `RadianceLoss`，只在推理时启用即时编译（Just-In-Time Compilation，JIT）。重放版使用库内置 [RelativeL2Luminance](../sources/tiny-cuda-nn/include/tiny-cuda-nn/losses/relative_l2_luminance.h)，可同时融合训练和推理。

## 9.5 全融合具体融合了什么？

按论文 §4、图 6 读 [fully_fused_mlp.cu](../sources/tiny-cuda-nn/src/fully_fused_mlp.cu)：

1. `kernel_mlp_fused` 把批次拆给线程块（thread block）。块内线程共享一小片高速存储（shared memory）。每个块计算一组样本的多层网络。
2. `threadblock_layer` 分块读取权重和激活。一个线程束（warp，通常 32 个线程）协作执行矩阵乘加（WMMA）。`wmma::mma_sync` 使用张量核心（Tensor Cores）。论文在 RTX 3090 的例子里，一个线程块处理 128 列、每列 64 个激活值。库版本和硬件可选其他分块。
3. 乘加、激活、下一层乘加在同一内核进行。`__syncthreads()` 防止一部分线程提前覆盖同一块共享内存。推理时许多中间值可以留在片上。反传仍需前向激活，权重梯度也有额外的矩阵运算。
4. 库的 **JIT 融合**是另一层优化，可以把编码和网络计算进一步合并。对照 [rtc_kernel.cu](../sources/tiny-cuda-nn/src/rtc_kernel.cu) 与 [JIT 说明](../sources/tiny-cuda-nn/README.md#jit-fusion)。本课没有把整个 `trace` 和网络编进同一内核。若今后把设备推理函数嵌进路径追踪内核，调用点必须满足库要求的整束线程共同参与。

## 9.6 可复核的计时

```powershell
python lab.py 9 --prepare-only
python lab.py 9
python lab.py 9 --jit
python lab.py 9 --native --jit --reference 4096 --repeat 3
python lab.py 9 --native --encoding hash --jit --reference 4096 --repeat 3
python lab.py 9 --native --reference 4096 --repeat 3
python lab.py 9 --native --encoding hash --reference 4096 --repeat 3
```

- 前三行需要 `out/06/cornell/records.pt` 中至少 65,536 条记录。第一行只生成 `out/09/records.bin`，之后两行会自动重建它。重放预热 5 帧，统计后 31 帧中位数，写 `timing.csv` 和 `timing-jit.csv`。固定重复输入可能提高缓存命中率。
- 后四行互相独立，串行执行。每轮 160 帧，前 5 帧只预热。`--repeat 3` 启动三个独立进程，只在最后一轮额外做两张 4096 spp 参考。省略 `--reference` 时只测耗时。`frames-1.csv`、`frames-2.csv`、`frames.csv` 逐帧记录，`trials.csv` 汇总每轮，`summary.json` 逐列取各轮统计量的中位数。
- CUDA 事件（CUDA events）在流中标记时间，末尾同步后再读。`network_ms` 先在**同一帧**把两组查询和四步训练相加，`total_ms` 从第一条追踪前到合成后，`full_ms` 是同种子完整路径的独立基线。每列单独统计，几个中位数相加通常不等于和的中位数。
- P95 是第 95 百分位，反映慢帧。若中位数小于 5 毫秒而 P95 大于 5 毫秒，只能说典型网络耗时达到该目标。另看整帧与完整路径的差额。计时不要和分析器、其他重负载同时运行。

### 在分析器里找到瓶颈

在能找到 `nsys` 的 PowerShell 中，先完成 `--prepare-only`。下例换用独立文件名，避免覆盖已有时间线。

```powershell
nsys profile --trace=cuda --sample=none --cuda-graph-trace=node --output=out/09/replay-profile build/nrc-native/Release/cache_bench.exe out/09/records.bin triangle
nsys stats --report cuda_gpu_kern_sum out/09/replay-profile.nsys-rep
ncu --set basic --launch-count 1 --kernel-name "regex:.*kernel_mlp_fused.*" build/nrc-native/Release/cache_bench.exe out/09/records.bin triangle
```

`nsys` 是 NVIDIA Nsight Systems，先找内核间空隙、同步、显存搬运，再看占时最多的函数。CUDA Graph 中的工作需要相应的节点级采集设置；仅按短函数名汇总时，有些训练工作不会单独列出。`ncu` 是 NVIDIA Nsight Compute，在选定内核上看带宽、占用率与运算单元利用率。分析器会增加开销，不能把采集期间的速度当验收速度。本机 `ncu` 返回 `ERR_NVGPUCTRPERM`，详情和已完成的测量见[实测报告](../RESULTS.md)。没有计数器权限时保留这个结论。

### 迁到 OptiX 时先换哪一层？

读 [OptiX `intro_runtime`](../sources/OptiX_Apps/apps/intro_runtime/src/Application.cpp) 的管线和着色器绑定表（Shader Binding Table，SBT），跟进 [raygeneration.cu](../sources/OptiX_Apps/apps/intro_runtime/shaders/raygeneration.cu) 中 `__raygen__pathtracer` 的 `PerRayData`、`optixTrace` 和 `throughput`。先让它产生与 `Input`、`Prefix`、`Vertex` 含义相同的缓冲，再接现有查询与回推。先验证无网络参考图，再验证一条路径标签，最后启用在线更新。这样能分别排除求交、材质和网络错误。

**过关**：给出一次真实在线渲染的查询、训练、整帧、完整基线、中位数和 P95。用一条真实记录解释 16 个原始数、14 个输入数、62/58 个编码数和样本对齐分别解决什么问题。下一课对读[生产接口与空间哈希缓存](../10-production/README.md)。
