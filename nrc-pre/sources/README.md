# 上游源码：先读作者实现，再对照课程代码

[课程入口](../README.md) · [逐集笔记](../VIDEOS.md) · [论文导读](../PAPER.md) · [构建与验证](../BUILD_AND_VERIFY.md)

本工作区已按 [sources.lock.json](../sources.lock.json) 抓取 **21 个仓库的 346 个文件**，包括代码、笔记本、配置、文档和许可。清单为每个仓库保存完整 Git 提交号，为每个文件保存该提交下的 Git 对象名。下表用短提交号便于查找。点击仓库名可到上游固定版本，点击文件名可读本机原件。

这是按课程选取的文件集。原项目的子模块、图像、训练数据和二进制依赖通常没有收进来。编译完整工程时要用对应仓库的完整检出。课程自己的实现放在 `00-start/` 至 `10-production/`。

## 获取与保留原件

所有命令从 `nrc-pre/` 执行。只需要 Python 标准库；Git 用作下载回退。先阅读相应许可，尤其是表中标有 **本地** 的项目。它们在当前工作区供阅读，[忽略规则](../.gitignore)将这七个目录排除在版本控制之外。换机器后，这些本地链接需按需恢复。各项目许可独立，表中仅列识别信息。

```powershell
python -X utf8 fetch_sources.py --check --only micrograd
python -X utf8 fetch_sources.py --only micrograd nn-zero-to-hero cs231n.github.io
python -X utf8 fetch_sources.py --only warp pbrt-v4 raytracing.github.io
```

- **何时验证**：初次检出、重新下载或怀疑文件被改动时用 `--check`。它只读本地文件。缺件或内容不符返回非零退出码，不会下载或覆盖。
- **何时恢复**：缺件且确认可用时，去掉 `--check`。`--only` 后填目录名，大小写按表中仓库名的最后一段。省略 `--only` 会处理全部项目，包括受单独许可约束的文件。
- **网络不通**：可加 `--proxy http://127.0.0.1:7890`，或设置环境变量 `NRC_PROXY`。原始文件地址失败会尝试 Git。只想用 Git 时加 `--git-only`。下载器把 Git 对象缓存到 `.cache/`。
- **保护本地修改**：[fetch_sources.py](../fetch_sources.py) 在写入前比较 Git 对象名，只创建缺少的文件。若同名文件不同，先自行备份并移走，再恢复原件。自己做实验时建议先复制到练习目录。Git 原始字节包括换行形式，详见 [.gitattributes](../.gitattributes)。
- **何时构建**：阅读、查函数和使用笔记本中已有的输出都无需构建。运行有数据依赖的上游脚本前先读其说明。旧版 TensorFlow、JAX、PyTorch 或特定 CUDA 版本的实验建议各自用独立环境。

## 阶段 0–3：网络基础与训练

| 仓库 · 提交 · 文件数 | 许可 | 先读这些原件 |
|---|---|---|
| [karpathy/micrograd](https://github.com/karpathy/micrograd/tree/7bc720e951fe422b8f8814aa5aa1b64121d26b4c) · `7bc720e951` · 8 | [MIT](micrograd/LICENSE) | [engine.py](micrograd/micrograd/engine.py) 的 `_backward` 和 `build_topo` → [nn.py](micrograd/micrograd/nn.py) 的参数收集 → [原版梯度测试](micrograd/test/test_engine.py) |
| [karpathy/nn-zero-to-hero](https://github.com/karpathy/nn-zero-to-hero/tree/73c3fcc741f0ec104ca850b1fb0df90e7e8d4cde) · `73c3fcc741` · 6 | [MIT](nn-zero-to-hero/LICENSE) | [第 1 讲的两本笔记](nn-zero-to-hero/lectures/micrograd/) → [第 3 讲的批次](nn-zero-to-hero/lectures/makemore/makemore_part2_mlp.ipynb) → [第 4 讲的初始化与激活统计](nn-zero-to-hero/lectures/makemore/makemore_part3_bn.ipynb) |
| [karpathy/makemore](https://github.com/karpathy/makemore/tree/988aa59e4d8fefa526d06f3b453ad116258398d4) · `988aa59e4d` · 4 | [MIT](makemore/LICENSE) | [names.txt](makemore/names.txt) 是名字数据；[makemore.py](makemore/makemore.py) 展示完整程序。NRC 只需学批量索引和参数共享 |
| [cs231n/cs231n.github.io](https://github.com/cs231n/cs231n.github.io/tree/8ec57ccfc32379ae4b37c45de949af359673f92f) · `8ec57ccfc3` · 9 | [MIT](cs231n.github.io/LICENSE) | [优化](cs231n.github.io/optimization-1.md) → [反向传播](cs231n.github.io/optimization-2.md) → [反传练习](cs231n.github.io/backprop.ipynb) 的 `numerical_gradient`。再读网络 [1](cs231n.github.io/neural-networks-1.md)、[2](cs231n.github.io/neural-networks-2.md)、[3](cs231n.github.io/neural-networks-3.md) |
| [udlbook/udlbook](https://github.com/udlbook/udlbook/tree/7dee034fd2e82349eba6cf1366d1058d335e31a3) · `7dee034fd2` · 20 | [笔记本 MIT](udlbook/Notebooks/LICENSE%20%28MIT%29)；[仓库许可](udlbook/LICENSE)另列 CC BY-NC-ND 4.0 | [浅层网络](udlbook/Notebooks/Chap03/) → [深层网络](udlbook/Notebooks/Chap04/) → [最小二乘](udlbook/Notebooks/Chap05/5_1_Least_Squares_Loss.ipynb) → [Adam](udlbook/Notebooks/Chap06/6_5_Adam.ipynb) → [反向传播与初始化](udlbook/Notebooks/Chap07/) |
| [pytorch/tutorials](https://github.com/pytorch/tutorials/tree/1e1809dbe63b5d49531bbf1dd8e58b2876d2bc23) · `1e1809dbe6` · 23 | [BSD-3-Clause](tutorials/LICENSE) | [手算](tutorials/beginner_source/examples_tensor/) → [自动求导](tutorials/beginner_source/examples_autograd/) → [网络与优化器](tutorials/beginner_source/examples_nn/) → [混合精度](tutorials/recipes_source/recipes/amp_recipe.py) |

**读代码的方法**：第一遍只追一个变量。比如 `micrograd` 的乘法输出反传时，左输入的梯度为什么乘以右输入？第二遍把两个输入换成同一对象，追踪两次 `+=`。最后回到[阶段 1](../01-micrograd/README.md)，用课程的边表写出相同程序。阶段 1 的 `--moons` 直接导入这里的上游 MLP。

若要运行 `makemore` 的笔记本，注意作者使用的相对数据路径。可在笔记本副本旁放一份 `names.txt`。只做阶段 3 的两条坐标练习，无需安装笔记本服务或下载名字数据。

## 阶段 4–5：编码与噪声

| 仓库 · 提交 · 文件数 | 许可 | 先读这些原件 |
|---|---|---|
| [tancik/fourier-feature-networks](https://github.com/tancik/fourier-feature-networks/tree/9c110c31ce3794222fff408ac27bbf74d8fe8993) · `9c110c31ce` · 5 | [MIT](fourier-feature-networks/LICENSE) | [演示](fourier-feature-networks/Demo.ipynb) → [一维](fourier-feature-networks/Experiments/1d_regression.ipynb) → [二维](fourier-feature-networks/Experiments/2d_image_regression.ipynb)。改变频率范围后先看条纹，再看边缘 |
| [bmild/nerf](https://github.com/bmild/nerf/tree/14c55567a6d0fbd75d3fd12b0411f98160ba3237) · `14c55567a6` · 4 | [MIT](nerf/LICENSE) | [run_nerf_helpers.py](nerf/run_nerf_helpers.py) 的 `Embedder`。对比输入拼接、频带数、相位单位。无需先学体渲染 |
| [NVlabs/instant-ngp](https://github.com/NVlabs/instant-ngp/tree/abe236ee00cf90cfca6e36e65c00435d5b21f50a) · `abe236ee00` · 7 · **本地** | [NVIDIA Source Code License](instant-ngp/LICENSE.txt) | [图像配置](instant-ngp/configs/image/)中对比 `frequency`、`oneblob`、`hashgrid`，再读 [testbed_image.cu](instant-ngp/src/testbed_image.cu) 的训练样本来源 |
| [NVlabs/tiny-cuda-nn](https://github.com/NVlabs/tiny-cuda-nn/tree/3daa6e5b8b8e0fa17971a1a20acfbb3754494b38) · `3daa6e5b8b` · 45 | [BSD 风格条款](tiny-cuda-nn/LICENSE.txt) | [编码列表](tiny-cuda-nn/DOCUMENTATION.md) → [网格](tiny-cuda-nn/include/tiny-cuda-nn/encodings/grid.h) → [单峰](tiny-cuda-nn/include/tiny-cuda-nn/encodings/oneblob.h) → [亮度损失](tiny-cuda-nn/include/tiny-cuda-nn/losses/relative_l2_luminance.h) |
| [NVlabs/noise2noise](https://github.com/NVlabs/noise2noise/tree/7355519e7bfc49e0606cca8867748e736431244b) · `7355519e7b` · 7 · **本地** | [CC BY-NC 4.0](noise2noise/LICENSE.txt) | [dataset.py](noise2noise/dataset.py) 找输入和目标的来源，[train.py](noise2noise/train.py) 找噪声和损失，[validation.py](noise2noise/validation.py) 看评估如何与训练分开 |

**最短对照**：先把[课程的频率和分箱](../04-encodings/features.py)代入两个值 0.49、0.51，再看上游如何处理箱子的边界。训练目标有噪声时，查[课程的 `relative_l2`](../05-noisy-online/noisy.py) 和库的 `RelativeL2Luminance`。重点是分母的值从哪里来，反向时是否对它求导。

## 阶段 6–9：路径追踪与 GPU

| 仓库 · 提交 · 文件数 | 许可 | 先读这些原件 |
|---|---|---|
| [NVIDIA/warp](https://github.com/NVIDIA/warp/tree/39433fae3470d30b0de570652ebedbf2595583b2) · `39433fae34` · 5 | [Apache-2.0](warp/LICENSE.md) | [光线查询](warp/warp/examples/core/example_raycast.py) → [PyTorch 示例](warp/warp/examples/core/example_torch.py) → [共享存储与流](warp/warp/_src/torch.py) |
| [mmp/pbrt-v4](https://github.com/mmp/pbrt-v4/tree/b606ad9939ba076952c99e3a1a3e0a5d10f37fd9) · `b606ad9939` · 14 | [Apache-2.0](pbrt-v4/LICENSE.txt) | [PathIntegrator](pbrt-v4/src/pbrt/cpu/integrators.cpp) → [散射](pbrt-v4/src/pbrt/util/scattering.h) → [光源](pbrt-v4/src/pbrt/lights.cpp) → [波前调度](pbrt-v4/src/pbrt/wavefront/integrator.cpp) |
| [RayTracing/raytracing.github.io](https://github.com/RayTracing/raytracing.github.io/tree/0ab7db4c08fe23f23c0d9d30fed166c83cefed91) · `0ab7db4c08` · 59 | [CC0-1.0](raytracing.github.io/COPYING.txt)；第三方 `stb_image.h` 见文件内条款 | [第一册递归反射](raytracing.github.io/src/InOneWeekend/camera.h) → [第二册包围盒层次结构](raytracing.github.io/src/TheNextWeek/bvh.h) → [第三册采样密度](raytracing.github.io/src/TheRestOfYourLife/pdf.h) |
| [NVIDIA/OptiX_Apps](https://github.com/NVIDIA/OptiX_Apps/tree/c634648d5bc17a6c399d54b64fcd1f4b9ea05580) · `c634648d5b` · 44 | [NVIDIA 再分发条款](OptiX_Apps/LICENSE.md) | `intro_runtime` 的 [Application.cpp](OptiX_Apps/apps/intro_runtime/src/Application.cpp) → [raygeneration.cu](OptiX_Apps/apps/intro_runtime/shaders/raygeneration.cu) → [per_ray_data.h](OptiX_Apps/apps/intro_runtime/shaders/per_ray_data.h) |
| [NVIDIA/optix-dev](https://github.com/NVIDIA/optix-dev/tree/f1f6dd803f3159992d248178f6e09421c6eb8b6d) · `f1f6dd803f` · 17 · **本地** | [NVIDIA SDK 条款](optix-dev/LICENSE.txt) | [主机接口](optix-dev/include/optix_host.h)、[设备接口](optix-dev/include/optix_device.h)与[类型](optix-dev/include/optix_types.h)。只在准备迁移求交器时需要 |

**可选构建**：要独立学习《一周末光线追踪》（Ray Tracing in One Weekend）时，可在 Visual Studio 的 x64 开发者 PowerShell 中选一册编译。无需为阶段 6 或 9 编译这三册。以下把产物放到 `build/`：

```powershell
New-Item -ItemType Directory -Force build/weekend | Out-Null
foreach ($book in 'InOneWeekend','TheNextWeek','TheRestOfYourLife') {
    cl /nologo /std:c++17 /EHsc /O2 /utf-8 "/Fo:build/weekend/$book.obj" "/Fe:build/weekend/$book.exe" "sources/raytracing.github.io/src/$book/main.cc"
    if ($LASTEXITCODE -ne 0) { throw "Build failed: $book" }
}
```

想检查递归颜色时，先在副本中降低图片宽度和采样数。程序把图像写到标准输出；使用纹理场景还要另备资源。课程的三间房由脚本建模，不依赖这些资源。

**阶段 9 再读一次 `tiny-cuda-nn`**：从 [C++ 图像示例](tiny-cuda-nn/samples/mlp_learning_an_image.cu) 找一次训练调用，再进 [trainer.h](tiny-cuda-nn/include/tiny-cuda-nn/trainer.h)、[fully_fused_mlp.cu](tiny-cuda-nn/src/fully_fused_mlp.cu)、[Adam](tiny-cuda-nn/include/tiny-cuda-nn/optimizers/adam.h) 和 [EMA](tiny-cuda-nn/include/tiny-cuda-nn/optimizers/ema.h)。编译用[阶段 9.1](../09-nrc-realtime/README.md)的完整克隆；本目录缺少依赖子模块。Windows 绑定兼容性调整仅用于 `build/` 中的副本。

## 阶段 10 与选读：生产接口及方向采样

| 仓库 · 提交 · 文件数 | 许可 | 先读这些原件 |
|---|---|---|
| [NVIDIA-RTX/RTXGI](https://github.com/NVIDIA-RTX/RTXGI/tree/04372d7f91bb3a0444f9fd95d3f34381ea4e3b39) · `04372d7f91` · 25 · **本地** | [NVIDIA RTX SDKs](RTXGI/License.md) | [NrcGuide](RTXGI/Docs/NrcGuide.md) → [SharcGuide](RTXGI/Docs/SharcGuide.md) → [样例主循环](RTXGI/Samples/Pathtracer/Pathtracer.cpp)与[界面初值](RTXGI/Samples/Pathtracer/UI.h) |
| [NVIDIA-RTX/NRC](https://github.com/NVIDIA-RTX/NRC/tree/7de30e4eb2a1a27118eb9a6acf5f715d757240c0) · `7de30e4eb2` · 9 · **本地** | [NVIDIA RTX SDKs](NRC/License.md) | [上下文和帧参数](NRC/Include/NrcCommon.h) → [表面记录](NRC/Include/NrcStructures.h) → [命中与终止](NRC/Include/Nrc.hlsli)。私有网络内核以二进制发布 |
| [NVIDIA-RTX/SHARC](https://github.com/NVIDIA-RTX/SHARC/tree/4e21b585c33c83d723ca9a1e11bbb1090d145793) · `4e21b585c3` · 8 · **本地** | [NVIDIA RTX SDKs](SHARC/License.md) | [集成说明](SHARC/docs/Integration.md) → [哈希寻址](SHARC/include/HashGridCommon.h) → [更新、合并和查询](SHARC/include/SharcCommon.h) |
| [NVIDIA-RTX/RTXNS](https://github.com/NVIDIA-RTX/RTXNS/tree/cf17371cd6bf5bfa90f825f95549489ad4e3d141) · `cf17371cd6` · 9 · **本地** | [NVIDIA RTX SDKs](RTXNS/LICENSE.MD) | [推理](RTXNS/docs/SimpleInferencing.md) → [训练](RTXNS/docs/SimpleTraining.md) → [Slang 着色器](RTXNS/samples/SimpleTraining/) |
| [cuteday/neural-mixture-guiding](https://github.com/cuteday/neural-mixture-guiding/tree/2f29f05a69ea0a86ee369779efd7ccad6d02c61b) · `2f29f05a69` · 18 | [GPL 版本 3 文本](neural-mixture-guiding/LICENSE) | [配置](neural-mixture-guiding/common/configs/nn/base.json) → [方向分布](neural-mixture-guiding/src/render/guided/distribution.h) → [训练](neural-mixture-guiding/src/render/guided/train.cu)。对应[选读论文](../PAPER.md) |

官方样例的 `NRC` 和 `SHaRC` 版本应与 `RTXGI` 的子模块提交配套。读参数时依次查接口默认值、样例覆盖值和运行时界面。需要真实对比时，先查看[任务 B4、V7](../BUILD_AND_VERIFY.md)。请不要把本课的自写 CUDA 渲染器或体素均值实验标成官方结果。
