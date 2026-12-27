# 什么时候需要构建和验证？

[课程入口](README.md) · [已取得的实验结果](RESULTS.md) · [上游源码与许可](sources/README.md)

阅读、手算、查看随课图片和表格都**无需构建**。以下未勾选项是按条件执行的任务。只做与你当前目的有关的项。此前机器上的运行记录见实测报告；本轮新增的测试、干净检出流程和文档检查尚未执行。

**构建（Build）**产生本机可以加载的扩展或可执行程序。**验证（Verification）**检查计算是否正确、结果是否达到要求。能编译只表示生成了程序。训练出一组权重也不能替代独立评估。下列命令从 `nrc-pre/` 执行，默认已激活阶段 0 的 Python 环境。

## 一、先判断需要哪些工作

| 你现在要做什么 | 构建任务 | 验证任务及时间 |
|---|---|---|
| 看书、读源码、手算一条路径 | 无 | 无。需要查看某个未附带的上游文件时才做 V0 |
| 第一次运行阶段 0 的像素和数学题 | 无，使用 Python 标准库 | 可选 V1 的前两条命令 |
| 第一次用 Python 包，或刚换解释器、驱动、显卡 | 安装[阶段 0 的依赖](00-start/README.md)，无需手动编译课程代码 | V1；使用 GPU 前做 GPU 检查 |
| 修改阶段 1–5 的求导、优化器、编码或损失 | 无 | V2；改了编码或损失，再做 V3，旧权重不可直接沿用 |
| 只跑 `7 --one-path` 或阶段 10 的随课图像比较 | 无，安装 Python 依赖即可 | V2 的两条样本命令；不需要完整训练 |
| 第一次运行 Warp，或修改了设备函数 | B1，首次启动时自动完成 | 收集大批量训练记录前做 V3 |
| 只跑阶段 4 的手写哈希网格 | 无 | V2；需要报告速度与画质时做 V4 |
| 在阶段 4 加 `--tcnn`，或更换了 PyTorch、Python ABI、CUDA 架构 | B2，若已有兼容绑定可以跳过 | V4，确认绑定实际使用了目标 GPU |
| 执行阶段 9 的 `--prepare-only` | 无，须先有阶段 6 的记录 | V5 的记录准备。只做原生在线渲染可以跳过 |
| 第一次执行阶段 9 的 C++ 程序，或改过 `.cu`、`.cuh`、编译器、CUDA 和库版本 | B3 | 先 V5 小图，再 V6 正式计时 |
| 只读阶段 10 的接口或比较已有 EXR | 无 | 比较外部结果前做 V7；只读可跳过 |
| 需要对 NVIDIA 官方 NRC 或 SHaRC 作产品性能结论 | B4，先由使用者确认许可 | V7；没有实际采集结果就标为待测 |
| 迁移到新机器、更新上游版本、发布课程 | 只构建打算运行的目标 | V0、V2、V8；涉及渲染或性能数字时加对应实验 |

<a id="build"></a>
## 二、构建清单

- [ ] **B1 · Warp 即时编译（Just-In-Time Compilation，JIT）。** 首次追踪时，Warp 为目标 CPU 或 GPU 编译设备代码并缓存。更改 [transport.py](06-tracer/transport.py) 后，下一次调用会触发必要的编译。无需 CMake。第一次启动耗时不能算作稳态帧时间。
- [ ] **B2 · `tinycudann` 的 PyTorch 绑定。** 只在需要 `python lab.py 4 --tcnn` 或上游 Python 样例时做。按[阶段 9.1](09-nrc-realtime/README.md)准备完整 `tiny-cuda-nn` 克隆、子模块、目标计算能力及主机编译器，再安装 `build/tiny-cuda-nn/bindings/torch`。不要编辑 `sources/` 原件。安装后在目标虚拟环境中执行 V4。
- [ ] **B3 · 课程的 CUDA 程序。** [阶段 9.1](09-nrc-realtime/README.md)列出完整配置。只需在线渲染就构建 `room_render`；分析固定记录再加 `cache_bench`；运行库的上游示例才需要 `mlp_learning_an_image`。B2 与 B3 相互独立。Visual Studio 多配置生成器已配置好时，可增量构建：

  ```powershell
  cmake --build build/nrc-native --config Release --target room_render cache_bench --parallel 3
  ```

  修改头文件后确认对应 `.cu` 被重新编译。更换生成器、工具集、显卡架构时，另建构建目录并重新配置；运行时用 `--exe` 指向新程序。保留旧版本便于回退。

- [ ] **B4 · 官方软件开发工具包（Software Development Kit，SDK）。** 仅在需要实际运行 RTXGI 的 `Pathtracer` 时做。先读许可和[阶段 10.4](10-production/README.md)，自行确认允许使用的范围，再准备完整子模块、大文件、工具链和依赖。此工作区只有公开选件的阅读快照。未完成官方构建。阅读 `NrcGuide.md`、运行教学体素均值都不依赖此步骤。

## 三、验证清单

### V0 · 需要上游源码时

- [ ] 用 `python -X utf8 fetch_sources.py --check --only micrograd` 离线核对第一课要用的文件。缺少时按[恢复说明](sources/README.md)补齐。对于已获使用授权的完整快照，可运行 `python -X utf8 fetch_sources.py --check`。当前清单共有 346 项。只取得部分资料时使用 `--only`；全量检查会报告缺件。
- [ ] 有文件与上游不同，先保留本地副本。恢复工具不会替你丢弃修改。要更新版本，提交号和每个文件的 Git 对象名都要随之更新。

<a id="v1"></a>
### V1 · 首次运行或换环境

```powershell
python lab.py 0
python lab.py 0 --math
python lab.py 0 --check
```

- [ ] 前两条能解释缓存值 2、像素均值 1.25，矩阵、斜率与采样练习能完成。
- [ ] 第三条仅用于 GPU。PyTorch 标量反传得到 6，Warp 与 PyTorch 都报告 CUDA 可用。CPU 环境会在此项退出，仍可继续 CPU 课程。

<a id="v2"></a>
### V2 · 修改教学代码后，先测小输入

```powershell
python -X utf8 -m unittest discover -s tests -p "test_*.py" -v
python lab.py 3 --one-batch
python lab.py 7 --one-path
python lab.py 10
```

- [ ] [新增测试](tests/test_lessons.py)应在 CPU 上完成，无需 CUDA 工具链、完整场景或网络下载。依赖阶段 0 的包和 `sources/micrograd`。**测试代码已提供，本轮未运行。**
- [ ] 检查三个 Adam 步与 NumPy 一致。随课单路径的显示红光约 0.050580，自举目标约 0.030582。第 10 阶段小样的第 99 帧缓存误差约 0.18466。替换随课数据后要重新确定期望值。
- [ ] 修改神经网络训练循环后，另外运行对应阶段的默认实验。小输入通过只说明局部计算符合预期。阶段 1 的随机表达式绝对误差应低于 $10^{-6}$，阶段 2 的一维测试均方误差应低于 $10^{-4}$。

<a id="v3"></a>
### V3 · 改场景、采样、材质、输入语义、标签或缓存后

- [ ] 先按[课程入口的 CPU 小流程](README.md)做阶段 6–8。不要把快速实验的输出覆盖到正式目录。检查阶段 6 的逐路径断言和两份半采样参考误差。检查灯、阴影和墙边是否出现异常亮点。
- [ ] **进入阶段 8 之前**，同场景、同编码、同网格设置的阶段 7 必须通过。核对 `summary.json` 中 `passed` 和 `factor` 均为 `true`。首交点预测与一跳查询的误差都要低于完整 1 spp。代码不会自动识别全部源码变化；同名场景的几何或标签改过时，必须重新生成阶段 6、7 数据。
- [ ] 正式运行时，在一个新的 `NRC_RUN` 名称下依次做[阶段 6](06-tracer/README.md)、[阶段 7](07-offline-cache/README.md)及[阶段 8](08-nrc-online/README.md)。若只改在线策略且离线条件未变，在相同的实验目录用 `--tag` 区分在线配置即可。
- [ ] 报告动态结果前，比较相同采样数和相近耗时两组结果；分别记录移灯恢复、首点半响应、门前墙偏差和封闭暗室最大值。判据为约 30 帧恢复、暗室无漏光。未达到就保留实测值和失败条件。

<a id="v4"></a>
### V4 · 对比编码和绑定

```powershell
python lab.py 4 --size 1024 --steps 1200 --batch 16384
python -c "import torch, tinycudann as t; print(torch.cuda.get_device_name(), t.supports_jit_fusion())"
python lab.py 4 --size 1024 --steps 1200 --batch 16384 --tcnn
```

- [ ] 后两条仅在 B2 后执行。JIT 支持与普通绑定可用性分开记录。查看 `out/04/comparison.csv` 的实际参数量、峰值信噪比和总训练时间。计划的哈希实验目标是 60 秒内超过 30 dB。不同硬件需重新计时。

<a id="v5"></a>
### V5 · 重放或原生小图

```powershell
python lab.py 9 --prepare-only
python lab.py 9 --native --width 96 --height 96 --jit --reference 4096
```

- [ ] 第一条仅供固定记录重放。要求阶段 6 的 `cornell` 至少有 65,536 条记录，生成的 `records.bin` 应为 4,456,448 字节。另用 B3 的 `cache_bench` 才能测重放速度。
- [ ] 第二条只需 B3 的 `room_render`。无 JIT 支持时去掉 `--jit`。检查两份参考和三对图像均有限，灯位与帧号一致。同目录树若已有同尺寸阶段 6 记录，查看 `warp_native_reference_mse`，结合独立参考的噪声判断差异。

<a id="v6"></a>
### V6 · 发布性能结论前

- [ ] 关闭分析器和其他重负载，按[阶段 9.6](09-nrc-realtime/README.md)分别运行四组 `--native --repeat 3 --reference 4096`。记录硬件、驱动、画幅、预热、每轮分布与整帧时间。只在同一帧内把查询与训练相加，再求中位数和第 95 百分位（P95）。
- [ ] 目标是 1080p 下典型网络时间低于约 5 毫秒。P95 超出目标时明确记录。整帧是否加速须另与完整追踪对比。固定记录重放结果不可充当在线结果。
- [ ] 需要找瓶颈时，再单独用 NVIDIA Nsight Systems 采时间线。只有需要占用率、吞吐量等硬件计数器数据，且管理员已授权时，才用 Nsight Compute。此前出现 `ERR_NVGPUCTRPERM`，这项待测。

<a id="v7"></a>
### V7 · 使用外部图像或官方样例时

- [ ] 在同一相机、灯光、分辨率、曝光、采样与计时边界下，采集色调映射之前的线性 OpenEXR。记录预热帧和每帧 GPU 耗时。官方数据需先做 B4。只有教学数据时在报告中注明来源。
- [ ] 复制[采集模板](10-production/capture.template.json)，确认图像单位后设置 `linear_rgb`。按[阶段 10.5](10-production/README.md)执行 `--manifest`，或用 `--runs` 并列已有原生实验。参考图与自身的误差应为零。检查实际窗口、帧号和计时列，再写[一页报告](10-production/REPORT.md)。

### V8 · 准备共享、提交或换机器时

- [ ] 在新的检出目录按阶段 0 建环境，先运行 V0 的 `micrograd` 检查和 V2。只在有权使用时恢复其他上游选件。用新的 `NRC_RUN` 做 V3，确认没有隐式依赖原机器的 `out/` 或 `build/`。
- [ ] 在支持数学公式的 Markdown 阅读器中检查课程首页、各课的前后链接、视频跳转、公式、表格、图片和文件名大小写。涉及可选快照的链接先核对[恢复范围](sources/README.md)。
- [ ] 从仓库根目录执行 `git status --short --untracked-files=all -- nrc-pre`，如有暂存内容再看 `git diff --cached --stat`。应保留 `evidence/`、阶段 10 的小样、锁定清单、必要许可和课程代码；排除 `.venv/`、`.cache/`、`build/`、`out/` 及[忽略清单](.gitignore)中的本地快照。不要强行加入受限依赖。
