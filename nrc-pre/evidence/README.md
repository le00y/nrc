# 随课小样和数据字典

[课程入口](../README.md) · [实测报告](../RESULTS.md) · [何时重新生成](../BUILD_AND_VERIFY.md)

这里保留小型实测数据，方便在没有构建目录、GPU 或训练输出的机器上阅读。完整 `out/` 包含大批顶点、权重、原始帧和性能时间线，仅保留在做过完整实验的机器上。

## 不需要重新训练的两条路径

- [path.csv](path.csv) 是阶段 6 的 `cornell` 路径 1，按散射点从深到浅排列。`px` 至 `ks_b` 为 16 个表面输入；`direct_*` 是局部直接光，`weight_*` 是下一段权重，`distance`、`prev_pdf` 用于面积散布，`target_*` 是完整路径回推标签。
- [paper.npz](paper.npz) 保存阶段 7 在上述场景训练的三角波模型。六个数组是五个隐藏层和一个输出层的权重，没有显式偏置、优化器状态或可学习网格。`python lab.py 7 --one-path` 在 CPU 上读取两份文件。讲解见[单路径重放](../07-offline-cache/README.md#one-path)。
- [阶段 10 的 example](../10-production/example/) 是另一组 96 × 96 原生 CUDA 小样，包括三份缓存图、三份完整路径图、两份灯位参考和逐帧时间。`python lab.py 10` 会重算它们的指标。下表的 1080p 数据与该小样分辨率不同。

## 读表

| 文件 | 一行代表什么 | 注意事项 |
|---|---|---|
| [encoding.csv](encoding.csv) | 一种图像编码的训练 | `total_s` 含预热；`ms_per_step` 去掉预热；`parameters` 包括网格 |
| [noisy.csv](noisy.csv) | 阶段 5 的一帧 | `MSE`、`relative`、`EMA` 三列都是对干净目标的 MSE；`_red` 是红色均值，`_delta` 是相邻帧绝对差 |
| [offline.csv](offline.csv) | 场景、位置编码、网格尺度和反射率分解的一种组合 | `full`、`primary`、`cache` 分别是完整 1 spp、首点和一跳查询的 relMSE。三角波配置不使用 `finest` |
| [online.csv](online.csv) | 一次在线实验 | `run` 是相对 `out/08` 的路径；`before_*` 对应切换前稳态，`after_nrc` 对应新灯位末段；`matched_*` 仅在做过等时实验时有值 |
| [walls.csv](walls.csv) | 一次实验的一个局部区域 | `front` 有合法间接光，`dark` 应为零，`seam` 是暗室邻近隔墙的子集。`peak_*` 是所有帧的区域最大亮度 |
| [frozen.csv](frozen.csv) | 冻结显示网络后的一种方法 | `mean_error` 是均值图的相对误差，`variance` 是相对波动项，两者之和为 `relmse`。`bias` 是平均有符号亮度差 |
| [trials.csv](trials.csv) | 一次原生在线进程 | 一组配置有三行；每行先排除 5 帧预热。`available` 是有效记录数中位数，实际优化预算为 65,536 |
| [costs.csv](costs.csv) | 一种原生方法的计时汇总 | 各轮统计量再取中位数，单位毫秒。`Full` 没有网络，空列不适用 |
| [errors.csv](errors.csv) | 第 99、100 或 159 帧的一种方法 | 最后一轮、1080p、线性 RGB。`mae` 为平均绝对误差，`bias` 保留亮度差的符号 |
| [voxel.csv](voxel.csv) | 一种场景、体素尺寸和查询方法 | `side` 是每轴最细格数。网络和完整追踪作为同批次对照；`ms` 不含训练与建表 |

预览：[优化器](optimizers.png) · [编码裁剪](encoding.png) · [静态误差](noise.png) · [跟踪](tracking.png) · [闪烁](flicker.png) · [离线查询](offline.png) · [移灯和隔墙](split.png)。这些图用于观察。重新算误差时请使用浮点数据。

## 可选：导出自己的实验

**何时需要**：自己重做阶段 6、7 并想检查一条新路径时，只导出小样。先在同一 `NRC_RUN` 下完成 `cornell` 的阶段 6 和 `python lab.py 7 --encoding paper`。以下假设两者均使用默认 `out/`。

```powershell
python evidence/collect.py --sample-only
python lab.py 7 --one-path out/evidence
```

若启用了 `NRC_RUN=study`，给 `collect.py` 加 `--raw out/study`，重放目录改为 `out/study/evidence`。导出的路径需要至少两个可触发散布判据的后续顶点。样本替换后，顶点编号和数值可能变化。

**准备发布整套对照图时**，才运行 `python evidence/collect.py`。需要阶段 2 的损失图、阶段 4 含 `--tcnn` 的 1024 方图、阶段 5 三张曲线和 CSV、阶段 6–7 的相应场景、阶段 8 的 `split/hash` 与 `support-7`、`support-8`、阶段 9 的 1080p 逐轮表，以及阶段 10 的原生比较和体素汇总。冻结数据存在时会一起导出。只完成部分实验时使用 `--sample-only`，避免缺少对照文件。

脚本默认写入原始数据目录下的 `evidence/`，即通常的 `out/evidence/`。`--dest` 可指定另一目录。**不要把新实验直接覆盖到随课样本上**，尤其是在改变过相机、网络布局或数据列之后。
