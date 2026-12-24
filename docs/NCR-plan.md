**Target:** Implement NRC as described in Müller, Rousselle, Novák, Keller, *Real-time Neural Radiance Caching for Path Tracing* (SIGGRAPH 2021). Start with a Python prototype, then make a real-time C++/CUDA version.

**Your start point:** You are a professional programmer and you know rendering basics. You do not know neural networks.

**Time:** About 18–22 weeks at 10–15 hours per week.
**Hardware:** An NVIDIA RTX GPU, RTX 20 series or newer. NRC uses Tensor Cores through `tiny-cuda-nn`. Windows is OK.

---

## How this plan uses the first plan

NRC uses a small MLP that does **regression**: it gets one surface point as input and predicts the RGB radiance at that point. Thus you need only part of the first plan.

| First plan phase | Use for NRC? |
|---|---|
| 0. Orientation | Partly. Replace the LLM videos with NRC material. |
| 1. micrograd | **Yes, all of it** |
| 2. NumPy MLP | **Yes, but change it to regression** |
| 3. makemore | Only lectures 3–4 (MLP, initialization, training diagnostics) |
| 4. PyTorch fluency | **Yes** |
| 5–12. Transformer, tokenizer, GPT, CS336 | **No. Skip them.** |

You need these NRC-specific topics instead:
- Input encodings (frequency, one-blob, hash grid)
- Training on noisy targets
- Online training (the network learns while it renders)
- Fully fused MLPs

---

## Core resources

| Area | Resource |
|---|---|
| Main paper | [Real-time Neural Radiance Caching for Path Tracing](https://research.nvidia.com/publication/2021-06_real-time-neural-radiance-caching-path-tracing) ([arXiv 2106.12372](https://arxiv.org/abs/2106.12372)) |
| NN basics | [Karpathy, Zero to Hero](https://karpathy.ai/zero-to-hero.html), lectures 1, 3, 4; [3Blue1Brown NN series](https://www.3blue1brown.com/topics/neural-networks), chapters 1–4 |
| NN theory (university) | [Stanford CS231n notes](https://cs231n.github.io/); [Understanding Deep Learning (Prince, Univ. of Bath)](https://udlbook.github.io/udlbook/), chapters 3–7 |
| Encodings | [Fourier Features (Tancik 2020)](https://arxiv.org/abs/2006.10739); [Neural Importance Sampling (Müller 2019)](https://arxiv.org/abs/1808.03856), which defines one-blob encoding; [Instant NGP (Müller 2022)](https://nvlabs.github.io/instant-ngp/), which defines the hash grid |
| Noisy targets | [Noise2Noise (Lehtinen 2018)](https://arxiv.org/abs/1803.04189) |
| Path tracing | [PBRT v4 online book](https://pbr-book.org/); [Ray Tracing in One Weekend series](https://raytracing.github.io/); CMU 15-468 *Physics-Based Rendering* (lecture slides) |
| GPU NN library | [tiny-cuda-nn](https://github.com/NVlabs/tiny-cuda-nn), with fully fused MLP, hash grid, and PyTorch bindings |
| Prototype tracer | [NVIDIA Warp](https://github.com/NVIDIA/warp): GPU ray casting in Python with zero-copy to PyTorch |
| Production reference | [RTXGI v2 SDK](https://github.com/NVIDIA-RTX/RTXGI) with [NrcGuide.md](https://github.com/NVIDIA-RTX/RTXGI/blob/main/Docs/NrcGuide.md), [NRC library](https://github.com/NVIDIA-RTX/NRC), and [SHaRC](https://github.com/NVIDIA-RTX/SHARC) (a hash cache with no NN) |

---

## Phase 0: Orientation and setup (Week 1)

**Study**
- Read the NRC paper one time, fast. Do not try to understand all of it. Mark each word you do not know, for example "MLP", "Adam", "encoding", and "fully fused". The plan teaches each of these words.
- Watch 3Blue1Brown, Neural Networks chapters 1–4.

**Do**
1. Install Visual Studio 2022, CUDA Toolkit, Python 3.11 or newer, PyTorch with CUDA, and `warp-lang`.
2. Make a Git repo with these folders: `01-micrograd/`, `02-regression-numpy/`, `03-pytorch-fit/`, `04-encodings/`, `05-noisy-online/`, `06-tracer/`, `07-offline-cache/`, `08-nrc-online/`, `09-nrc-realtime/`.
3. Make `GLOSSARY.md`. Add each marked word from the paper. Write the meaning when you learn it.

**Done when:** `torch.cuda.is_available()` returns `True`, and your glossary has at least 15 words.

---

## Phase 1: Backpropagation with micrograd (Weeks 2–3)

This phase is the same as Phase 1 in the first plan.

**Study:** Karpathy lecture 1. Read the CS231n *Backpropagation, Intuitions* notes.

**Do**
1. Build the `Value` class with autograd. Add `exp`, `relu`, `pow`, and `/`.
2. Compare your gradients with PyTorch on 5 random expressions.
3. Train an MLP on `make_moons`.

**Done when:** Your gradients match PyTorch to 1e-6.

**Graphics link:** Backpropagation is the chain rule on a computation graph. It is the same idea as differentiable rendering.

---

## Phase 2: A regression MLP in NumPy (Week 4)

NRC predicts continuous RGB values, not classes. Thus you train for regression here.

**Study:** CS231n *Neural Networks Part 1–3* notes. Read *Understanding Deep Learning*, chapters 3–6.

**Do**
1. Write an MLP in NumPy only, with manual forward and backward passes for `Linear`, `ReLU`, and MSE loss.
2. Fit the 1D function `sin(10x)·x` on [0, 1].
3. Fit a 2D image: the input is the pixel coordinate `(u, v)` and the output is `(r, g, b)`. This is your first "coordinate network", and NRC is also a coordinate network.
4. Write SGD and then Adam by hand. Compare the loss curves.

**Done when:** The 1D fit has MSE < 1e-4. The image fit gives a blurry but recognizable image.

**Watch for:** The image is blurry because MLPs learn low frequencies first. This is called **spectral bias**. Phase 4 fixes it.

---

## Phase 3: PyTorch and training diagnostics (Weeks 5–6)

**Study:** Karpathy lectures 3–4. Lecture 4 teaches activation statistics, initialization, and gradient health. Skip the BatchNorm part, because NRC does not use it.

**Do**
1. Write the image-fitting MLP from Phase 2 again in PyTorch, using `nn.Linear`, `torch.optim.Adam`, and a full training loop.
2. Log the loss, the activation histograms, and the gradient norms for each layer.
3. Use the NRC network size: 5 hidden layers, 64 neurons each, ReLU. Measure the time for one training step with 2^14 inputs.
4. Try fp16 with `torch.autocast`. Measure the speed and the quality.
5. Learn to save and load the weights, and to read the parameters directly.

**Done when:** You can write the full training loop from a blank file in 10 minutes, and you can explain why each line is necessary.

---

## Phase 4: Input encodings (Weeks 7–8)

**This is the most important NN topic for NRC.**

**Study**
- Tancik et al. 2020, *Fourier Features*
- NeRF 2020, section 5.1 (positional encoding)
- Müller et al. 2019, *Neural Importance Sampling*, the one-blob encoding section
- Müller et al. 2022, *Instant NGP*, sections 3–4 (multiresolution hash encoding)

**Do:** Use the image-fitting task from Phase 3. Implement each encoding yourself in PyTorch and compare them:

| Encoding | Use in NRC | Implement |
|---|---|---|
| None (raw input) | — | Baseline |
| Frequency (sin/cos or triangle wave) | Position (in the original paper) | `encode(x) = [sin(2^k π x), cos(2^k π x)]` for k = 0..L-1 |
| One-blob | Direction, normal, roughness | A Gaussian kernel on k bins |
| Multiresolution hash grid | Position (in later versions and the SDK) | 16 levels, a hash table, trilinear interpolation |

Then install `tiny-cuda-nn` with its PyTorch bindings (`tinycudann`). Run the `mlp_learning_an_image` sample, and compare it with your hash grid.

**Done when:** You make a table with PSNR (image quality in dB) and training time for each encoding. The hash grid gives more than 30 dB on a 1024×1024 image in less than 60 seconds.

---

## Phase 5: Noisy targets and online training (Week 9)

NRC has two problems that normal NN tasks do not have:
1. Its training targets are noisy, because they are 1-sample Monte Carlo estimates.
2. The scene changes, so the network must keep learning during rendering.

**Study:** Noise2Noise (Lehtinen et al. 2018), and NRC paper section 5 (training).

**The loss that NRC uses (relative L2):**

$$
\mathcal{L} = \frac{1}{N} \sum_{i=1}^{N} \frac{\left(\hat{L}_i - L_i\right)^2}{\operatorname{sg}\!\left(\hat{L}_i\right)^2 + \epsilon}
$$

where:
- $\mathcal{L}$ is the loss value that the optimizer makes smaller
- $N$ is the number of training records in the batch
- $\hat{L}_i$ is the radiance that the network predicts for record $i$ (RGB)
- $L_i$ is the noisy Monte Carlo radiance target for record $i$ (RGB)
- $\operatorname{sg}(\cdot)$ is "stop gradient": the value is used, but no gradient goes through it (in PyTorch, `.detach()`)
- $\epsilon$ is a small constant that prevents division by zero (for example, 0.01)

Division by the prediction makes dark and bright regions equally important. This is the same idea as relative error in HDR rendering.

**Do**
1. **Noisy targets:** Add strong zero-mean noise to the target image for each training step. Train with MSE and then with relative L2. Check that the network learns the clean mean.
2. **Online training:** Change the target image slowly over time, for example by rotating the hue. Run only 4 training steps per "frame". Measure how fast the network follows the change.
3. **EMA weights:** Keep an exponential moving average of the weights, and use it for inference. Compare the flicker with and without EMA.

**Done when:** You can show 3 plots: noise robustness, tracking speed, and less flicker with EMA.

---

## Phase 6: A path tracer that records training data (Weeks 10–11)

**Study:** PBRT v4, chapters 4 and 13 (radiometry and path tracing). Use the Ray Tracing in One Weekend series only if you need a refresh.

**Do:** Write a GPU path tracer in Python with Warp (`wp.Mesh`, `wp.mesh_query_ray`). If you already have a C++ tracer, use it and dump the data to binary files.

1. **Scenes:** a Cornell box, then one scene with many indirect bounces, for example Sponza or a room lit through a door.
2. **Materials:** Lambert diffuse plus one glossy BRDF (GGX).
3. **Next-event estimation** (direct light sampling).
4. **For each path vertex, record:** position, outgoing direction, normal, roughness, diffuse albedo, and specular albedo. These are the NRC inputs.
5. **Compute targets backward along each path.** At each vertex, the radiance is the emitted light plus the throughput-weighted radiance from the next vertex.
6. Render a reference image at 4096 spp and save it as EXR.

**Done when:** The reference image is converged. A test shows that your backward radiance at the first vertex matches the pixel value.

---

## Phase 7: An offline radiance cache (Weeks 12–13)

First make the cache work **without** the real-time and online parts. This isolates the bugs.

**Do**
1. Render 64 spp and dump all path vertices with their targets (millions of records).
2. Train the Phase 4 network (hash grid for position, one-blob for direction/normal/roughness) with the relative L2 loss.
3. **Reflectance factorization:** The network predicts radiance divided by (diffuse albedo + specular albedo). Multiply the network output by that sum at the end. This makes the learning task easier.
4. **Visualize the cache:** At the primary hit, show only the cache output. Compare it with the reference.
5. **Use the cache:** Trace 1 bounce, then end the path with a cache query. Compare the error and time with full path tracing.

**Done when:** The visualized cache looks like a smooth version of the reference. At 1 spp, cache-terminated paths have lower relMSE than full paths.

---

## Phase 8: Full online NRC in PyTorch (Weeks 14–16)

Now implement the paper's algorithm. Use paper section 4 (algorithm) and section 5 (training) as the specification.

**Do, for each frame:**
1. **Render paths:** Trace from each pixel. End each path when its **path spread** is larger than a threshold relative to the spread at the primary hit (paper, path termination heuristic). Query the cache at the last vertex.
2. **Training paths:** Select a sparse subset of pixels (a few percent). Extend these paths with a longer **training suffix**.
3. **Self-training:** At the end of each training suffix, add the cache prediction to the target. This lets the cache learn many bounces from short paths.
4. **Unbiased paths:** Do not end a small fraction of training paths (about 1 in 16) in the cache. This stops cache error from building up through self-training.
5. **Train:** Collect about 2^16 records, split them into 4 batches, and do 4 Adam steps.
6. **Infer:** Use the EMA weights.
7. **Dynamic test:** Move the light or an object at frame 100.

**Done when:**
- At 1 spp and a similar frame time, relMSE with NRC is lower than relMSE without NRC.
- After the scene changes, the error goes back to the steady level within about 30 frames.
- No energy leaks through walls. If it does, check the hash grid resolution.

---

## Phase 9: Real-time C++/CUDA version (Weeks 17–20)

**Study**
- The `tiny-cuda-nn` source: `fully_fused_mlp.cu`, `grid.h`, and the `samples/` folder
- The OptiX SDK samples, or use DX12/Vulkan ray tracing if you know them
- NRC paper section 6 (fully fused networks and performance)

**Do**
1. Move the tracer to OptiX, or to your own CUDA/DXR/Vulkan RT engine.
2. Connect `tiny-cuda-nn` through its C++ API: a hash grid plus a `FullyFusedMLP` network, fp16, and the Adam optimizer.
3. Keep all data on the GPU. Do not copy to the CPU in the frame loop.
4. Profile with Nsight Systems and Nsight Compute.
5. Measure the time for the update pass (training) and the query pass (inference) separately.

**Done when:** At 1920×1080, NRC training plus inference takes less than about 5 ms on your GPU. The paper reports about 2.6 ms on an RTX 3090.

---

## Phase 10: Compare with production code (Weeks 21–22)

**Do**
1. Build the RTXGI v2 SDK sample and run it.
2. Read `NrcGuide.md`. Make a table: your design compared with the SDK for inputs, encodings, the training budget, the termination rule, and resolution handling.
3. Run SHaRC (a hash cache with no NN) on the same scene. Compare quality and cost. This shows what the neural network really adds.
4. **Optional:** Look at RTX Neural Shaders (RTXNS) and Slang cooperative vectors. They run NN inference inside a shader and do not need CUDA.

**Done when:** You can write a 1-page report: what NRC does well, where it fails, and what you would change.

---

## Optional extensions

- **Neural Control Variates** (Müller et al. 2020): uses the cache in an unbiased way.
- **Neural Parametric Mixtures for Path Guiding** (Dong et al. 2023): an NN that learns sampling directions, not radiance.

---

## Summary timeline

| Weeks | Phase | Output |
|---|---|---|
| 1 | 0. Setup | Environment and glossary |
| 2–3 | 1. micrograd | Autograd engine |
| 4 | 2. NumPy regression | Coordinate MLP |
| 5–6 | 3. PyTorch | Training loop and diagnostics |
| 7–8 | 4. Encodings | Hash grid, one-blob, PSNR table |
| 9 | 5. Noisy and online training | Relative L2 loss, EMA |
| 10–11 | 6. Path tracer | Training-data recorder |
| 12–13 | 7. Offline cache | Cache that works on dumped data |
| 14–16 | 8. Online NRC | Full algorithm in Python |
| 17–20 | 9. Real time | C++/CUDA, tiny-cuda-nn, < 5 ms |
| 21–22 | 10. Production comparison | RTXGI and SHaRC report |

**Shortest path (about 12 weeks):** Do Phases 1, 3, 4, 5, 7, and 8. Use `tinycudann` from Phase 4 forward, and do not write the encodings yourself.

**Important rule:** Do not start Phase 8 before Phase 7 works. Most NRC bugs come from wrong targets or wrong encodings, not from the online loop. Phase 7 finds those bugs in a simpler setup.

I can also save this plan as a Markdown file, or make the starter code for Phase 2 (the NumPy coordinate MLP).