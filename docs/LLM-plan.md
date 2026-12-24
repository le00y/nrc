**Main path:** Karpathy, then Stanford CS336. I checked the current status of the main resources on 14 Dec 2026:

- Karpathy now marks **nanoGPT** as deprecated. Use **nanochat**, his newer project that covers the full pipeline, from tokenizer to chat model.
- **Stanford CS336 (Spring 2026)** has public lectures and 5 assignments. Each assignment has automated tests.

**Time:** About 6–8 months at 10–15 hours per week.
**Hardware:** A laptop or free Colab is enough for Phases 1–6. Phases 7 and later need a rented GPU.

---

## How to work in each phase

1. Watch the lecture once without code.
2. Watch it again and type all the code yourself. Do not copy and paste.
3. Open a blank file and write the code again without the video. This step gives most of the learning.
4. Change one item, for example the learning rate or the layer size. Guess the result first, then run it.
5. Write 5 lines in `NOTES.md`: what you built, what broke, and what you learned.

Put all the work in one Git repo, with one folder for each phase: `01-micrograd/`, `02-mlp-numpy/`, and so on.

---

## Core resources

| Source | Resource | Use |
|---|---|---|
| Karpathy | [Neural Networks: Zero to Hero](https://karpathy.ai/zero-to-hero.html) ([repo](https://github.com/karpathy/nn-zero-to-hero)) | Main video path |
| Karpathy | [micrograd](https://github.com/karpathy/micrograd), [makemore](https://github.com/karpathy/makemore), [minbpe](https://github.com/karpathy/minbpe), [build-nanogpt](https://github.com/karpathy/build-nanogpt), [llm.c](https://github.com/karpathy/llm.c), [nanochat](https://github.com/karpathy/nanochat) | Code to reproduce |
| 3Blue1Brown | [Neural Networks series](https://www.3blue1brown.com/topics/neural-networks) | Visual intuition |
| Stanford | [CS231n](https://cs231n.github.io/) | Backprop and NumPy assignments |
| Stanford | [CS224N](https://web.stanford.edu/class/cs224n/) | NLP, RNNs, attention |
| Stanford | [CS336: Language Modeling from Scratch](https://cs336.stanford.edu/) | **Main university LLM course** |
| Harvard NLP | [The Annotated Transformer](https://nlp.seas.harvard.edu/annotated-transformer/) | Transformer, line by line |
| UMich | [EECS 498-007 (Justin Johnson)](https://web.eecs.umich.edu/~justincj/teaching/eecs498/) | Alternative to CS231n |
| Book (free) | [Understanding Deep Learning (Prince)](https://udlbook.github.io/udlbook/) | Theory reference |
| Book + code | [Raschka, LLMs-from-scratch](https://github.com/rasbt/LLMs-from-scratch) | Second view of GPT, finetuning, Llama/Qwen code |
| Blog | [Lilian Weng](https://lilianweng.github.io/) | Deep topic reviews |

---

## Phase 0: Orientation and math (Week 1)

**Study**
- Karpathy, *Deep Dive into LLMs like ChatGPT* (YouTube, 3.5 hours). This gives you the full map before you start.
- 3Blue1Brown, *Essence of Linear Algebra*, chapters 1–7, and *Essence of Calculus*, chapters 1–4.

**Do**
- Write matrix multiply in pure Python. Compare the result with `numpy @`.
- Write a numerical derivative function, `(f(x+h) - f(x-h)) / 2h`. Test it on 3 functions.

**Done when:** You can explain the chain rule with one example.

---

## Phase 1: Backpropagation with micrograd (Weeks 2–3)

**Study:** Zero to Hero, lecture 1 (*Building micrograd*). Read the CS231n notes *Optimization* and *Backpropagation, Intuitions*.

**Do**
1. Build the `Value` class with `+`, `*`, `tanh`, and `backward()`.
2. Add `exp`, `pow`, `relu`, `-`, and `/` yourself.
3. Write a test that compares your gradients with PyTorch for 5 random expressions.
4. Build `Neuron`, `Layer`, and `MLP`. Train a 2-layer MLP on `sklearn.datasets.make_moons`. Plot the decision boundary.

**Done when:** Your gradients match PyTorch to 1e-6, and moons accuracy is 100%.

---

## Phase 2: A manual MLP in NumPy (Week 4)

**Study:** The CS231n Assignment 1 and 2 notebooks: two-layer net, softmax, and fully connected nets.

**Do**
1. Write an MLP for MNIST in NumPy only, with no autograd.
2. Write the forward and backward pass for each layer by hand: linear, ReLU, and softmax cross-entropy.
3. Add a gradient check against numerical gradients.
4. Add SGD with momentum, then Adam. Compare the loss curves.

**Done when:** Test accuracy is at least 97%, and the gradient check passes.

---

## Phase 3: Language modeling with makemore (Weeks 5–8)

**Study:** Zero to Hero, lectures 2–6.

| Lecture | Build | Paper to read |
|---|---|---|
| 2. Bigram | Count model, then a neural bigram model | — |
| 3. MLP | Character MLP with embeddings | Bengio et al. 2003, *A Neural Probabilistic Language Model* |
| 4. Activations and BatchNorm | Diagnostic plots, BatchNorm | Ioffe & Szegedy 2015; He et al. 2015 (initialization) |
| 5. Backprop Ninja | Manual backward pass through the full MLP | — |
| 6. WaveNet | Hierarchical model | van den Oord et al. 2016 |

**Do (extra)**
- Do all the exercises in the video descriptions.
- Train on a new dataset, for example city names or Pokémon names.
- Read [*The Unreasonable Effectiveness of RNNs*](https://karpathy.github.io/2015/05/21/rnn-effectiveness/). Write a char-RNN from [min-char-rnn.py](https://gist.github.com/karpathy/d4dee566867f8291f086), then add an LSTM in PyTorch.

**Done when:** The validation loss on names is ≤ 2.0, and the Backprop Ninja gradients match PyTorch exactly.

---

## Phase 4: PyTorch fluency and attention before Transformers (Weeks 9–10)

**Study:** CS224N lectures on RNNs, seq2seq, and attention. Use [d2l.ai](https://d2l.ai/) chapters 9–11 for reference.

**Do**
1. Do CS224N Assignment 4 (NMT with attention), or write a small seq2seq model with Bahdanau attention.
2. Learn these PyTorch tools: `nn.Module`, `DataLoader`, `torch.compile`, mixed precision (`autocast`), checkpoints, and `wandb` or TensorBoard logging.

**Done when:** You can write a full training loop from a blank file in 15 minutes.

---

## Phase 5: Build GPT (Weeks 11–12)

**Study**
- Zero to Hero, lecture 7 (*Let's build GPT*).
- *Attention Is All You Need* (Vaswani et al. 2017), with The Annotated Transformer next to it.
- 3Blue1Brown, Neural Networks chapters 5–7 (Transformers and attention).

**Do**
1. Build a GPT for Tiny Shakespeare, following the video.
2. Write it again from a blank file. Do not use `nn.MultiheadAttention`.
3. Add a test: changing a future token must not change the logits at an earlier position. This proves the causal mask works.
4. Do ablations, one change at a time: remove the residual connections, remove LayerNorm, change the number of heads. Record the validation loss for each change.

**Done when:** The validation loss is about 1.5 or less, and the generated text looks like Shakespeare.

---

## Phase 6: Tokenization (Week 13)

**Study:** Zero to Hero, lecture 8 (*Let's build the GPT Tokenizer*).

**Do:** Follow [`minbpe/exercise.md`](https://github.com/karpathy/minbpe/blob/master/exercise.md) step by step:
1. `BasicTokenizer`: train, encode, decode.
2. `RegexTokenizer`: GPT-4 split pattern and special tokens.
3. Load the GPT-4 merges from `tiktoken` and match its output exactly.

**Done when:** Your `encode()` output is the same as `tiktoken` for `cl100k_base` on 100 random texts.

---

## Phase 7: Reproduce GPT-2 124M (Weeks 14–16)

**Study**
- Zero to Hero, lecture 9 (*Let's reproduce GPT-2 (124M)*).
- The GPT-2 paper (2019) and the GPT-3 paper (2020).

**Do**
1. Load the Hugging Face GPT-2 weights into your own model class. Check that the logits match.
2. Add the speed-ups one by one and measure tokens per second after each: TF32, bf16, `torch.compile`, FlashAttention (`scaled_dot_product_attention`), vocab size 50304, and fused AdamW.
3. Add DDP (multi-GPU training).
4. Train on FineWeb-Edu and evaluate with HellaSwag.

**Compute**
- **Cheap option:** 1 GPU, 1–2B tokens.
- **Full option:** 8×H100 for about 2 hours (rent from RunPod, Lambda, or vast.ai).

**Done when:** Your HellaSwag score is better than or equal to the original GPT-2 124M score (about 29.5%).

**Optional:** Read [llm.c](https://github.com/karpathy/llm.c) `train_gpt2.c` to see the same model in plain C and CUDA.

---

## Phase 8: Modern LLM architecture with CS336 Assignment 1 (Weeks 17–19)

**Study:** CS336 lectures 1–4. Read the LLaMA paper and the RoFormer (RoPE) paper.

**Do:** Clone [`stanford-cs336/assignment1-basics`](https://github.com/stanford-cs336/assignment1-basics). Implement these parts without high-level PyTorch modules:
- A fast byte-level BPE tokenizer
- RMSNorm, RoPE, SwiGLU, and causal multi-head attention
- Cross-entropy, AdamW, a cosine learning-rate schedule, and gradient clipping
- Train on TinyStories, then on OpenWebText

**Extra:** Add a KV cache and Grouped-Query Attention. Measure the generation speed before and after. Use Raschka's `LLMs-from-scratch` Llama 3 and Qwen3 notebooks to check your design.

**Done when:** All `pytest` tests pass, and your TinyStories model writes coherent stories.

---

## Phase 9: GPU systems with CS336 Assignment 2 (Weeks 20–22)

**Study:** CS336 lectures 5–8, the FlashAttention 1 and 2 papers, and the [GPU MODE lectures](https://github.com/gpu-mode/lectures).

**Do**
1. Profile your Assignment 1 model with the PyTorch profiler and `nsys`.
2. Write FlashAttention-2 in Triton (forward and backward pass).
3. Implement DDP with gradient bucketing, and ZeRO-1 optimizer state sharding.

**Done when:** Your Triton kernel is faster than naive attention, and it uses less memory at sequence length 4k.

**Note:** This phase is optional if you only want to understand models. It is necessary if you want a job in LLM training.

---

## Phase 10: Scaling laws and data with CS336 Assignments 3–4 (Weeks 23–25)

**Study:** Kaplan et al. 2020, Chinchilla (Hoffmann et al. 2022), the FineWeb paper, and CS336 lectures 9–14.

**Do**
- **A3:** Fit a scaling law and predict the best model size for a fixed compute budget.
- **A4:** Process raw Common Crawl: HTML extraction, quality filter, PII masking, and MinHash deduplication.
- **Own experiment:** Train 5 small models (1M–50M parameters) on your Phase 8 code. Plot loss against compute and fit a power law.

**Done when:** Your prediction for a 6th model size is within 5% of the real loss.

---

## Phase 11: Post-training with SFT, DPO, and GRPO, CS336 Assignment 5 (Weeks 26–28)

**Study:** InstructGPT (2022), DPO (Rafailov et al. 2023), DeepSeekMath (the GRPO paper), DeepSeek-R1 (2025), and CS336 lectures 15–16.

**Do**
1. **SFT:** Finetune a small open model (for example Qwen-0.5B) on math reasoning data. Write the loss mask for prompt tokens yourself.
2. **GRPO:** Implement a verifiable reward (the answer is correct or not) and the group-relative advantage. Train on GSM8K or MATH.
3. **DPO:** Write the DPO loss from the paper. Compare your result with Hugging Face `trl`.

**Done when:** GRPO gives better math accuracy than SFT alone. Record the numbers in `NOTES.md`.

---

## Phase 12: Capstone with nanochat (Weeks 29–32)

**Study:** Read all of [nanochat](https://github.com/karpathy/nanochat): tokenizer, pretraining, midtraining, SFT, RL, evaluation, and the web UI.

**Do**
1. Run `speedrun.sh` on 8×H100. The README says it takes about 2 hours and costs about $48 for a GPT-2-class chat model.
2. Replace one nanochat part with your own code: your BPE tokenizer, your attention, or your GRPO.
3. Make one change of your own, for example a new dataset, a different learning-rate schedule, or a different number of layers. Compare the CORE score with the baseline.
4. **Optional:** Look at [autoresearch](https://github.com/karpathy/autoresearch). It is an agent loop that edits `train.py`, trains for 5 minutes, and then keeps or reverts the change.

**Done when:** You chat with a model that you trained from zero, and you can explain each line of the pipeline.

---

## Summary timeline

| Weeks | Phase | Main output |
|---|---|---|
| 1 | 0. Orientation | Math refresh |
| 2–3 | 1. micrograd | Autograd engine |
| 4 | 2. NumPy MLP | MNIST at 97% or more |
| 5–8 | 3. makemore | Char-level language models |
| 9–10 | 4. Attention | seq2seq with attention |
| 11–12 | 5. GPT | Shakespeare GPT |
| 13 | 6. Tokenizer | GPT-4-compatible BPE |
| 14–16 | 7. GPT-2 | 124M reproduction |
| 17–19 | 8. CS336 A1 | Modern Transformer (Llama style) |
| 20–22 | 9. CS336 A2 | Triton FlashAttention, DDP |
| 23–25 | 10. CS336 A3–A4 | Scaling laws, data pipeline |
| 26–28 | 11. CS336 A5 | SFT, DPO, GRPO |
| 29–32 | 12. nanochat | Your own ChatGPT |

**Shortest path:** If you have little time, do Phases 1, 3, 5, 6, 7, and 12 only. This is the Karpathy core path, about 12–14 weeks.

I can also save this plan as a Markdown file, or make the folder structure and starter files for Phase 1.

