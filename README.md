# Fast YHO · Output-Space Descent Shaping

[The Nature of Optimization in Deep Learning](https://arxiv.org/abs/2612.12284) · [PDF](https://arxiv.org/pdf/2612.12284) · [Interactive article](https://osds-research.github.io/) · [Training recipes](experiments/README.md) · [Citation](#citation)

**When stability limits the length of a training step, where should that step go?** In a steep valley, the largest movements can reverse on the next update. A much smaller movement along the valley floor can keep accumulating. An optimizer that follows the strongest signal at each step can therefore make little progress over many steps.

**Output-Space Descent Shaping (OSDS)** asks how much descent a step protects in each output direction before we know which directions will persist. **Fast YHO** is the PyTorch optimizer we derive from that principle for linear weight matrices.

![Five optimizers traversing the same S-shaped valley, with synchronized 3D, overhead and training-loss views](docs/animations/s-valley-paper-warm-walls.gif)

The five methods start at the same two sample outputs with update RMS 0.003125 and momentum 0.9. The animation stops when **exact YHO** reaches the target at step 1,960. In the full run **Fast YHO** reaches it at 1,995 and **Muon** at 2,546. [Replay the experiment](https://osds-research.github.io/#canyon-lab)

## What OSDS optimizes

For a linear layer, put one input per column of $X$. A weight step $W \leftarrow W-\eta U$ moves the batch outputs by $-\eta UX$. Two steps of the same weight RMS can move those outputs very differently.

1. **Measure signed descent.** Project the output movement onto a direction $h$ and take its inner product with the negative loss gradient on that same axis. A large movement can point uphill.
2. **Set a common reference.** One shared update sets the reference descent on every identifiable output axis. The relative descent floor $Z_{\mathrm{YH},\phi}$ is the smallest ratio of signed descent to reference descent across these axes. Keep the gradient, reference and step budget fixed when comparing candidates.
3. **Allocate the step.** Exact YHO maximizes that worst-axis ratio. With isotropic inputs and zero signal scale, the unique optimum is exact Muon. With anisotropic inputs, the input second moment determines how weight motion reaches the outputs.

Fast YHO uses the normalized reference directly, skipping the Sylvester solve. At zero signal scale, let $G$ be the matrix signal and $S$ the moving average of $XX^\top/N$ for $N$ inputs of width $n$. The default metric and update are

$$
B = (1-\epsilon)\frac{S}{\lVert S\rVert_F} + \epsilon\frac{I}{\sqrt n},
\qquad B=LL^\top,\quad F=L^{-\top},
$$

$$
U_{\mathrm{fast}} \propto \operatorname{polar}(GF)F^\top.
$$

The implementation uses triangular solves, reuses $F$ across steps and approximates the polar factor with five BF16 Newton–Schulz iterations. The outer factor $F^\top$ maps the result back to weight coordinates. The final RMS normalization fixes the step budget. [Compare directions in the interactive demo](https://osds-research.github.io/#sylvester-lab)

## Results from the paper

These are training cross-entropies from the authors' research runs. Each number averages the last 500 updates of the indicated window.

For the 1.34B and 3.98B experiments, we used [OpenWebText-100K](https://huggingface.co/datasets/Elriggs/openwebtext-100k) following the [Muon training example in Moonshot AI’s Moonlight repository](https://github.com/MoonshotAI/Moonlight/blob/master/examples/toy_train.py). We split the documents using [nanoGPT’s OpenWebText protocol](https://github.com/karpathy/nanoGPT/blob/master/data/openwebtext/prepare.py) and sampled training sequences with replacement in the same order within each comparison.

| Experiment | Comparison | Muon | Fast YHO | Reduction |
| --- | --- | ---: | ---: | ---: |
| [TinyGPT](experiments/README.md#tinygpt) | 5,000 updates on TinyShakespeare | 0.272898 | **0.254669** | 0.018229 |
| [Qwen2 1.34B](experiments/README.md#qwen2-134b) | 24,000 updates from step 4,900 | 5.63735 | **5.42498** | 0.21237 |
| [3.98B decoder](experiments/README.md#398b-decoder) | 20,000 updates | 3.2296 | **2.9692** | 0.2604 |
| 3.98B decoder | 40,000 updates | 2.2837 | **1.9539** | 0.3298 |
| 3.98B decoder | 39.98 hours of training steps | 2.2837 | **2.1243** | 0.1594 |

### Qwen2 1.34B · Can a change of direction restart descent?

From **seven checkpoints on one Muon trajectory**, we continued training for 2,000 updates per branch with zero hidden momentum and matched hidden update RMS of 0.0005. Fast YHO lowered the final 500-step loss at all seven checkpoints. With the same $\epsilon=0.025$ throughout, the reduction ranged from 0.050 to 0.061 nats. [All seven comparisons](https://osds-research.github.io/#fast-yho)

In the longer run, the frozen $\epsilon=0.001$ branch had moved **13.7% farther** from the checkpoint than frozen $\epsilon=0.025$ at step 16,900, while its loss was still higher. Its sustained loss lead started at step 22,149. The table reports the separate branch that began refreshing the input factor every 32 steps at the split. [Four-way comparison](https://osds-research.github.io/assets/qwen_long_crossover.png)

### 4B · Does the lead survive the compute cost?

Both runs started from identical weights and processed 327.68 million tokens over 40,000 updates. After the cosine schedule ended at 20,000, each run resumed from its own checkpoint and optimizer state. Fast YHO trailed by 0.1506 over the first 500 updates, then led on every trailing 500-step window from **step 1,747 through 40,000**.

![Training cross-entropy over 40,000 updates, the crossover and the equal-time difference](https://osds-research.github.io/assets/moonlight_4b_40k_step_and_time.png)

Fast YHO took **45.11 hours** for all 40,000 updates on H100 NVL, versus **39.98 hours** for Muon. At the time Muon finished, Fast YHO had completed **35,484 updates** and already had lower loss. Times include sampling, forward, backward, optimizer updates and factor refreshes. [Training schedule and timing](https://osds-research.github.io/#training)

<details>
<summary>Additional timing measurements</summary>

The TinyGPT research runs on L20 averaged 153.87 ms per update for positive-scale Fast YHO and 143.52 ms for Muon. An earlier 64-update H100 NVL timing test with a 32-step Cholesky cache measured 2,620.67 ms and 2,179.57 ms respectively. The 40,000-step experiment above used a 64-step cache. These timings describe the research trainers. The standalone optimizer can have different memory and timing characteristics.

</details>

## Quick start

With [PyTorch](https://pytorch.org/) installed, run the following from the repository root.

~~~bash
python -m pip install -e . --no-build-isolation
python example.py
python -m unittest discover -s tests -v
~~~

For a single-device model with FP32 master weights using standard `nn.Linear` calls, Fast YHO discovers the eligible weights. Give the remaining trainable parameters to a separate optimizer. Here is one step with the hidden-matrix settings of the 4B run at its peak learning rate.

~~~python
import torch
from fast_yho import FastYHO

opt = FastYHO(model, lr=1e-3, rms=0.2, epsilon=0.025, delta=0,
              momentum=0.95, covariance_decay=0.98, weight_decay=0.1,
              whitening_backend="cholesky", refresh_every=64)
print(opt.selected_layer_names)
selected = {p for group in opt.param_groups for p in group["params"]}
other = [p for p in model.parameters() if p.requires_grad and p not in selected]
aux = torch.optim.AdamW(other, lr=1e-3, betas=(0.9, 0.95), weight_decay=0.1) if other else None

opt.zero_grad()
if aux:
    aux.zero_grad()
with opt.capture_inputs():
    prediction = model(inputs)
    loss = loss_fn(prediction, targets)
loss.backward()
opt.step()
if aux:
    aux.step()
~~~

The applied direction RMS is `lr * rms` per nonzero matrix update, before decoupled weight decay. The example above gives 0.0002. See [example.py](example.py) for a complete CPU or GPU example.

## Reproduce the experiments

[Training guide](experiments/README.md) · [TinyGPT](experiments/tiny.py) · [Qwen2 continuations](experiments/qwen.py) · [4B training and restart](experiments/decoder.py) · [Paired loss report](experiments/report.py)

To exercise all three training paths locally with tiny models and synthetic inputs, install the optional dependencies and run the offline checks.

~~~bash
python -m pip install -r experiments/requirements.txt
python -m experiments.check
~~~

For **Qwen2 1.34B and the 4B decoder**, rebuild the paper's OpenWebText-100K splits once and use the same directory for both runs. This CPU step downloads the pinned dataset and tokenizer, then verifies every token in order against the SHA-256 fingerprints of the original streams.

~~~bash
export DATA_DIR="$PWD/data/owt-paper"
python -m experiments.prepare --data "$DATA_DIR"
~~~

The training pool contains **212,596 complete sequences of 512 tokens**. If you used the earlier preparation script, rebuild in a fresh directory. It used source order and included all 50 validation documents. See the [split, checksums and offline verification instructions](experiments/README.md#openwebtext-100k-data).

## Optimizer settings

| Argument | Default | Effect |
| --- | --- | --- |
| `epsilon` | 0.025 | Mix the input second moment with an isotropic metric. At 1, input capture can be skipped. |
| `delta` | 0 | Signal scale. At zero with `epsilon=1`, the direction reduces to the finite five-step Muon update. |
| `momentum` | 0.95 | Gradient momentum. Set to 0 to use the current gradient. |
| `covariance_decay` | 0.98 | Input second-moment EMA decay. Set to 0 to use the current batch. |
| `rms` | 0.2 | Direction RMS before learning-rate scaling. |
| `weight_decay` | 0 | Decoupled weight decay. |
| `refresh_every` | 32 at zero scale, 1 at positive scale | Interval in active updates. The input EMA advances on every active step. |
| `whitening_backend` | `"auto"` | Factor construction via `"cholesky"` or `"ns"`. Positive scale defaults to direct matrix actions. |

<details>
<summary>Layer selection, shared inputs, microbatches and checkpoints</summary>

With `epsilon < 1`, temporary module hooks read each input batch and immediately accumulate its Gram matrix and token count. The optimizer keeps the input second-moment EMA across steps and caches a whitening factor when the backend uses one. With `epsilon=1`, you can omit the capture context entirely. A direct `F.linear` call or a fused projection that bypasses the registered module also bypasses its hook. To capture inputs there, route the projection through the module or integrate Gram collection at the operator's input.

Fast-YHO updates the supplied linear weights. Put biases, normalization parameters and embeddings in a separate optimizer when they are trainable. The executable example shows the partition.

**Shared inputs.** With `FastYHO(model, ...)`, calls such as `q_proj(x)`, `k_proj(x)` and `v_proj(x)` compute the batch Gram once. If their input histories, update participation and options agree, they share one Gram EMA and one cached whitening factor. Each weight keeps its own gradient momentum and update. In cross-attention, `q_proj(query)`, `k_proj(context)` and `v_proj(context)` share statistics only for K and V when the query and context are distinct. If previously shared projections receive different inputs, they continue from their common history separately. Checkpoints preserve this ownership across restarts.

Detection uses the same tensor object and mutation version within a captured forward. Separate views, copies, and tensors without a version counter are collected independently. For custom code that recreates equivalent views, the explicit module-list interface still accepts a tuple such as `[(q_proj, k_proj, v_proj), out_proj]` when all members always see the same inputs.

**Selecting layers.** Discovery selects trainable Linear weights and requires FP32 master weights. It skips modules named `head` or `lm_head` (including their descendants) and weights tied across distinct modules, such as an embedding and its output projection. Use `exclude=("classifier", "blocks.0", "*.k_proj")` for additional exclusions. Patterns match case-sensitive module paths from `model.named_modules()`; matching a parent skips its subtree. A reused module is selected once and captures every call. Inspect `optimizer.selected_layer_names` before training. Architectures with differently named output heads can exclude those names explicitly.

For gradient accumulation, call `zero_grad()` once before the accumulation window, capture each microbatch forward, then call `step()` once after backward and any gradient unscaling. Save both model and optimizer state after a completed optimizer step. Restore the same groups in the same order with `load_state_dict()`. Optimizer state includes momentum, Gram EMAs, cached factors and refresh counters. Each group stores dense matrices of input width squared. The implementation targets single-device training. Distributed runs would need a defined aggregation rule for input statistics.

</details>

<details>
<summary>Positive signal scale, factor caching and numerical conventions</summary>

At zero scale, `"auto"` uses Cholesky. At positive scale, `"auto"` uses direct batched Newton–Schulz actions every step. Requesting an interval greater than one selects cached NS at positive scale. An explicit backend always selects its factor-based implementation. When `epsilon=1`, the metric is isotropic and no input factor is needed.

**Positive signal scale** (`delta>0`). Equal-shaped weights are batched. FP32 Newton–Schulz iterations approximate the inverse and inverse-root actions, using the smaller side for tall matrices. The target direction is proportional to $(C+\delta^2\|C\|_F I)^{-1/2}MB^{-1}$, where $C=MB^{-1}M^\top$. Here `delta` is dimensionless. With a cached factor, the input inverse action uses $(MF)F^\top$ from the last refresh. The signal-side inverse-root action uses the current momentum on every step. The reported TinyGPT setting uses `epsilon=0.65, delta=0.02, mix="equal-fro"`. Finite-precision iterations approximate the ideal matrix function.

With momentum $\mu$, the signal is $M=g+\mu v$, where $v\leftarrow\mu v+g$. With `momentum=0` the signal is the current gradient. The implementation accepts $0<\epsilon\le1$.

</details>

## Citation

~~~bibtex
@misc{zhang2026natureoptimizationdeeplearning,
  title         = {The Nature of Optimization in Deep Learning},
  author        = {Yiheng Zhang and Kaiyan Zhao and Yiming Wang and Leong Hou U},
  year          = {2026},
  eprint        = {2612.12284},
  archivePrefix = {arXiv},
  primaryClass  = {cs.LG},
  doi           = {10.48550/arXiv.2612.12284},
  url           = {https://arxiv.org/abs/2612.12284}
}
~~~

## Credits and license

Fast YHO is released under the [MIT License](LICENSE). The polar iteration follows [Muon](https://github.com/KellerJordan/Muon) and [Moonlight](https://github.com/MoonshotAI/Moonlight). See [third-party notices](THIRD_PARTY_NOTICES.md).
