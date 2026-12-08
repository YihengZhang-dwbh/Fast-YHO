# Fast-YHO

Fast-YHO is a PyTorch optimizer for linear weight matrices. It uses the second moment of the layer inputs to redistribute a fixed update budget across feature directions. The input whitening backend and refresh interval are configurable at both zero and positive signal scales.

## Animated demos

### The paper's S-shaped valley

Five update rules start from the same two sample outputs, with update RMS fixed at 0.003125 and gradient averaging at 0.9. The 3D, overhead, and loss panels stop at update 1,960, when exact YHO first places both samples inside the target disk. Fast YHO and Muon reach the disk at updates 1,995 and 2,546 in the full run.

![Three synchronized views of the paper's S-shaped valley experiment](docs/animations/s-valley-paper.gif)

<details>
<summary>Full 10,000-update replay of the earlier S-shaped valley</summary>

This earlier experiment uses the same start, RMS, and gradient averaging on a steeper valley floor. Exact YHO, Fast YHO, and Muon first reach the target disk at updates 1,933, 1,940, and 2,533, respectively. The replay shows how the sample outputs move near the target over the full run.

![Full S-shaped valley replay with overhead views and training loss](docs/animations/s-valley-full-replay.gif)

</details>

<details>
<summary>S-shaped valley at a larger fixed update RMS</summary>

At RMS 0.025 and gradient averaging 0.9, Fast YHO and exact YHO move both samples past the bend at updates 189 and 346. Muon stays before the bend over 10,000 updates. Mean loss over the final 100 updates is 0.0365 for Fast YHO, 0.0763 for exact YHO, and 0.3642 for Muon.

![S-shaped valley comparison at the larger common update RMS](docs/animations/s-valley-larger-step.gif)

</details>

## Quick start

With PyTorch installed, run these commands from the repository root.

~~~bash
python -m pip install -e . --no-build-isolation
python example.py
python -m unittest discover -s tests -v
~~~

For an existing model that calls its `nn.Linear` modules normally, pass the whole model and wrap its usual forward call in `capture_inputs()`. Keep backward outside the context so activation checkpointing counts each input batch once.

~~~python
from fast_yho import FastYHO

optimizer = FastYHO(model, lr=1e-3, rms=0.2, epsilon=0.025, delta=0,
                    momentum=0.95, covariance_decay=0.98,
                    whitening_backend="cholesky", refresh_every=32)
print(optimizer.selected_layer_names)
optimizer.zero_grad()
with optimizer.capture_inputs():
    prediction = model(inputs)
loss = loss_fn(prediction, targets)
loss.backward()
optimizer.step()
~~~

**What gets captured?** With `epsilon < 1`, temporary module hooks read each input batch and immediately accumulate its Gram matrix and token count. The optimizer keeps the input second-moment EMA across steps and caches a whitening factor when the backend uses one. With `epsilon=1`, you can omit the capture context entirely. A direct `F.linear` call or a fused projection that bypasses the registered module also bypasses its hook. To use input whitening there, route the projection through the module or integrate Gram collection at the operator's input.

Fast-YHO updates the supplied linear weights. Put biases, normalization parameters and embeddings in a separate optimizer when they are trainable. The executable example shows the partition.

**Shared inputs.** With `FastYHO(model, ...)`, calls such as `q_proj(x)`, `k_proj(x)` and `v_proj(x)` compute the batch Gram once. If their input histories, update participation and options agree, they share one Gram EMA and one cached whitening factor. Each weight keeps its own gradient momentum and update. In cross-attention, `q_proj(query)`, `k_proj(context)` and `v_proj(context)` share statistics only for K and V when the query and context are distinct. If previously shared projections receive different inputs, they continue from their common history separately. Checkpoints preserve this ownership across restarts.

Detection uses the same tensor object and mutation version within a captured forward. Separate views, copies, and tensors without a version counter are collected independently. For custom code that recreates equivalent views, the explicit module-list interface still accepts a tuple such as `[(q_proj, k_proj, v_proj), out_proj]` when all members always see the same inputs.

**Selecting layers.** Discovery selects trainable Linear weights and requires FP32 master weights. It skips modules named `head` or `lm_head` (including their descendants) and weights tied across distinct modules, such as an embedding and its output projection. Use `exclude=("classifier", "blocks.0", "*.k_proj")` for additional exclusions. Patterns match case-sensitive module paths from `model.named_modules()`; matching a parent skips its subtree. A reused module is selected once and captures every call. Inspect `optimizer.selected_layer_names` before training. Architectures with differently named output heads can exclude those names explicitly.

## Choosing the averaging and whitening settings

| Argument | Meaning |
| --- | --- |
| `momentum` | Gradient momentum coefficient in [0, 1), default 0.95. Zero uses the current gradient. |
| `covariance_decay` | Input second-moment EMA decay in [0, 1), default 0.98. Zero uses the current batch Gram. |
| `whitening_backend` | Choose `"cholesky"` for a triangular factor or `"ns"` for a symmetric FP32 Newton–Schulz inverse root. Both accept any positive refresh interval. |
| `refresh_every` | Number of active updates per factor refresh. For 32, refresh on updates 1, 33, 65, … while updating the input EMA every active step. |

With the default `"auto"`, zero signal scale uses Cholesky and defaults to 32 steps. Positive signal scale defaults to the original batched direct NS action every step. Requesting an interval greater than one selects cached NS at positive scale. An explicit backend always selects its factor-based implementation. When `epsilon=1`, the metric is isotropic and no input factor is needed.

## What is computed

For input rows $X$, the input statistic is $X^\top X/N$. Microbatches between optimizer steps are weighted by token count. The default metric mixes the Frobenius-normalized moving second moment with $I/\sqrt n$, with weights $1-\epsilon$ and $\epsilon$. The default EMA decay is 0.98. Each nonzero direction is rescaled to the requested RMS before multiplication by the learning rate. Decoupled weight decay, if enabled, is applied separately.

* **Zero signal scale** (`delta=0`). At the first active update and every `refresh_every` active updates thereafter, compute and cache a whitening factor $F$ of the regularized metric $B$. Cholesky gives $F=L^{-\top}$ from $B=LL^\top$, and NS approximates $F=B^{-1/2}$. The direction is proportional to $\mathrm{polar}_5(MF)F^\top$, using Muon's five-step BF16 polar polynomial. The input EMA still advances on reuse steps. Set `refresh_every=1` for a fresh factor each step. With `epsilon=1` the code skips whitening and directly computes the BF16 Muon direction. Set `tf32_outer=False` for strict FP32 outer products on CUDA. TF32 is disabled inside the matrix-function calculation.
* **Positive signal scale** (`delta>0`). Equal-shaped weights are batched. FP32 Newton–Schulz iterations approximate the inverse and inverse-root actions, using the smaller side for tall matrices. The target direction is proportional to $(C+\delta^2\|C\|_F I)^{-1/2}MB^{-1}$, where $C=MB^{-1}M^\top$. Here `delta` is dimensionless. With a cached factor, the input inverse action uses $(MF)F^\top$ from the last refresh. The signal-side inverse-root action uses the current momentum on every step. The reported TinyGPT setting uses `epsilon=0.65, delta=0.02, mix="equal-fro"`. Finite-precision iterations approximate the ideal matrix function.

With momentum $\mu$, the signal is $M=g+\mu v$, where $v\leftarrow\mu v+g$. With `momentum=0` the signal is the current gradient. The implementation accepts $0<\epsilon\le1$.

## Training integration

For gradient accumulation, call `zero_grad()` once before the accumulation window, capture each microbatch forward, then call `step()` once after backward and any gradient unscaling. Save both model and optimizer state after a completed optimizer step. Restore the same groups in the same order with `load_state_dict()`. Optimizer state includes momentum, Gram EMAs, cached factors and refresh counters. Each group stores dense matrices of input width squared. The implementation targets single-device training. Distributed runs would need a defined aggregation rule for input statistics.

## Performance context

The research training harness measured 153.87 ms/update for positive-scale Fast-YHO and 143.52 ms for Muon on a 24-block TinyGPT on an L20 (1.072×). A separate dense 4B H100 NVL test with zero signal scale and a 32-step Cholesky cache averaged 2620.67 vs 2179.57 ms over 64 updates (1.202×), including refreshes. These are different model/backend comparisons. End-to-end GPU timing of this standalone package is pending.

In the 5,000-update TinyGPT comparison (seed 42), mean training loss over the final 500 updates was 0.25467 for Fast-YHO and 0.27290 for Muon. The 64-update 4B run supplied a timing comparison only.

## Credits

The BF16 polar iteration uses the Muon polynomial from [Muon](https://github.com/KellerJordan/Muon), also used in [Moonlight](https://github.com/MoonshotAI/Moonlight). See [third-party notices](THIRD_PARTY_NOTICES.md).

## License

Fast-YHO is released under the [MIT License](LICENSE).
