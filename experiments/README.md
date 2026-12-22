# Reproducing the language-model experiments

[Paper](https://arxiv.org/abs/2612.12284) · [Figures and interactive demos](https://osds-research.github.io/#validation) · [Optimizer API](../README.md#optimizer-settings)

These single-GPU recipes reconstruct the training protocols behind the paper. TinyGPT exercises the public optimizer. Qwen2 uses the experiment's frozen symmetric input factors. The 4B trainer streams input statistics directly into the moving average and uses the package's Cholesky and polar kernels. This avoids storing a second full set of batch Grams.

## Setup and checks

From the repository root, use a fresh Python 3.10 or 3.11 environment with a compatible PyTorch build installed. The full recipes use one visible BF16 CUDA GPU. Use the [CPU example](../example.py) if you only want to try the optimizer.

~~~bash
python -m pip install -e . --no-build-isolation
python -m pip install -r experiments/requirements.txt
python -m unittest discover -s tests -v
python -m experiments.check
~~~

The last command runs small synthetic models offline. It checks the document split and fingerprint guard, paired first losses, the shared Qwen2 fork, scheduled learning rates, the 4B cache phase across a restart and the comparison windows. For the CUDA check run `CUDA_VISIBLE_DEVICES=0 python -m experiments.check --device cuda`. The short runs do not estimate training quality or full-size memory.

**Choose one recipe at a time.** The Linux launcher checks the selected GPU with the small suite before full training. Each optimizer runs to completion before the next starts. Each command needs a fresh output directory. No device is selected automatically. For individual runs see `python -m experiments.run --help`. Use `--smoke` for small synthetic inputs and `--full` for the paper budget.

For a fresh Linux checkout with CUDA PyTorch installed, the following block verifies the sources and runs the TinyGPT pair. The launcher first runs the small CUDA suite. It requires matching starts, finite losses, correct fork and refresh steps, and relative RMS errors at most 0.00001 on the Qwen2 and decoder checks. A failure stops the launch. Full runs use one GPU sequentially.

~~~bash
(
  set -euo pipefail
  md5sum -c experiments/MD5SUMS
  python -m pip install -e . --no-build-isolation
  python -m pip install -r experiments/requirements.txt
  export CUDA_VISIBLE_DEVICES=0
  bash experiments/reproduce.sh tiny "runs/tiny-$(date -u +%Y%m%dT%H%M%SZ)" &
  wait "$!"
)
~~~

## TinyGPT

~~~bash
CUDA_VISIBLE_DEVICES=0 bash experiments/reproduce.sh tiny runs/tiny
~~~

The first full run downloads [TinyShakespeare](https://github.com/karpathy/char-rnn/tree/master/data/tinyshakespeare) to `data/tinyshakespeare.txt`. For offline use put that file in place first. The character vocabulary is sorted and the training split is the first 90% of the text. Each update draws 64 contiguous contexts of length 128 using seed 42 plus the update number.

[TinyGPT](model.py) has 24 layers, width 256, four heads and tied token and output weights. [The trainer](tiny.py) compares five-step BF16 Muon and positive-scale Fast YHO with $\epsilon=0.65$ and $\delta_{\rm run}=0.020$, the setting selected in the paper's grid. Both use momentum 0.95, hidden update RMS 0.0005 and AdamW on the remaining parameters with learning rate 0.001, betas (0.9, 0.95) and no weight decay. The paper reports **0.272898** and **0.254669** respectively over the last 500 of 5,000 training batches.

## OpenWebText-100K data

We followed [Moonlight’s Muon training example](https://github.com/MoonshotAI/Moonlight/blob/master/examples/toy_train.py) for the dataset, Qwen2.5-0.5B tokenizer and 512-token sequence length. We used [nanoGPT’s OpenWebText split](https://github.com/karpathy/nanoGPT/blob/master/data/openwebtext/prepare.py) to shuffle the documents with seed 2357 and hold out 0.05% for validation.

Run [prepare.py](prepare.py) once on CPU after setup. Keep `DATA_DIR` exported in the shell used for the Qwen2 and 4B commands below. The script downloads the source text and tokenizer files, checks both complete token streams against the original fingerprints, then writes and reloads both files. It refuses to overwrite existing data.

~~~bash
export DATA_DIR="$PWD/data/owt-paper"
python -m experiments.prepare --data "$DATA_DIR"
~~~

**Upgrading from the earlier script.** Choose a fresh directory. The previous script took a prefix in source order that included all 50 original validation documents. Keep earlier runs separate from paper reproductions. The paper runs used the split below.

**Document order.** We reproduced both archived streams with [Elriggs/openwebtext-100k at 2b7bfd9](https://huggingface.co/datasets/Elriggs/openwebtext-100k/tree/2b7bfd980d5227806de62ac735f40712a4881273) and the [Qwen2.5-0.5B tokenizer at 060db64](https://huggingface.co/Qwen/Qwen2.5-0.5B/tree/060db6499f32faf8b98477b0a26969ef7d8b9987). The first 50 indices of `np.random.default_rng(2357).permutation(100000)` select validation documents. The remaining 99,950 select training documents. Each document is tokenized independently. Within each split, the script concatenates the IDs in permutation order without inserting separators.

| File | Documents | Token IDs | Complete 512-token sequences | Unused tail |
| --- | ---: | ---: | ---: | ---: |
| `openwebtext-100k_train.bin` | 99,950 | 108,849,244 | 212,596 | 92 |
| `openwebtext-100k_val.bin` | 50 | 94,329 | 184 | 121 |

**Offline verification.** For a trusted pair of existing files, set `DATA_DIR` to their directory and run the following command. Both splits must print `Verified`. The checksums cover all IDs including the tails, encoded as contiguous little-endian int32 values. This allows the original Python lists and rebuilt PyTorch tensors to have different file hashes.

~~~bash
python -m experiments.prepare --data "$DATA_DIR" --verify-only
~~~

| Split | SHA-256 of ordered token IDs |
| --- | --- |
| Train | `741cea283ca15ff96d4a472d72a6ccc2e8d53c7669c8a49a96b4bf676fdacc51` |
| Validation | `7c12269e582940276b1c3be2921caee36c6cc18dc1179cd83e4ea499dc57a110` |

To rebuild offline, add `--source /path/to/source` to the build command. Put `train-00000-of-00001-10a4de027237eace.parquet` in that directory and the pinned tokenizer files in its `Qwen/` subdirectory.

**Training order.** Both arms draw 512-token sequences uniformly **with replacement** from the training pool. They draw the same indices with a CPU generator seeded by 42 plus the global update number. The 327.68 million tokens processed by each 4B run include repeated draws.

Both models use randomly initialized Hugging Face Qwen2 decoders with 16 attention and key/value heads, a vocabulary of 151,936, tied embeddings, gradient checkpointing and FP32 master weights. The [shared setup](common.py) records the file hash and software versions. The repository contains training code and reference summaries. Original datasets, weights and server logs are not distributed here.

## Qwen2 1.34B

~~~bash
CUDA_VISIBLE_DEVICES=0 bash experiments/reproduce.sh qwen runs/qwen
~~~

This builds the Muon parent from scratch for 5,000 updates, then runs 2,000 updates per optimizer from each of the seven paper steps. Allow space for seven checkpoints. The 22-layer model has width 2,048, MLP width 4,864 and 1,337,948,160 parameters. It uses eager attention, batch 8, microbatch 1, zero hidden momentum and applied matrix RMS 0.0005. The other parameters use a bias-corrected second moment with decay 0.95, zero first-moment decay, learning rate 0.001 and zero weight decay.

The original detector compared two consecutive windows of eight fixed-batch readings taken every 25 updates. It saved a checkpoint upon entry into a band of at most 0.5% absolute relative change. To keep the comparison steps fixed across environments, [qwen.py](qwen.py) saves the seven published steps and separately reports the detector entries of the new run. The seven pairs share one parent trajectory.

| Parent step | Muon | Fast YHO, frozen 0.025 |
| ---: | ---: | ---: |
| 1,325 | 5.9734 | 5.9183 |
| 1,750 | 5.9538 | 5.8997 |
| 2,125 | 5.9461 | 5.8956 |
| 2,750 | 5.9308 | 5.8760 |
| 3,625 | 5.8720 | 5.8161 |
| 4,400 | 5.8435 | 5.7871 |
| 4,900 | 5.8102 | 5.7496 |

Each cell is the paper's final 500-batch mean training cross-entropy. The common setting 0.025 was selected from five values. The optional grid below runs the other four values and reuses the first command's Muon controls. In these comparisons the eight fixed training sequences supply input second moments once at the fork. [The symmetric factor](frozen.py) stays fixed thereafter.

~~~bash
CUDA_VISIBLE_DEVICES=0 bash experiments/reproduce.sh qwen-grid runs/grid runs/qwen
~~~

### Long continuation and refresh fork

~~~bash
CUDA_VISIBLE_DEVICES=0 bash experiments/reproduce.sh qwen-long runs/long runs/qwen
~~~

The common parent is step 4,900. The frozen 0.001 run saves its step-16,900 state in `fork.pt`. The refreshed arm inherits that exact prefix and updates the factor on the same eight training sequences before step 16,901 and every 32 updates thereafter. Its log includes the shared first 12,000 updates. Motion files measure the joint Frobenius distance of hidden matrices from the step-4,900 weights.

| Final 500 updates through step 28,900 | Training cross-entropy |
| --- | ---: |
| Muon | 5.63735 |
| Fast YHO, frozen 0.025 | 5.46353 |
| Fast YHO, frozen 0.001 | 5.44089 |
| Fast YHO, 0.001 refreshed after fork | 5.42498 |

[Loss and displacement curves](https://osds-research.github.io/assets/qwen_long_crossover.png)

## 3.98B decoder

~~~bash
CUDA_VISIBLE_DEVICES=0 bash experiments/reproduce.sh decoder runs/decoder
~~~

This is a substantial run. On H100 NVL the archived pair took roughly 85 GPU-hours of training steps in total. Plan for at least 200 GiB of free checkpoint storage across both stages and additional space for data and caches. The model has 3,977,859,072 parameters, 31 layers, width 3,072 and MLP width 8,192. It uses SDPA, BF16 autocast, batch 16 and microbatch 2. Each update processes 8,192 tokens. [decoder.py](decoder.py) uses the following settings.

* The 217 hidden matrices use Nesterov momentum 0.95, direction RMS 0.2 before learning-rate scaling and decoupled weight decay 0.1. AdamW uses the same learning-rate schedule, betas (0.9, 0.95) and decay 0.1 on the remaining parameters.
* Fast YHO uses zero signal scale, epsilon 0.025 and EMA decay 0.98. Each of the 124 input groups counts all eight microbatches once. Cholesky factors refresh before global updates 1, 65, 129 and so on. The five-step polar kernel uses BF16.
* **Stage 1** warms up to 0.001 over 100 steps and follows a cosine schedule to zero at 20,000. **Stage 2** restores each arm's own weights, momentum, AdamW state, input statistics, cached factors and random generator states. The learning rate ramps to 0.0001 over 100 steps and stays there through step 40,000. The first refresh after restart is at 20,033.

To launch only one stage, for example after completing the first stage separately, use a fresh output directory.

~~~bash
CUDA_VISIBLE_DEVICES=0 python -m experiments.run decoder --full --arm yho --stage 2 \
  --parent runs/decoder/yho-1/final.pt --data "$DATA_DIR" --out runs/yho-resumed
~~~

## Reading the output

Each run writes `config.json`, `train.jsonl` and `summary.json`. Each loss is computed before applying that update. The launcher writes `console.log` and paired reports. A negative `yho_minus_muon` favors Fast YHO. The first sustained lead means the first trailing 500-step window whose lead holds through the final update. All comparisons concern training loss.

~~~bash
python -m experiments.report --muon runs/decoder/muon-1 runs/decoder/muon-2 \
  --yho runs/decoder/yho-1 runs/decoder/yho-2
~~~

The [report](report.py) concatenates the stages before computing moving averages. At the shorter run's final cumulative training-step time it uses the last completed update on each trajectory. Timers include sampling, forward and backward passes, optimizer steps and scheduled factor refreshes. Setup, checkpoint I/O and between-step diagnostics are excluded. The published timings refer to the research implementation. Hardware, data preparation and numerical kernels can affect reruns.

Models and data handling follow [nanoGPT](https://github.com/karpathy/nanoGPT), [Moonlight](https://github.com/MoonshotAI/Moonlight) and [Transformers](https://github.com/huggingface/transformers). See the [license notices](../THIRD_PARTY_NOTICES.md).
