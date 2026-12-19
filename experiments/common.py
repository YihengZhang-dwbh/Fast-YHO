"""Utilities shared by the paper training recipes."""
import hashlib
import json
import math
import os
import platform
import statistics
import time
from pathlib import Path

import torch


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(2**20), b""):
            h.update(block)
    return h.hexdigest()


def save(path, state):
    tmp = path.with_suffix(".part")
    with tmp.open("xb") as stream:
        torch.save(state, stream)
    os.replace(tmp, path)


def write(path, obj):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(obj, stream, allow_nan=False, indent=2)
        stream.write("\n")


def tick(device):
    if device == "cuda":
        torch.cuda.synchronize()
    return time.perf_counter()


class Log:
    def __init__(self, out, device, config):
        self.out = Path(out)
        self.out.mkdir(parents=True, exist_ok=False)
        self.losses = []
        self.seconds = 0.
        self.device = device
        if device == "cuda":
            torch.cuda.reset_peak_memory_stats()
        write(self.out / "config.json", dict(config, torch=str(torch.__version__),
              python=platform.python_version(), cuda=torch.version.cuda,
              device=torch.cuda.get_device_name() if device == "cuda" else device))

    def record(self, step, loss, start, **extra):
        seconds = tick(self.device) - start
        if not math.isfinite(loss):
            raise ArithmeticError(f"Nonfinite loss at {step}")
        row = dict(step=step, train_loss=loss, ms=seconds * 1000, **extra)
        self.record_copy(row)
        if len(self.losses) <= 2 or step % 100 == 0:
            print(self.out.name, step, f"loss={loss:.6f} ms={seconds*1000:.1f}", flush=True)

    def record_copy(self, row):
        self.seconds += row["ms"] / 1000
        self.losses.append(row["train_loss"])
        with (self.out / "train.jsonl").open("a") as stream:
            stream.write(json.dumps(row, allow_nan=False) + "\n")

    def finish(self, **extra):
        row = dict(steps=len(self.losses), first_loss=self.losses[0],
                   tail_window=min(len(self.losses), 500),
                   tail_loss=statistics.mean(self.losses[-500:]),
                   step_hours=self.seconds / 3600, **extra)
        if self.device == "cuda":
            row["peak_allocated_gib"] = torch.cuda.max_memory_allocated() / 2**30
        write(self.out / "summary.json", row)
        print(self.out, row, flush=True)


def draw(pool, count, seed, device):
    ids = torch.randint(len(pool), (count,), generator=torch.Generator().manual_seed(seed))
    return pool[ids].to(device=device, dtype=torch.long)


def open_tokens(args):
    if args.smoke:
        return torch.randint(256, (64, 32), generator=torch.Generator().manual_seed(17)), "synthetic"
    path = args.data / "openwebtext-100k_train.bin"
    ids = torch.as_tensor(torch.load(path, map_location="cpu", weights_only=True))
    if ids.ndim != 1 or ids.dtype not in (torch.int32, torch.int64):
        raise ValueError("Expected a flat list or tensor of integer token IDs")
    n = ids.numel() // 512
    if n == 0 or ids.min() < 0 or ids.max() >= 151936:
        raise ValueError("Invalid Qwen2 training tokens")
    return ids[:n * 512].view(n, 512), digest(path)


def qwen_model(device, smoke, large):
    from transformers import Qwen2Config, Qwen2ForCausalLM
    width, depth, ff = (3072, 31, 8192) if large else (2048, 22, 4864)
    if smoke:
        width, depth, ff = 64, 1, 128
    torch.manual_seed(42)
    cfg = Qwen2Config(
        attention_dropout=0., bos_token_id=1 if smoke else 151643,
        eos_token_id=1 if smoke else 151643, hidden_act="silu",
        hidden_size=width, initializer_range=.02, intermediate_size=ff,
        max_position_embeddings=513, max_window_layers=depth,
        num_attention_heads=4 if smoke else 16, num_hidden_layers=depth,
        num_key_value_heads=4 if smoke else 16, rms_norm_eps=1e-6,
        rope_theta=1000000., sliding_window=1024, tie_word_embeddings=True,
        torch_dtype="bfloat16", use_cache=True, use_sliding_window=False,
        vocab_size=256 if smoke else 151936)
    cfg._attn_implementation = "sdpa" if large else "eager"
    model = Qwen2ForCausalLM(cfg).float().to(device)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    if not large:
        model.enable_input_require_grads()
    model.config.use_cache = False
    return model.train()


def partition(model):
    hidden, backup = {}, []
    for name, param in model.named_parameters():
        if param.ndim == 2 and "embed_tokens" not in name and "lm_head" not in name:
            hidden[name] = param
        else:
            backup.append(param)
    if len(hidden) != 7 * model.config.num_hidden_layers:
        raise RuntimeError("Expected Q, K, V, O, gate, up and down per block")
    return hidden, backup


def inputs(model, hidden):
    from .frozen import input_group
    groups = {}
    for name in hidden:
        groups.setdefault(input_group(name), model.get_submodule(name.rsplit(".", 1)[0]))
    if len(groups) != 4 * model.config.num_hidden_layers:
        raise RuntimeError("Unexpected number of Qwen2 input groups")
    return groups
