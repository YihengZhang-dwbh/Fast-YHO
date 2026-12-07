from contextlib import contextmanager
from fnmatch import fnmatchcase
import math

import torch
from torch import nn

from .kernels import matmul_mode, polar5, positive_delta, positive_from_weighted, unit, whiten
from .shared_inputs import InputCapture, share_updates


def _discover_layers(model, exclude):
    # Look at every registered owner: an LM head can share its embedding weight.
    owners = {}
    for module in model.modules():
        for parameter in module.parameters(recurse=False):
            owners.setdefault(parameter, set()).add(module)

    defaults = ("head", "*.head", "lm_head", "*.lm_head")
    if exclude is None:
        exclude = ()
    patterns = defaults + ((exclude,) if isinstance(exclude, str) else tuple(exclude))
    if any(not isinstance(pattern, str) for pattern in patterns):
        raise TypeError("exclude expects module paths or glob patterns")
    blocked = set()
    candidates = {}
    for name, module in model.named_modules(remove_duplicate=False):
        if not isinstance(module, nn.Linear) or not module.weight.requires_grad:
            continue
        if len(owners[module.weight]) > 1:
            continue
        candidates.setdefault(module, name)
        parts = name.split(".")
        paths = [".".join(parts[:i]) for i in range(1, len(parts) + 1)]
        if any(fnmatchcase(path, pattern) for path in paths for pattern in patterns):
            blocked.add(module)
    selected = [(name, module) for module, name in candidates.items() if module not in blocked]
    if not selected:
        raise ValueError("No eligible Linear weights after discovery and exclusions")
    return tuple(zip(*selected))


class FastYHO(torch.optim.Optimizer):
    """Optimize FP32 Linear weights, detecting shared inputs in whole-model mode."""

    def __init__(self, layers, *, lr, epsilon=0.025, delta=0.0, rms=0.2,
                 momentum=0.95, covariance_decay=0.98, refresh_every=None,
                 whitening_backend="auto", exclude=None,
                 weight_decay=0.0, mix="equal-fro", tf32_outer=True):
        if not (math.isfinite(lr) and lr >= 0 and math.isfinite(weight_decay) and weight_decay >= 0
                and math.isfinite(rms) and rms > 0 and 0 <= momentum < 1 and 0 <= covariance_decay < 1):
            raise ValueError("Invalid learning rate, decay, momentum or RMS")
        if not (0 < epsilon <= 1 and math.isfinite(delta) and delta >= 0):
            raise ValueError("Use epsilon in (0, 1] and nonnegative finite delta")
        if delta > 0 and not (torch.finfo(torch.float32).tiny <= delta*delta <= torch.finfo(torch.float32).max):
            raise ValueError("delta squared must be representable as a normal FP32 number")
        if mix not in ("legacy", "equal-fro") or (delta == 0 and mix != "equal-fro"):
            raise ValueError("Use equal-fro mixing for delta=0, or equal-fro/legacy for positive delta")
        if whitening_backend not in ("auto", "ns", "cholesky"):
            raise ValueError("whitening_backend must be auto, ns or cholesky")
        if refresh_every is None:
            refresh_every = 32 if delta == 0 else 1
        if whitening_backend == "auto":
            if delta == 0:
                whitening_backend = "cholesky"
            else:
                whitening_backend = "direct" if refresh_every == 1 else "ns"
        if not isinstance(refresh_every, int) or refresh_every < 1:
            raise ValueError("refresh_every must be a positive integer")
        self._sources = []
        self.selected_layer_names = ()
        self._auto_share = isinstance(layers, nn.Module)
        if self._auto_share:
            self.selected_layer_names, layers = _discover_layers(layers, exclude)
        elif exclude is not None:
            raise ValueError("Use exclude with a model, or filter the explicit module list directly")
        groups = []
        seen = set()
        for entry in layers:
            members = (entry,) if isinstance(entry, nn.Linear) else tuple(entry)
            if not members or any(not isinstance(m, nn.Linear) for m in members):
                raise ValueError("Expected Linear modules or shared-input groups of Linear modules")
            weights = [m.weight for m in members]
            first = weights[0]
            for w in weights:
                if (w in seen or w.ndim != 2 or w.dtype != torch.float32 or w.device != first.device
                        or w.size(1) != first.size(1) or not w.requires_grad):
                    raise ValueError("Weights must be unique trainable FP32 matrices sharing group input width/device")
                seen.add(w)
            self._sources.append(members[0])
            groups.append(dict(params=weights))
        defaults = dict(lr=lr, epsilon=epsilon, delta=delta, rms=rms, momentum=momentum,
                        covariance_decay=covariance_decay, refresh_every=refresh_every,
                        whitening_backend=whitening_backend, weight_decay=weight_decay,
                        mix=mix, tf32_outer=tf32_outer)
        super().__init__(groups, defaults)
        self._pending = {}
        self._capturing = False

    def __setstate__(self, state):
        super().__setstate__(state)
        for group in self.param_groups:
            if "whitening_backend" not in group:
                # Older positive-delta checkpoints used a direct solve every step.
                group["whitening_backend"] = "direct" if group["delta"] > 0 else "cholesky"
                if group["delta"] > 0:
                    group["refresh_every"] = 1

    def _hook(self, group, capture):
        @torch.no_grad()
        def collect(module, inputs, kwargs):
            value = inputs[0] if inputs else kwargs["input"]
            key = group["params"][0]
            tf32 = group["delta"] == 0 and group["tf32_outer"]
            if capture is not None:
                capture.record(key, value, tf32)
                return
            x = value.detach().reshape(-1, module.in_features)
            if x.size(0) == 0:
                return
            with matmul_mode(x.device, tf32):
                x = x.float()
                if key in self._pending:
                    gram, count = self._pending[key]
                    gram.addmm_(x.T, x)
                else:
                    gram, count = x.T @ x, 0
                self._pending[key] = gram, count + x.size(0)
        return collect

    @contextmanager
    def capture_inputs(self):
        """Wrap each training forward. Multiple microbatches accumulate before step()."""
        if self._capturing:
            raise RuntimeError("Nested capture would double-count input tokens")
        self._capturing = True
        hooks = []
        capture = InputCapture() if self._auto_share else None
        try:
            for module, group in zip(self._sources, self.param_groups):
                if group["epsilon"] < 1:
                    hooks.append(module.register_forward_pre_hook(self._hook(group, capture), with_kwargs=True))
            yield
            if capture is not None:
                capture.finish(self._pending)
        finally:
            for hook in hooks:
                hook.remove()
            self._capturing = False

    def zero_grad(self, set_to_none=True):
        super().zero_grad(set_to_none=set_to_none)
        self._pending.clear()

    def _signal(self, p, group):
        grad = p.grad.detach()
        mu = group["momentum"]
        if mu == 0:
            return grad
        state = self.state[p]
        if "momentum_buffer" not in state:
            state["momentum_buffer"] = torch.zeros_like(p)
        buf = state["momentum_buffer"].mul_(mu).add_(grad)
        return grad.add(buf, alpha=mu)

    def _apply(self, p, group, direction):
        scale = group["lr"] * group["rms"] * math.sqrt(p.numel())
        p.mul_(1 - group["lr"] * group["weight_decay"]).add_(direction, alpha=-scale)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        if self._capturing:
            raise RuntimeError("Exit capture_inputs before calling step")
        active = []
        for group in self.param_groups:
            params = [p for p in group["params"] if p.grad is not None]
            if not params:
                continue
            key = group["params"][0]
            if group["epsilon"] < 1 and key not in self._pending:
                raise RuntimeError("Wrap the forward that produced these gradients in capture_inputs()")
            if any(p.grad.is_sparse for p in params):
                raise ValueError("FastYHO requires dense gradients")
            active.append((group, key, params))

        if self._auto_share and any(g["epsilon"] < 1 for g, _, _ in active):
            active = share_updates(self.param_groups, self.state, self._pending, active)
        buckets = {}
        for group, key, params in active:
            shared = self.state[key]
            gram = None
            if group["epsilon"] < 1:
                total, count = self._pending.pop(key)
                beta = group["covariance_decay"]
                if "gram" in shared:
                    gram = shared["gram"].mul_(beta).add_(total, alpha=(1-beta)/count)
                else:
                    gram = shared["gram"] = total * ((1-beta)/count)
                del total
            tick = shared.get("updates", 0)
            factor = None
            backend = group["whitening_backend"]
            if gram is not None and backend != "direct":
                if tick % group["refresh_every"] == 0:
                    with matmul_mode(key.device, False):
                        shared["factor"] = whiten(gram, group["epsilon"], backend, group["mix"])
                factor = shared["factor"]
            shared["updates"] = tick + 1
            if group["delta"] > 0:
                for p in params:
                    bucket = (p.device, p.shape, group["epsilon"], group["delta"], group["mix"], backend)
                    matrix = gram if backend == "direct" else factor
                    buckets.setdefault(bucket, []).append((p, group, key, matrix))
                continue
            for p in params:
                signal = self._signal(p, group)
                if factor is not None:
                    with matmul_mode(p.device, group["tf32_outer"]):
                        signal = signal @ factor
                with matmul_mode(p.device, False):
                    direction = polar5(signal)
                if factor is not None:
                    with matmul_mode(p.device, group["tf32_outer"]):
                        direction = direction @ factor.T
                self._apply(p, group, unit(direction))
        for (device, _, eps, delta, mix, backend), entries in buckets.items():
            unique, grams, lookup = {}, [], []
            for _, _, key, gram in entries:
                if key not in unique:
                    unique[key] = len(grams)
                    grams.append(gram)
                lookup.append(unique[key])
            with matmul_mode(device, False):
                g = torch.stack([self._signal(p, group) for p, group, _, _ in entries])
                index = torch.tensor(lookup, dtype=torch.long, device=device)
                matrices = torch.stack(grams) if eps < 1 else None
                if backend == "direct" or matrices is None:
                    directions = positive_delta(g, matrices, index, eps, delta, mix)
                else:
                    factors = matrices.index_select(0, index)
                    g = unit(g)
                    weighted = (g @ factors) @ factors.mT
                    directions = positive_from_weighted(g, weighted, delta)
            for (p, group, _, _), u in zip(entries, directions):
                self._apply(p, group, u)
        self._pending.clear()
        return loss
