"""Two-stage 3.98B training. Stream microbatch moments into the EMA to save memory."""
import math

import torch
import transformers

from fast_yho.kernels import matmul_mode, polar5, whiten
from .common import Log, draw, inputs, open_tokens, partition, qwen_model, save, tick
from .frozen import input_group


def rate(step, stage):
    if stage == 2:
        return .0001 * min(step / 100, 1.)
    if step <= 100:
        return .001 * step / 100
    return .0005 * (1 + math.cos(math.pi * (step - 100) / 19900))


class MatrixStep:
    def __init__(self, model, arm, period):
        self.hidden, backup = partition(model)
        self.groups = inputs(model, self.hidden) if arm == "yho" else {}
        self.period = period
        self.buffers = {k: torch.zeros_like(p) for k, p in self.hidden.items()}
        self.aux = torch.optim.AdamW(backup, lr=.001, betas=(.9, .95), weight_decay=.1,
                                     fused=backup[0].is_cuda)
        self.grams, self.factors = {}, {}
        self.enabled = False
        self.hooks = [m.register_forward_pre_hook(self.collector(k)) for k, m in self.groups.items()]

    def collector(self, key):
        @torch.no_grad()
        def collect(module, args):
            if not self.enabled:
                return
            x = args[0].detach().flatten(0, -2).float()
            if key not in self.grams:
                self.grams[key] = x.new_zeros((x.shape[1], x.shape[1]))
            with matmul_mode(x.device, True):
                self.grams[key].addmm_(x.T, x, alpha=(1 - .98) / self.total)
            self.counts[key] += len(x)
        return collect

    def backward(self, model, tokens, micro):
        self.total = tokens.numel()
        self.counts = dict.fromkeys(self.groups, 0)
        for gram in self.grams.values():
            gram.mul_(.98)
        total = 0.
        for seq in tokens.split(micro):
            self.enabled = True
            try:
                with torch.autocast(tokens.device.type, dtype=torch.bfloat16,
                                    enabled=tokens.is_cuda, cache_enabled=False):
                    loss = model(input_ids=seq, labels=seq, use_cache=False).loss * (len(seq) / len(tokens))
            finally:
                self.enabled = False
            loss.backward()
            total = total + loss.detach()
        if any(n != self.total for n in self.counts.values()):
            raise RuntimeError("Every input group must see each token once")
        return total

    @torch.no_grad()
    def step(self, step, lr):
        refresh = bool(self.groups) and (step - 1) % self.period == 0
        errors = []
        if refresh:
            self.factors.clear()
        for name, p in self.hidden.items():
            key = input_group(name)
            m = self.buffers[name].mul_(.95).add_(p.grad)
            g = p.grad.add(m, alpha=.95)
            p.grad = None
            if self.groups:
                if key not in self.factors:
                    self.factors[key] = whiten(self.grams[key], .025)
                f = self.factors[key]
                with matmul_mode(p.device, True):
                    g = g @ f
            u = polar5(g)
            if self.groups:
                with matmul_mode(p.device, True):
                    u = u @ f.T
            target = .2 * math.sqrt(u.numel())
            u.mul_(target / u.norm().clamp_min(1e-30))
            errors.append((u.norm() / target - 1).abs())
            p.mul_(1 - lr * .1).add_(u, alpha=-lr)
        self.aux.param_groups[0]["lr"] = lr
        self.aux.step()
        self.aux.zero_grad(set_to_none=True)
        err = torch.stack(errors).max().item()
        if not err <= 1e-5:
            raise ArithmeticError(f"Direction RMS error: {err}")
        return err, refresh

    def state(self):
        return dict(momentum=self.buffers, grams=self.grams, factors=self.factors,
                    adamw=self.aux.state_dict())

    def restore(self, state, device):
        if (state["momentum"].keys() != self.hidden.keys() or state["grams"].keys() != self.groups.keys()
                or state["factors"].keys() != self.groups.keys()):
            raise ValueError("Incomplete optimizer state")
        for key, buf in self.buffers.items():
            buf.copy_(state["momentum"][key])
        self.grams = {k: v.to(device, copy=True) for k, v in state["grams"].items()}
        self.factors = {k: v.to(device, copy=True) for k, v in state["factors"].items()}
        self.aux.load_state_dict(state["adamw"])


def run(args):
    pool, data_id = open_tokens(args)
    model = qwen_model(args.device, args.smoke, True)
    n = sum(p.numel() for p in model.parameters())
    if not args.smoke and n != 3977859072:
        raise RuntimeError(f"Unexpected parameter count: {n}")
    batch, micro, steps, period = (4, 2, 3, 2) if args.smoke else (16, 2, 20000, 64)
    opt = MatrixStep(model, args.arm, period)
    cfg = dict(project="decoder", arm=args.arm, smoke=args.smoke, data_sha256=data_id,
               sequences=len(pool), parameters=n, context=pool.shape[1], batch=batch, micro=micro,
               seed=42, rms=.2, momentum=.95, weight_decay=.1, epsilon=.025 if opt.groups else 1.,
               delta=0., period=period, covariance_decay=.98, transformers=transformers.__version__)
    base = 0
    if args.stage == 2:
        state = torch.load(args.parent, map_location="cpu", weights_only=True, mmap=True)
        if state["config"] != cfg or state["step"] != steps:
            raise ValueError("Wrong stage, optimizer, input data or run configuration")
        model.load_state_dict(state["model"])
        opt.restore(state["optimizer"], args.device)
        base = state["step"]
        torch.set_rng_state(state["cpu"])
        if args.device == "cuda":
            torch.cuda.set_rng_state(state["cuda"])
        del state
    log = Log(args.out, args.device, dict(cfg, stage=args.stage,
              parent=str(args.parent.resolve()) if args.parent else None))
    for i in range(1, steps + 1):
        step = base + i
        start = tick(args.device)
        tokens = draw(pool, batch, 42 + step, args.device)
        loss = opt.backward(model, tokens, micro)
        lr = rate(i, args.stage)
        err, refresh = opt.step(step, lr)
        log.record(step, loss.item(), start, lr=lr, rms_error=err, refresh=refresh)
    save(args.out / "final.pt", dict(config=cfg, model=model.state_dict(), optimizer=opt.state(),
         step=step, cpu=torch.get_rng_state(), cuda=torch.cuda.get_rng_state() if args.device == "cuda" else None))
    log.finish()
