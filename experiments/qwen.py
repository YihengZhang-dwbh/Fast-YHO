"""From a single Muon trajectory to paired 1.34B continuations."""
import json
import math

import torch
import transformers

from .common import Log, draw, inputs, open_tokens, partition, qwen_model, save, tick, write
from .frozen import PlateauDetector, frozen_inverse_root, input_group, polar, rms_norm

CHECKPOINTS = (1325, 1750, 2125, 2750, 3625, 4400, 4900)
GRID = (.001, .002, .005, .010, .025)


def loss_on(model, tokens, backward):
    total = 0.
    for seq in tokens.split(1):
        loss = model(input_ids=seq, labels=seq, use_cache=False).loss / len(tokens)
        if backward:
            loss.backward()
        total = total + loss.detach()
    return total.item()


@torch.no_grad()
def probe(model, tokens, groups=None, eps=None):
    grams, counts, handles = {}, {}, []

    def hook(key):
        def collect(module, args):
            x = args[0].flatten(0, -2).float()
            if key not in grams:
                grams[key] = x.new_zeros((x.shape[1], x.shape[1]))
            grams[key].addmm_(x.T, x)
            counts[key] = counts.get(key, 0) + len(x)
        return collect

    model.eval()
    try:
        for key, module in (groups or {}).items():
            handles.append(module.register_forward_pre_hook(hook(key)))
        value = loss_on(model, tokens, False)
    finally:
        for handle in handles:
            handle.remove()
        model.train()
    factors = {}
    for key in groups or {}:
        if counts.get(key) != tokens.numel():
            raise RuntimeError(f"Wrong input count for {key}")
        factors[key], cert = frozen_inverse_root(grams.pop(key).div_(counts[key]), eps)
        if not cert["within_rms_target"]:
            print("NS residual", key, cert["rms_residual"], flush=True)
    return value, factors


@torch.no_grad()
def update(hidden, backup, second, step, factors):
    errors = []
    for name, p in hidden.items():
        f = factors.get(input_group(name))
        u = polar(p.grad if f is None else p.grad @ f)
        if f is not None:
            u = u @ f
        old = p.clone()
        p.sub_(u * (.0005 / rms_norm(u).clamp_min(1e-30)))
        errors.append((rms_norm(p - old) / .0005 - 1).abs())
    for p, v in zip(backup, second):
        v.mul_(.95).addcmul_(p.grad, p.grad, value=1 - .95)
        p.addcdiv_(p.grad, (v / (1 - .95**step)).sqrt_().add_(1e-8), value=-.001)
    error = torch.stack(errors).max().item()
    if not error <= 1e-5:
        raise ArithmeticError(f"Applied RMS error: {error}")
    return error


def run(args):
    pool, data_id = open_tokens(args)
    model = qwen_model(args.device, args.smoke, False)
    hidden, backup = partition(model)
    groups = inputs(model, hidden)
    batch = 2 if args.smoke else 8
    fixed = draw(pool, batch, 42 + 2**31, args.device)
    cfg = dict(project="qwen", data_sha256=data_id, sequences=len(pool), seed=42, batch=batch,
               microbatch=1, context=pool.shape[1], smoke=args.smoke, applied_rms=.0005,
               momentum=0., delta=0., transformers=transformers.__version__)
    if args.phase == "scout":
        second = [torch.zeros_like(p) for p in backup]
        log = Log(args.out, args.device, dict(cfg, phase="scout", arm="muon"))
        detector = PlateauDetector(8, .005)
        saved, detected = [], []
        for step in range(4 if args.smoke else 5001):
            if step:
                start = tick(args.device)
                loss = loss_on(model, draw(pool, batch, 42 + step, args.device), True)
                err = update(hidden, backup, second, step, {})
                model.zero_grad(set_to_none=True)
                log.record(step, loss, start, rms_error=err)
            if step % 25 == 0 or (args.smoke and step == 3):
                value, _ = probe(model, fixed)
                _, entered = detector.observe(value)
                if entered:
                    detected.append(step)
                if (step == 3 if args.smoke else step in CHECKPOINTS):
                    save(args.out / f"step-{step}.pt", dict(model=model.state_dict(),
                         second=second, step=step, config=cfg, probe=value))
                    saved.append(step)
        log.finish(saved=saved, detector_entries=detected)
        return

    state = torch.load(args.parent, weights_only=True, mmap=True, map_location="cpu")
    if state["config"] != cfg:
        raise ValueError("Scout configuration, dataset or Transformers version changed")
    model.load_state_dict(state["model"])
    second = [v.to(args.device, copy=True) for v in state["second"]]
    origin = state["step"]
    long = args.phase == "long"
    if long and origin != (3 if args.smoke else 4900):
        raise ValueError("The long experiment starts at the last paper checkpoint")
    if long and args.arm == "yho" and args.epsilon not in (.001, .025):
        raise ValueError("The long run compares .001 and .025")
    eps = args.epsilon if args.arm == "yho" else None
    horizon = (6 if long else 3) if args.smoke else (24000 if long else 2000)
    fork = horizon // 2
    prefix = []
    if args.refresh:
        source = torch.load(args.fork / "fork.pt", weights_only=True, mmap=True, map_location="cpu")
        if (source["config"] != cfg or source["step"] != origin + fork
                or source["epsilon"] != eps or source["parent"] != str(args.parent.resolve())):
            raise ValueError("Expected the matching frozen .001 fork")
        model.load_state_dict(source["model"])
        second = [v.to(args.device, copy=True) for v in source["second"]]
        with (args.fork / "train.jsonl").open() as stream:
            prefix = [json.loads(next(stream)) for _ in range(fork)]
        if [row["step"] for row in prefix] != list(range(origin + 1, origin + fork + 1)):
            raise ValueError("Incomplete training prefix")
        del source
    factors = {}
    if not args.refresh:
        initial, factors = probe(model, fixed, groups if eps else None, eps)
        if not math.isclose(initial, state["probe"], abs_tol=1e-6, rel_tol=1e-6):
            raise RuntimeError("Restored checkpoint probe differs")
    log = Log(args.out, args.device, dict(cfg, arm=args.arm, phase=args.phase, epsilon=eps,
              origin=origin, parent=str(args.parent.resolve()), refresh=args.refresh,
              shared_steps=len(prefix), fork=str(args.fork) if prefix else None))
    for row in prefix:
        log.record_copy(row)
    for n in range(len(prefix) + 1, horizon + 1):
        step = origin + n
        refresh = args.refresh and n > fork and (n - fork - 1) % 32 == 0
        start = tick(args.device)
        if refresh:
            factors.clear()
            _, factors = probe(model, fixed, groups, eps)
        loss = loss_on(model, draw(pool, batch, 42 + step, args.device), True)
        err = update(hidden, backup, second, step, factors)
        model.zero_grad(set_to_none=True)
        log.record(step, loss, start, rms_error=err, refresh=refresh)
        if long and eps == .001 and n == fork:
            save(args.out / "fork.pt", dict(config=cfg, step=step, model=model.state_dict(),
                 second=second, epsilon=eps, parent=str(args.parent.resolve())))
        if n % 500 == 0 or n in (fork, horizon):
            with torch.no_grad():
                net = math.sqrt(sum((p - state["model"][k].to(args.device)).norm().item()**2
                                    for k, p in hidden.items()))
            write(args.out / f"motion-{step}.json", dict(step=step, hidden_net=net))
    log.finish(hidden_net=net)
