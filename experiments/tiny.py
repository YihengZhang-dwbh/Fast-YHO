"""L24 TinyGPT on the first 90% of TinyShakespeare."""
import urllib.request

import torch

from fast_yho import FastYHO
from .common import Log, digest, tick
from .model import TinyGPT

URL = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"


def corpus(args):
    if args.smoke:
        return torch.arange(1024) % 65, 65, "synthetic"
    path = args.data / "tinyshakespeare.txt"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(URL, timeout=60) as stream:
            raw = stream.read()
        with path.open("xb") as stream:
            stream.write(raw)
    text = path.read_text(encoding="utf-8")
    vocab = {c: i for i, c in enumerate(sorted(set(text)))}
    if len(text) != 1115394 or len(vocab) != 65:
        raise ValueError("Check TinyShakespeare corpus size and vocabulary")
    return torch.tensor([vocab[c] for c in text[:int(.9 * len(text))]]), len(vocab), digest(path)


def run(args):
    data, vocab, fingerprint = corpus(args)
    width, layers, batch, context, steps = (32, 1, 2, 32, 3) if args.smoke else (256, 24, 64, 128, 5000)
    torch.manual_seed(42)
    model = TinyGPT(vocab, width, 4, layers, context).to(args.device)
    eps, delta = (.65, .020) if args.arm == "yho" else (1., 0.)
    opt = FastYHO(model, lr=1e-3, rms=.5, momentum=.95, epsilon=eps, delta=delta,
                  covariance_decay=.98, tf32_outer=False)
    selected = {p for group in opt.param_groups for p in group["params"]}
    if len(selected) != 6 * layers:
        raise RuntimeError("Unexpected matrix partition")
    backup = torch.optim.AdamW([p for p in model.parameters() if p not in selected],
                               lr=.001, betas=(.9, .95), weight_decay=0.)
    log = Log(args.out, args.device, dict(project="tiny", arm=args.arm, seed=42, smoke=args.smoke,
              epsilon=eps, delta=delta, data_sha256=fingerprint, batch=batch, context=context,
              width=width, layers=layers, applied_rms=.0005, momentum=.95, covariance_decay=.98))
    for step in range(1, steps + 1):
        start = tick(args.device)
        ix = torch.randint(len(data) - context, (batch,), generator=torch.Generator().manual_seed(42 + step))
        ids = ix[:, None] + torch.arange(context)
        x, y = data[ids].to(args.device), data[ids + 1].to(args.device)
        opt.zero_grad()
        backup.zero_grad()
        with opt.capture_inputs():
            _, loss = model(x, targets=y)
        loss.backward()
        opt.step()
        backup.step()
        log.record(step, loss.item(), start)
    log.finish()
