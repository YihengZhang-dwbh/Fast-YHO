"""Matrix functions for FP32 master weights. The polar polynomial runs in BF16."""
from contextlib import contextmanager
import math

import torch


@contextmanager
def matmul_mode(device, tf32):
    with torch.autocast(device.type, enabled=False):
        if device.type != "cuda":
            yield
            return
        previous = torch.backends.cuda.matmul.allow_tf32
        try:
            torch.backends.cuda.matmul.allow_tf32 = tf32
            yield
        finally:
            torch.backends.cuda.matmul.allow_tf32 = previous


def fro(a):
    return torch.linalg.vector_norm(a, dim=(-2, -1), keepdim=True)


def unit(a):
    return a / fro(a).clamp_min(torch.finfo(a.dtype).tiny)


def whiten(gram, epsilon, backend="cholesky", mix="equal-fro"):
    ridge = epsilon / math.sqrt(gram.size(0)) if mix == "equal-fro" else epsilon
    if ridge < torch.finfo(gram.dtype).tiny:
        raise ValueError("The whitening ridge is below the normal FP32 range")
    metric = (gram + gram.T) * 0.5
    metric.mul_((1 - epsilon) / metric.norm().clamp_min(1e-30))
    metric.diagonal().add_(ridge)
    if backend == "ns":
        upper = 1 - epsilon + ridge
        y = metric.div_(upper)
        z = None
        # Moonlight's three boost steps, followed by quintic polishing.
        # Increase the polish count for smaller ridges than the 4B setting.
        gain = math.sqrt(ridge / upper)
        boost = (3.4445, -4.7750, 2.0315)
        polish = (1.875, -1.25, .375)
        for _ in range(3):
            # The boost folds the spectrum. Its lowest interior/local-end
            # value on [0,1.21] above the first turning point exceeds 0.65.
            gain = min(.65, gain * (boost[0] + gain**2 * (boost[1] + boost[2]*gain**2)))
        count = 3
        for _ in range(3):
            gain *= polish[0] + gain**2 * (polish[1] + polish[2]*gain**2)
        while gain < .99999:
            gain *= polish[0] + gain**2 * (polish[1] + polish[2]*gain**2)
            count += 1
        coefficients = [boost]*3 + [polish]*count
        for i, (a, b, c) in enumerate(coefficients):
            product = y if z is None else z @ y
            correction = torch.addmm(product, product, product, beta=b, alpha=c)
            correction.diagonal().add_(a)
            if i+1 < len(coefficients):
                y = y @ correction
            z = correction if z is None else correction @ z
        return (z + z.T).mul_(.5 / math.sqrt(upper))
    lower = torch.linalg.cholesky(metric)
    eye = torch.eye(gram.size(0), device=gram.device, dtype=gram.dtype)
    return torch.linalg.solve_triangular(lower, eye, upper=False).T


def polar5(signal):
    x = signal.bfloat16()
    tall = x.size(-2) > x.size(-1)
    if tall:
        x = x.mT
    x = x / (x.norm() + 1e-7)
    for _ in range(5):
        gram = x @ x.mT
        # Scale before the BF16 product, matching the Moonlight training kernel.
        polynomial = -4.7750 * gram + (2.0315 * gram) @ gram
        x = 3.4445 * x + polynomial @ x
    return (x.mT if tall else x).float()


def positive_delta(signal, gram, index, epsilon, delta, mix):
    """Batched FP32 NS inverse action and inverse-root action, tolerance 0.01."""
    g = unit(signal)
    width = g.size(-1)
    if mix == "equal-fro":
        epsilon /= epsilon + (1 - epsilon) * math.sqrt(width)
    if epsilon == 1:
        weighted = g * math.sqrt(width)
    else:
        metric = (1 - epsilon) * unit((gram + gram.mT) * 0.5)
        metric.diagonal(dim1=-2, dim2=-1).add_(epsilon)
        eye = torch.eye(width, dtype=g.dtype, device=g.device)
        initial = 2 / (1 + epsilon)
        residual = eye - initial * metric
        weighted = (initial * fro(metric).index_select(0, index)) * g
        bound = (1 - epsilon) / (1 + epsilon)
        if bound == 1:
            raise ValueError("Input regularization is too small for the NS inverse iteration")
        while bound > 0.01:
            weighted = weighted + weighted @ residual.index_select(0, index)
            bound *= bound
            if bound > 0.01:
                square = residual @ residual
                residual = (square + square.mT) * 0.5
    return positive_from_weighted(g, weighted, delta)


def positive_from_weighted(g, weighted, delta):
    """Apply the signal-side inverse root given unit g and weighted = g B^-1."""
    tall = g.size(-2) > g.size(-1)
    if tall:
        c = g.mT @ weighted
        scale = (c * c.mT).sum(dim=(-2,-1), keepdim=True).clamp_min(0).sqrt()
    else:
        c = weighted @ g.mT
        c = (c + c.mT) * 0.5
        scale = fro(c)
    eye = torch.eye(c.size(-1), dtype=g.dtype, device=g.device)
    normalizer = scale.clamp_min(1e-30) * (1 + delta**2)
    y = c / normalizer + (delta**2 / (1 + delta**2)) * eye
    z = eye.expand_as(y)
    gain = delta / math.hypot(1, delta)
    while 1 - gain > 0.01:
        correction = (3 * eye - z @ y) * 0.5
        y, z = y @ correction, correction @ z
        gain *= (3 - gain * gain) / 2
    root = z / normalizer.sqrt()
    return unit(weighted @ root if tall else root @ weighted)
