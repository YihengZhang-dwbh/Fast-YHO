"""Symmetric metric factor and BF16 polar used in the 1.34B runs."""
import math
import statistics
from collections import deque

import torch

ROOT_TOL = 5e-4


class PlateauDetector:
    """Save on entry into a flat stretch, and rearm when it leaves the band."""

    def __init__(self, window, tolerance):
        self.window = window
        self.tolerance = tolerance
        self.losses = deque(maxlen=2 * window)
        self.in_plateau = False

    def observe(self, loss):
        self.losses.append(loss)
        if len(self.losses) < self.losses.maxlen:
            return None, False
        values = list(self.losses)
        before = statistics.mean(values[:self.window])
        after = statistics.mean(values[self.window:])
        change = (after - before) / before
        flat = abs(change) <= self.tolerance
        entered = flat and not self.in_plateau
        self.in_plateau = flat
        return change, entered


def input_group(name):
    prefix, projection, _ = name.rsplit(".", 2)
    if projection in ("q_proj", "k_proj", "v_proj"):
        projection = "qkv"
    elif projection in ("gate_proj", "up_proj"):
        projection = "gate_up"
    return f"{prefix}.{projection}"


def rms_norm(tensor):
    return torch.linalg.vector_norm(tensor) / math.sqrt(tensor.numel())


def polar(matrix):
    transposed = matrix.shape[0] > matrix.shape[1]
    value = matrix.T if transposed else matrix
    value = (value / torch.linalg.vector_norm(value).clamp_min(1e-30)).bfloat16()
    for _ in range(5):
        gram = value @ value.T
        polynomial = -4.7750 * gram + 2.0315 * (gram @ gram)
        value = 3.4445 * value + polynomial @ value
    return (value.T if transposed else value).float()


def mixed_input_gram(gram, epsilon):
    gram = (gram + gram.T) * .5
    mixed = gram * ((1 - epsilon) / torch.linalg.vector_norm(gram).clamp_min(1e-30))
    dim = mixed.shape[0]
    mixed.diagonal().add_(epsilon / math.sqrt(dim))
    return mixed


def frozen_inverse_root(gram, epsilon):
    """Equal-Frobenius shrinkage and a coupled NS inverse root, computed once."""
    mixed = mixed_input_gram(gram, epsilon)
    dim = mixed.shape[0]
    scale = torch.linalg.vector_norm(mixed)
    y = mixed / scale
    identity = torch.eye(dim, dtype=mixed.dtype, device=mixed.device)
    z = identity
    best_factor, best_certificate = None, None
    best_residual = math.inf
    for iteration in range(1, 33):
        product = z @ y
        correction = -.5 * product
        correction.diagonal().add_(1.5)
        y_new, z_new = y @ correction, correction @ z
        y, z = (y_new + y_new.T) * .5, (z_new + z_new.T) * .5
        if iteration >= 8 and iteration % 4 == 0:
            factor = z / scale.sqrt()
            residual_matrix = (factor @ mixed) @ factor - identity
            residual = float(torch.linalg.vector_norm(residual_matrix) / math.sqrt(dim))
            if not math.isfinite(residual):
                break
            if residual < best_residual:
                best_factor, best_residual = factor, residual
                best_certificate = dict(rms_residual=residual, ns_iterations=iteration,
                                        max_abs_row_sum=float(residual_matrix.abs().sum(dim=-1).max()),
                                        rms_residual_target=ROOT_TOL, within_rms_target=residual <= ROOT_TOL)
            if residual <= ROOT_TOL:
                break
    if best_factor is None:
        raise ArithmeticError(f"Covariance inverse root has no finite iterate: width={dim}")
    return best_factor, best_certificate
