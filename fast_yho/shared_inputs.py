"""Runtime input identity and ownership of shared whitening statistics."""
from weakref import ref

import torch

from .kernels import matmul_mode


class InputCapture:
    def __init__(self):
        self.cache = {}
        self.calls = {}

    @torch.no_grad()
    def record(self, key, value, tf32):
        if value.numel() == 0:
            return
        # A weak reference guards against recycled Python IDs. The version
        # distinguishes in-place writes between two calls on the same object.
        # Inference tensors have no version counter; collect them independently.
        identity = object() if torch.is_inference(value) else (id(value), value._version, tf32)
        entry = self.cache.get(identity)
        if entry is None or entry[0]() is not value:
            with matmul_mode(value.device, tf32):
                rows = value.detach().reshape(-1, value.shape[-1]).float()
                entry = (ref(value), rows.T @ rows, rows.shape[0])
            self.cache[identity] = entry
        self.calls.setdefault(key, []).append(entry)

    def finish(self, pending):
        # Equal call sequences with the same previous microbatches can share
        # an accumulator. Never mutate an accumulator that another layer owns.
        merged = {}
        for key, calls in self.calls.items():
            previous = pending.get(key)
            signature = (id(previous), tuple(id(entry) for entry in calls))
            if signature not in merged:
                total, count = previous if previous is not None else (None, 0)
                for _, gram, rows in calls:
                    total = gram if total is None else total + gram
                    count += rows
                merged[signature] = (total, count)
            pending[key] = merged[signature]


def share_updates(groups, state, pending, active):
    """Partition by previous EMA history, this step's inputs, and options."""
    by_key = {key: params for _, key, params in active}
    keys = [group["params"][0] for group in groups]
    partitions = {}
    fields = ("gram", "factor", "updates")
    histories = {}
    for i, (group, key) in enumerate(zip(groups, keys)):
        owner = group.get("stats_owner")
        if owner is None and "gram" in state.get(key, {}):
            owner = i  # Independent history in older checkpoints.
        if owner is not None and owner not in histories:
            source = state.get(keys[owner], {})
            histories[owner] = {k: source[k] for k in fields if k in source}
        if key in by_key and group["epsilon"] < 1:
            options = tuple(group[k] for k in (
                "lr", "momentum", "weight_decay", "rms", "epsilon", "delta",
                "mix", "tf32_outer", "covariance_decay", "refresh_every", "whitening_backend"))
            signature = (owner, id(pending[key]), options)
        else:
            # Isotropic active groups run individually; inactive groups with
            # a common history can keep sharing it until they next participate.
            signature = (owner, i if key in by_key else None)
        partitions.setdefault(signature, []).append(i)

    updates = []
    used = set()
    for signature, members in partitions.items():
        old = signature[0]
        leader = members[0]
        key = keys[leader]
        history = histories.get(old, {})
        if history:
            state[key].update(history)
            if old in used and "gram" in history:
                state[key]["gram"] = history["gram"].clone()
            used.add(old)
        for i in members:
            groups[i]["stats_owner"] = leader if history or key in by_key else None
            if i != leader:
                pending.pop(keys[i], None)
                for field in fields:
                    state.get(keys[i], {}).pop(field, None)
        if key in by_key:
            params = [p for i in members for p in by_key[keys[i]]]
            updates.append((groups[leader], key, params))
    return updates
