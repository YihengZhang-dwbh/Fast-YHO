"""Rebuild or verify the paper's OpenWebText-100K training and validation streams."""
import argparse
import hashlib
import os
from pathlib import Path

import numpy as np
import torch

DATA = "Elriggs/openwebtext-100k"
REV = "2b7bfd980d5227806de62ac735f40712a4881273"
FILE = "train-00000-of-00001-10a4de027237eace.parquet"
TOK = "Qwen/Qwen2.5-0.5B"
TOK_REV = "060db6499f32faf8b98477b0a26969ef7d8b9987"
EXPECTED = {
    "train": (108849244, "741cea283ca15ff96d4a472d72a6ccc2e8d53c7669c8a49a96b4bf676fdacc51"),
    "val": (94329, "7c12269e582940276b1c3be2921caee36c6cc18dc1179cd83e4ea499dc57a110"),
}


def split_indices():
    # Equivalent to train_test_split(test_size=.0005, seed=2357, shuffle=True).
    order = np.random.default_rng(2357).permutation(100000)
    return {"val": order[:50], "train": order[50:]}


def pack(docs, indices):
    return np.concatenate([docs[i] for i in indices]).astype("<i4", copy=False)


def verify(ids, split):
    # The reference used torch.save(list). Compare values independent of container.
    ids = np.asarray(ids)
    if ids.ndim != 1 or ids.dtype.kind not in "iu" or ids.size != EXPECTED[split][0]:
        raise ValueError(f"{split}: expected {EXPECTED[split][0]} integer token IDs in one dimension")
    if ids.min() < 0 or ids.max() >= 151936:
        raise ValueError(f"{split}: token ID out of range")
    ids = np.ascontiguousarray(ids, dtype="<i4")
    digest = hashlib.sha256(memoryview(ids).cast("B")).hexdigest()
    if digest != EXPECTED[split][1]:
        raise ValueError(f"{split} token order or content differs from the paper. SHA256 {digest}")
    print(f"Verified {split}: {len(ids)} tokens, SHA256 {digest}", flush=True)


def rebuild(source):
    import pyarrow.parquet as pq
    from transformers import AutoTokenizer

    if source:
        parquet = source / FILE
        tokenizer = AutoTokenizer.from_pretrained(str(source / "Qwen"), local_files_only=True, use_fast=True)
    else:
        from huggingface_hub import hf_hub_download
        parquet = hf_hub_download(DATA, "data/" + FILE, repo_type="dataset", revision=REV)
        tokenizer = AutoTokenizer.from_pretrained(TOK, revision=TOK_REV, use_fast=True)
    ds = pq.ParquetFile(parquet)
    if ds.metadata.num_rows != 100000:
        raise ValueError("Expected 100,000 documents")
    docs = []
    for batch in ds.iter_batches(batch_size=256, columns=["text"]):
        rows = tokenizer(batch.column("text").to_pylist(), add_special_tokens=True,
                         truncation=False, verbose=False)["input_ids"]
        docs.extend(np.asarray(row, dtype="<i4") for row in rows)
        if len(docs) % 12800 == 0 or len(docs) == 100000:
            print(f"Tokenized {len(docs):,} / 100,000 documents", flush=True)
    streams = {split: pack(docs, indices) for split, indices in split_indices().items()}
    for split, ids in streams.items():
        verify(ids, split)
    return streams


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", type=Path, default=Path("data"), help="Directory for both .bin files")
    modes = ap.add_mutually_exclusive_group()
    modes.add_argument("--source", type=Path, help="Local directory with the parquet file and Qwen/ tokenizer")
    modes.add_argument("--verify-only", action="store_true", help="Check both existing trusted files offline")
    args = ap.parse_args()
    paths = {s: args.data / f"openwebtext-100k_{s}.bin" for s in EXPECTED}
    if args.verify_only:
        for split, path in paths.items():
            if not path.is_file():
                ap.error(f"Missing {path}")
            verify(torch.load(path, map_location="cpu", weights_only=True), split)
        return
    if any(p.exists() or p.with_suffix(".json").exists() for p in paths.values()):
        ap.error("Use a fresh directory or check an existing pair with --verify-only.")
    streams = rebuild(args.source)
    args.data.mkdir(parents=True, exist_ok=True)
    for split, ids in streams.items():
        with paths[split].open("xb") as f:
            torch.save(torch.from_numpy(ids), f)
        loaded = torch.load(paths[split], map_location="cpu", weights_only=True)
        if not np.array_equal(loaded.numpy(), ids):
            raise ValueError(f"{split} serialization check failed")
        print("Saved and checked", paths[split], flush=True)


if __name__ == "__main__":
    os.environ.setdefault("RAYON_NUM_THREADS", "6")
    main()
