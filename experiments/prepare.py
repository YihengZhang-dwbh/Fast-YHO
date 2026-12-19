"""Build a documented new OpenWebText-100K token stream for paired reruns."""
import argparse
from pathlib import Path

import torch

from .common import digest, save, write


def pack(dataset, tokenizer, limit):
    chunks = []
    seen = 0
    for start in range(0, len(dataset), 256):
        texts = dataset[start:start + 256]["text"]
        rows = tokenizer(texts, add_special_tokens=True, truncation=False, verbose=False)["input_ids"]
        chunk = torch.tensor([v for row in rows for v in row], dtype=torch.int32)
        chunks.append(chunk)
        seen += len(chunk)
        if seen >= limit:
            break
    if seen < limit:
        raise ValueError(f"Need {limit} tokens, got {seen}. Check dataset and tokenizer revisions.")
    return torch.cat(chunks)[:limit].clone()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--dataset-revision", default="main")
    parser.add_argument("--tokenizer-revision", default="main")
    args = parser.parse_args()
    path = args.data / "openwebtext-100k_train.bin"
    if path.exists() or path.with_suffix(".json").exists():
        parser.error("Use an empty target directory or reuse the existing training file")
    import datasets
    import transformers
    from huggingface_hub import HfApi

    api = HfApi()
    source, name = "Elriggs/openwebtext-100k", "Qwen/Qwen2.5-0.5B"
    ds = api.dataset_info(source, revision=args.dataset_revision).sha
    rev = api.model_info(name, revision=args.tokenizer_revision).sha
    dataset = datasets.load_dataset(source, split="train", revision=ds)
    tokenizer = transformers.AutoTokenizer.from_pretrained(name, revision=rev, use_fast=True)
    tokens = pack(dataset, tokenizer, 212596 * 512)
    args.data.mkdir(parents=True, exist_ok=True)
    save(path, tokens)
    metadata = dict(dataset=source, dataset_revision=ds, tokenizer=name, tokenizer_revision=rev,
                    tokens=tokens.numel(), data_sha256=digest(path), datasets=datasets.__version__,
                    transformers=transformers.__version__, split="train", rebuilt=True)
    write(path.with_suffix(".json"), metadata)
    print(metadata)


if __name__ == "__main__":
    main()
