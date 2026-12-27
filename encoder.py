"""Sentence embeddings from a small public encoder, pinned to one revision.

Only the safetensors weights are loaded and no code from the model repository runs. If the
model is not on disk and cannot be fetched, embed() returns None and the study goes on
without that model.
"""
from __future__ import annotations

import os

import numpy as np

from store import DATA

MODEL = "sentence-transformers/all-MiniLM-L6-v2"
REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
FILES = ["config.json", "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json", "vocab.txt",
         "model.safetensors"]


def embed(texts: list[str], offline: bool = False) -> np.ndarray | None:
    try:
        import torch
        from huggingface_hub import snapshot_download
        from transformers import AutoModel, AutoTokenizer
        folder = snapshot_download(MODEL, revision=REVISION, allow_patterns=FILES, cache_dir=DATA / "model",
                                   local_files_only=offline)
        tokens = AutoTokenizer.from_pretrained(folder, trust_remote_code=False)
        model = AutoModel.from_pretrained(folder, trust_remote_code=False, use_safetensors=True).eval()
    except Exception as error:  # offline, missing package or missing file: all mean "no encoder"
        print(f"encoder unavailable ({type(error).__name__}), leaving it out")
        return None
    torch.set_num_threads(int(os.environ.get("THREADS", "2")))
    unique = sorted(set(texts))
    out = []
    with torch.no_grad():
        for i in range(0, len(unique), 32):
            batch = tokens(unique[i:i + 32], padding=True, truncation=True, max_length=128, return_tensors="pt")
            hidden = model(**batch).last_hidden_state
            weight = batch["attention_mask"].unsqueeze(-1).float()
            mean = (hidden * weight).sum(1) / weight.sum(1)
            out.append(torch.nn.functional.normalize(mean, dim=1).numpy())
    table = dict(zip(unique, np.concatenate(out)))
    return np.stack([table[t] for t in texts])
