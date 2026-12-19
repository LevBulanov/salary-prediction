"""Cache one embedding table per ordered set of unique strings."""

import hashlib
import itertools
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .preprocessing import FIELDS, make_com_phrase, make_loc_phrase


class Encoder:
    def __init__(self, config):
        self.config = config
        self.models = {}

    def load(self, device):
        from transformers import AutoModel, AutoTokenizer, BitsAndBytesConfig

        name = self.config["model"]
        tok = AutoTokenizer.from_pretrained(name, padding_side="left")
        options = {}
        if self.config["int8"]:
            options["quantization_config"] = BitsAndBytesConfig(load_in_8bit=True)
        model = AutoModel.from_pretrained(
            name,
            device_map={"": device},
            torch_dtype=torch.float16,
            attn_implementation="sdpa",
            **options,
        ).eval()
        return tok, model

    @torch.inference_mode()
    def chunk(self, device, texts):
        tokenizer, model = self.models[device]
        size = self.config["batch_size"]
        outputs = []
        for start in range(0, len(texts), size):
            batch = tokenizer(
                texts[start : start + size],
                padding=True,
                truncation=True,
                max_length=self.config["max_length"],
                return_tensors="pt",
            ).to(device)
            outputs.append(
                model(**batch).last_hidden_state[:, -1].float().cpu().numpy()
            )
        return np.concatenate(outputs)

    def __call__(self, texts):
        devices = self.config["devices"][: len(texts)]
        if (
            not devices
            or len(set(devices)) != len(devices)
            or any(d < 0 or d >= torch.cuda.device_count() for d in devices)
        ):
            raise RuntimeError(
                "Check CUDA and encoder.devices in config.yaml. Cached vectors do not require CUDA."
            )
        for d in devices:
            if d not in self.models:
                self.models[d] = self.load(d)
        bounds = np.linspace(0, len(texts), len(devices) + 1, dtype=int)
        chunks = [texts[a:b] for a, b in itertools.pairwise(bounds)]
        with ThreadPoolExecutor(len(devices)) as pool:
            return np.concatenate(list(pool.map(self.chunk, devices, chunks)))


def features(df, config, cache, encoder=None):
    cache = Path(cache)
    cache.mkdir(parents=True, exist_ok=True)
    encoder = encoder or Encoder(config)
    tables = {}
    for field in FIELDS:
        indices, names = pd.factorize(df[field], sort=True)
        template = {"location": make_loc_phrase, "company": make_com_phrase}.get(
            field, str
        )
        texts = [template(name) or " " for name in names]
        key = json.dumps([config, texts], sort_keys=True, ensure_ascii=False).encode()
        path = cache / f"{field}-{hashlib.sha256(key).hexdigest()}.npy"
        if not path.exists():
            values = encoder(texts)
            tmp = path.with_suffix(".tmp.npy")
            np.save(tmp, values, allow_pickle=False)
            tmp.replace(path)
        values = np.load(path, allow_pickle=False, mmap_mode="r")
        if (
            values.ndim != 2
            or len(values) != len(names)
            or not np.isfinite(values).all()
        ):
            raise ValueError(f"Invalid cache: {path}")
        tables[field] = (values, indices)
    return tables


def notebook_features(df, folder, split):
    """Use original row-aligned arrays only with the original CSV order."""
    folder = Path(folder)
    tables = {}
    for field, stem in zip(FIELDS, ["title", "skills", "desc", "loc", "com"]):
        if field in ("location", "company"):
            names = json.loads(
                (folder / f"{stem}_names.json").read_text(encoding="utf8")
            )
            lookup = {name: i for i, name in enumerate(names)}
            ids = np.array([lookup[name] for name in df[field]], dtype=np.int64)
            path = folder / f"{stem}_qwen.npy"
            expected = len(names)
        else:
            ids = np.arange(len(df))
            path = folder / f"emb_{stem}_{split}.npy"
            expected = len(df)
        matrix = np.load(path, mmap_mode="r", allow_pickle=False)
        if matrix.ndim != 2 or len(matrix) != expected:
            raise ValueError(f"Unexpected embedding shape in {path}")
        tables[field] = (matrix, ids)
    return tables
