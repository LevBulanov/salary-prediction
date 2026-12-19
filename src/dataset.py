from collections import Counter

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import StratifiedKFold

from .preprocessing import FIELDS, TARGET

DIMS = ["title_dim", "skills_dim", "desc_dim", "loc_qdim", "com_qdim"]


def splits(df, config):
    y = df[TARGET]
    folds = config["folds"]
    if folds < 2 or len(df) < 2 * folds or y.nunique() < 2:
        raise ValueError("Need at least two rows per fold and a nonconstant target")
    for q in range(config["bins"], 0, -1):
        bins = pd.qcut(y, q, labels=False, duplicates="drop")
        if bins.value_counts().min() >= folds:
            break
    return StratifiedKFold(folds, shuffle=True, random_state=config["seed"]).split(
        df, bins
    )


def fit_stats(train, p):
    def vocab(values, minimum):
        names = [k for k, n in Counter(values).items() if n >= minimum]
        return {str(k): i for i, k in enumerate(names, 1)}

    return {
        "location": vocab(train.location, p["loc_min_freq"]),
        "company": vocab(train.company, p["com_min_freq"]),
        "mu": float(train.experience_from.mean()),
        "sigma": float(train.experience_from.std()),
    }


def project(tables, p):
    """Truncate before L2 normalization. Keep category tables compact."""
    result = {}
    for field, key in zip(FIELDS, DIMS):
        matrix, ids = tables[field]
        if not 0 < p[key] <= matrix.shape[1]:
            raise ValueError(f"Invalid {key} for embedding width {matrix.shape[1]}")
        x = matrix[:, : p[key]].astype(np.float32)
        x /= np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)
        result[field] = (x, ids)
    return result


class FoldData:
    """Keep tensors on the training device and gather category vectors by ID."""

    def __init__(self, df, features, stats, device):
        def tensor(x):
            return torch.as_tensor(x, device=device)

        def category(field):
            return tensor(
                np.array([stats[field].get(v, 0) for v in df[field]], dtype=np.int64)
            )

        def vectors(field):
            x, ids = features[field]
            return x[ids]

        self.text = tensor(np.concatenate([vectors(k) for k in FIELDS[:3]], axis=1))
        self.loc = category("location")
        self.com = category("company")
        self.tables = [
            (tensor(x), tensor(ids))
            for x, ids in (features["location"], features["company"])
        ]
        exp = (df.experience_from - stats["mu"]) / (stats["sigma"] + 1e-6)
        self.nums = tensor(np.column_stack([exp, df.skills_missing]).astype(np.float32))
        self.y = (
            tensor(df[TARGET].to_numpy(dtype=np.float32, copy=True))
            if TARGET in df
            else None
        )

    def batches(self, idx, size, shuffle=False):
        idx = torch.as_tensor(idx, device=self.text.device)
        if shuffle:
            idx = idx[torch.randperm(len(idx), device=idx.device)]
        for b in idx.split(size):
            loc, com = [x[ids[b]] for x, ids in self.tables]
            yield (
                (self.text[b], self.loc[b], self.com[b], loc, com, self.nums[b]),
                self.y[b] if self.y is not None else None,
            )
