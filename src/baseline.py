import argparse
from pathlib import Path

import numpy as np
import yaml
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score
from sklearn.pipeline import make_pipeline

from .dataset import splits
from .preprocessing import FIELDS, TARGET, read_data


def evaluate(df, config):
    text = df[FIELDS].agg(" ".join, axis=1)
    scores = []
    for train, val in splits(df, config):
        model = make_pipeline(
            TfidfVectorizer(sublinear_tf=True, max_features=100000),
            Ridge(solver="lsqr"),
        )
        model.fit(text.iloc[train], df[TARGET].iloc[train])
        scores.append(r2_score(df[TARGET].iloc[val], model.predict(text.iloc[val])))
    print(f"TF-IDF + Ridge R2: {np.mean(scores):.4f} +/- {np.std(scores):.4f}")
    return scores


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate a text-only baseline")
    parser.add_argument("--train", default="datasets/train.csv")
    parser.add_argument("--config", type=Path, default=Path("configs/config.yaml"))
    args = parser.parse_args()
    evaluate(
        read_data(args.train, training=True),
        yaml.safe_load(args.config.read_text(encoding="utf8")),
    )
