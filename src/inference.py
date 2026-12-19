import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .dataset import FoldData, project
from .embeddings import features, notebook_features
from .preprocessing import read_data
from .train import make_model, predict


def predict_ensemble(df, tables, checkpoint, device):
    p = checkpoint["config"]["params"]
    vectors = project(tables, p)
    predictions = []
    for fold in checkpoint["folds"]:
        model = make_model(p, fold["stats"])
        model.load_state_dict(fold["weights"])
        data = FoldData(df, vectors, fold["stats"], device)
        predictions.append(predict(model.to(device), data, np.arange(len(df))))
        del model, data
    return np.mean(predictions, axis=0, dtype=np.float64)


def main():
    parser = argparse.ArgumentParser(description="Predict log_salary_from")
    parser.add_argument("--test", default="datasets/test.csv")
    parser.add_argument("--checkpoint", default="artifacts/ensemble.pt")
    parser.add_argument("--cache", default="artifacts/cache")
    parser.add_argument("--output", type=Path, default=Path("artifacts/submission.csv"))
    parser.add_argument(
        "--notebook-cache",
        type=Path,
        help="Original notebook arrays in original CSV order",
    )
    args = parser.parse_args()
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    df = read_data(args.test)
    tables = (
        notebook_features(df, args.notebook_cache, "test")
        if args.notebook_cache
        else features(df, checkpoint["config"]["encoder"], args.cache)
    )
    preds = predict_ensemble(
        df, tables, checkpoint, "cuda" if torch.cuda.is_available() else "cpu"
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"prediction": preds}).to_csv(args.output, index_label="index")


if __name__ == "__main__":
    main()
