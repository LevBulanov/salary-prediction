import argparse
from pathlib import Path

import numpy as np
import torch
import yaml
from sklearn.metrics import r2_score
from torch import nn

from .dataset import DIMS, FoldData, fit_stats, project, splits
from .embeddings import features, notebook_features
from .model import SalaryNet, build_dims_from_params
from .preprocessing import TARGET, read_data
from .tune import search, suggest


def make_model(p, stats):
    text, head = build_dims_from_params(p)
    keys = (
        "cat_emb",
        "qwen_proj",
        "num_proj_dim",
        "p_text",
        "p_head",
        "emb_drop",
        "loc_drop",
        "loc_qdim",
        "com_qdim",
    )
    return SalaryNet(
        sum(p[key] for key in DIMS[:3]),
        len(stats["location"]) + 1,
        len(stats["company"]) + 1,
        text_dims=text,
        head_dims=head,
        **{k: p[k] for k in keys},
    )


def optimizer(model, params, n_epochs):
    opt = torch.optim.AdamW(
        model.parameters(),
        lr=params["lr"],
        betas=(0.9, params["beta2"]),
        weight_decay=params["weight_decay"],
    )
    warmup_epochs = int(params["warmup_frac"] * n_epochs)
    cosine = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=max(1, n_epochs - warmup_epochs), eta_min=params["eta_min"]
    )
    if warmup_epochs > 0:
        warmup = torch.optim.lr_scheduler.LinearLR(
            opt, start_factor=0.1, total_iters=warmup_epochs
        )
        sched = torch.optim.lr_scheduler.SequentialLR(
            opt, [warmup, cosine], milestones=[warmup_epochs]
        )
    else:
        sched = cosine

    loss_fn = (
        nn.HuberLoss(delta=params["huber_delta"])
        if params["loss"] == "huber"
        else nn.MSELoss()
    )

    return opt, sched, loss_fn


@torch.inference_mode()
def predict(model, data, idx):
    model.eval()
    return torch.cat([model(x) for x, _ in data.batches(idx, 1024)]).cpu().numpy()


def fit_fold(df, features, train, val, config, device):
    p = config["params"]
    epochs = config["epochs"]
    stats = fit_stats(df.iloc[train], p)
    data = FoldData(df, features, stats, device)
    model = make_model(p, stats).to(device)
    opt, sched, loss = optimizer(model, p, epochs)
    best = None
    for epoch in range(1, epochs + 1):
        model.train()
        for x, y in data.batches(train, p["batch_size"], shuffle=True):
            opt.zero_grad(set_to_none=True)
            loss(model(x), y).backward()
            if p["grad_clip"] > 0:
                nn.utils.clip_grad_norm_(model.parameters(), p["grad_clip"])
            opt.step()
        sched.step()
        score = float(r2_score(df[TARGET].iloc[val], predict(model, data, val)))
        if best is None or score > best["r2"] + 1e-4:
            best = {
                "stats": stats,
                "r2": score,
                "epoch": epoch,
                "weights": {
                    k: v.detach().cpu().clone() for k, v in model.state_dict().items()
                },
            }
        elif epoch - best["epoch"] >= max(4, epochs // 4):
            break
    return best


def train_cv(df, tables, config, device, trial=None):
    torch.manual_seed(config["seed"])
    vectors = project(tables, config["params"])
    folds = []
    scores = []
    for i, (train, val) in enumerate(splits(df, config), 1):
        fold = fit_fold(df, vectors, train, val, config, device)
        scores.append(fold["r2"])
        print(f"Fold {i}: R2={scores[-1]:.4f}, epoch={fold['epoch']}")
        if trial is None:
            folds.append(fold)
        else:
            trial.report(float(np.mean(scores)), i)
            if trial.should_prune():
                import optuna

                raise optuna.TrialPruned()
    print(f"R2: {np.mean(scores):.4f} +/- {np.std(scores):.4f}")
    return {"config": config, "folds": folds, "mean_r2": float(np.mean(scores))}


def main():
    parser = argparse.ArgumentParser(description="Train SalaryNet")
    parser.add_argument("--train", default="datasets/train.csv")
    parser.add_argument("--config", type=Path, default=Path("configs/config.yaml"))
    parser.add_argument("--cache", default="artifacts/cache")
    parser.add_argument("--output", type=Path, default=Path("artifacts/ensemble.pt"))
    parser.add_argument("--trials", type=int, default=0)
    parser.add_argument(
        "--notebook-cache",
        type=Path,
        help="Original notebook arrays in original CSV order",
    )
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text(encoding="utf8"))
    df = read_data(args.train, training=True)
    tables = (
        notebook_features(df, args.notebook_cache, "train")
        if args.notebook_cache
        else features(df, config["encoder"], args.cache)
    )
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if args.trials:

        def objective(trial):
            params = suggest(trial, tables["title"][0].shape[1])
            return train_cv(df, tables, dict(config, params=params), device, trial)[
                "mean_r2"
            ]

        config["params"] = search(objective, args.trials, config["seed"])
    result = train_cv(df, tables, config, device)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(result, args.output)


if __name__ == "__main__":
    main()
