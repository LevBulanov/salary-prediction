import optuna


def suggest(trial, width):
    dims = [d for d in (128, 256, 512, 1024, 2048, 4096) if d <= width] or [width]
    trial.suggest_int("text_depth", 2, 4)
    trial.suggest_int("head_depth", 1, 3)
    trial.suggest_categorical("text_w0", [512, 768, 1024])
    trial.suggest_categorical("head_w0", [128, 192, 256])
    trial.suggest_categorical("hidden", [128, 192, 256, 320])
    for key in ("title_dim", "skills_dim", "desc_dim", "loc_qdim", "com_qdim"):
        trial.suggest_categorical(key, dims)
    trial.suggest_categorical("cat_emb", [16, 32, 48, 64])
    trial.suggest_categorical("qwen_proj", [16, 32, 64])
    trial.suggest_categorical("num_proj_dim", [16, 32, 64])
    trial.suggest_float("p_text", 0.0, 0.7, step=0.05)
    trial.suggest_float("p_head", 0.0, 0.5, step=0.05)
    trial.suggest_float("emb_drop", 0.0, 0.4, step=0.05)
    trial.suggest_float("loc_drop", 0.0, 0.6, step=0.05)
    trial.suggest_float("lr", 3e-4, 3e-3, log=True)
    trial.suggest_float("weight_decay", 1e-3, 5e-2, log=True)
    trial.suggest_float("eta_min", 1e-6, 1e-4, log=True)
    trial.suggest_float("warmup_frac", 0.0, 0.15)
    trial.suggest_float("grad_clip", 0.0, 5.0)
    trial.suggest_float("beta2", 0.99, 0.999)
    trial.suggest_categorical("loss", ["mse", "huber"])
    trial.suggest_float("huber_delta", 0.3, 1.5)
    trial.suggest_categorical("batch_size", [256, 512, 1024, 2048])
    trial.suggest_int("com_min_freq", 3, 10)
    trial.suggest_int("loc_min_freq", 1, 3)
    return trial.params


def search(objective, trials, seed):
    study = optuna.create_study(
        direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=seed),
        pruner=optuna.pruners.MedianPruner(),
    )
    study.optimize(objective, n_trials=trials)
    return study.best_params
