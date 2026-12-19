import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml
from optuna.trial import FixedTrial

from src.baseline import evaluate
from src.dataset import DIMS, fit_stats
from src.embeddings import Encoder, features
from src.inference import predict_ensemble
from src.preprocessing import clean_text, read_data
from src.train import train_cv
from src.tune import suggest


class PipelineTests(unittest.TestCase):
    def test_config_matches_search_space(self):
        params = yaml.safe_load(Path("configs/config.yaml").read_text(encoding="utf8"))[
            "params"
        ]
        self.assertEqual(suggest(FixedTrial(params), 4096), params)

    def test_cleanup(self):
        self.assertEqual(clean_text(" C++  👋 Python"), "C++ Python")

    def test_parallel_chunks(self):
        from unittest.mock import patch

        for devices in ([0], [0, 1], [0, 1, 2]):
            encoder = Encoder({"devices": devices})
            encoder.models = dict.fromkeys(devices)
            with (
                patch("torch.cuda.device_count", return_value=3),
                patch.object(
                    encoder, "chunk", side_effect=lambda device, texts: np.array(texts)
                ),
            ):
                for n in (1, 5):
                    texts = list(range(n))
                    np.testing.assert_array_equal(encoder(texts), texts)

    def test_cpu_pipeline(self):
        torch.set_num_threads(1)
        with tempfile.TemporaryDirectory(dir=".") as tmp:
            path = Path(tmp)
            data = pd.DataFrame(
                {
                    "title": ["Python", "C++"] * 10,
                    "skills": [None, "SQL"] * 10,
                    "company": ["A", "B"] * 10,
                    "location": "Москва",
                    "experience_from": np.arange(20),
                    "description": "Developer",
                    "salary_from": np.arange(20) + 10,
                }
            )
            data.to_csv(path / "train.csv", index=False)
            df = read_data(path / "train.csv", True)
            self.assertEqual(df.skills_missing.sum(), 10)
            config = yaml.safe_load(
                Path("configs/config.yaml").read_text(encoding="utf8")
            )
            config.update(epochs=2, folds=2, bins=2)
            p = config["params"]
            p.update({key: 8 for key in DIMS})
            p.update(text_w0=16, head_w0=16, hidden=8, com_min_freq=1)
            self.assertNotIn("B", fit_stats(df.iloc[::2], p)["company"])
            self.assertEqual(len(evaluate(df, config)), 2)

            def encode(texts):
                return np.arange(len(texts) * 8, dtype=np.float32).reshape(-1, 8) + 1

            tables = features(df, {}, path, encode)
            features(df, {}, path, lambda _: self.fail("cache miss"))
            result = train_cv(df, tables, config, "cpu")
            del tables
            torch.save(result, path / "weights.pt")
            saved = torch.load(
                path / "weights.pt", weights_only=True, map_location="cpu"
            )
            test = (
                df.iloc[:3]
                .drop(columns=["salary_from", "log_salary_from"])
                .assign(company="New", location="Казань")
            )

            def run(frame):
                return predict_ensemble(
                    frame, features(frame, {}, path, encode), saved, "cpu"
                )

            preds = run(test)
            self.assertEqual(preds.shape, (3,))
            self.assertTrue(np.isfinite(preds).all())
            np.testing.assert_allclose(preds, run(test.iloc[::-1])[::-1], atol=1e-6)
