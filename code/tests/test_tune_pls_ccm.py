import argparse
import csv
import json

import numpy as np
import pytest
import torch

from experiment.data import TARGETS
from experiment.models import make_autoencoder, set_seed
import run_experiments
import tune_pls_ccm


def test_hidden_width_preserves_k_and_default_architecture():
    device = torch.device("cpu")
    set_seed(0)
    default = make_autoencoder(6, 5, device)
    set_seed(0)
    explicit = make_autoencoder(6, 5, device, hidden_width=5)
    for key, value in default.state_dict().items():
        torch.testing.assert_close(value, explicit.state_dict()[key], rtol=0, atol=0)
    wide = make_autoencoder(6, 5, device, hidden_width=16)
    sample = torch.randn(10, 6)
    assert wide.encode(sample).shape == (10, 5)
    assert wide(sample).shape == (10, 6)
    wide(sample).square().mean().backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in wide.parameters())


def test_search_excludes_test_and_evaluates_only_saved_winner(tmp_path, monkeypatch):
    config = {
        "train_fraction": .6, "validation_fraction": .2, "k_grid": [5],
        "theta_grid": [0.0], "seeds": [0], "threads": 1, "methods": ["sensor_smap"],
        "training": {"epochs": 1, "eval_every": 1, "batch_size": 0,
                     "learning_rate": .001, "lr_step": 500, "lr_gamma": .1,
                     "lambda_x": 1., "lambda_y": 1., "lambda_cov": .1,
                     "lambda_cm_grid": [1.], "eta": 1.},
    }
    rng = np.random.default_rng(42)
    x, y = rng.normal(size=(100, 8)), rng.normal(size=(100, 6))
    x[80:] += 10000
    y[80:] += 10000
    source = tmp_path / "recording.npz"
    np.savez(source, x=x, y=y, time=np.arange(100)/15, valid=np.ones(100, bool),
             metadata=json.dumps({"target_columns": TARGETS, "synchronization_verified": False}))
    baseline_config = tmp_path / "baseline.json"
    baseline_config.write_text(json.dumps(config))
    baseline = tmp_path / "baseline"
    monkeypatch.setattr("sys.argv", ["run_experiments.py", "run", "--config", str(baseline_config),
                                    "--npz", str(source), "--output", str(baseline), "--microtest"])
    run_experiments.main()
    config.update(methods=["pls_ccm"], grid={"hidden_width": [5, 8], "lambda_cm": [1.]})
    config_file = tmp_path / "search.json"
    config_file.write_text(json.dumps(config))
    args = argparse.Namespace(config=config_file, npz=source, baseline=baseline, output=tmp_path/"search")
    tune_pls_ccm.check_manifest(args)
    original_fit = tune_pls_ccm.fit_neural
    widths = []

    def checked_fit(x, y, split, k, seed, penalty, training, device, output):
        assert len(x) == len(y) == 80
        assert not len(split["test"])
        assert np.abs(x).max() < 100 and np.abs(y).max() < 100
        widths.append(training["hidden_width"])
        return original_fit(x, y, split, k, seed, penalty, training, device, output)

    monkeypatch.setattr(tune_pls_ccm, "fit_neural", checked_fit)
    tune_pls_ccm.search(args, config)
    assert widths == [5, 8]
    assert not (args.output/"comparison.csv").exists()
    with (args.output/"search.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 2 and all("test_mse" not in row for row in rows)
    winner = json.loads((args.output/"best.json").read_text())
    assert winner["validation_mse"] == min(float(row["validation_mse"]) for row in rows)

    def forbidden(*args, **kwargs):
        raise AssertionError("A completed trial must not be trained again")

    monkeypatch.setattr(tune_pls_ccm, "fit_neural", forbidden)
    tune_pls_ccm.search(args, config)
    tune_pls_ccm.evaluate(args, config)
    with np.load(args.output/"best_predictions.npz") as pred:
        np.testing.assert_array_equal(pred["target_rows"], np.arange(80, 100))
        np.testing.assert_array_equal(pred["truth"], y[80:])
    report = json.loads((args.output/"evaluation.json").read_text())
    assert report["winner"]["trial"] == winner["trial"]
    monkeypatch.setattr(tune_pls_ccm, "neural_representations", forbidden)
    tune_pls_ccm.evaluate(args, config)

    changed = dict(config, grid={"lambda_cm": [0.]})
    with pytest.raises(ValueError, match="positive"):
        tune_pls_ccm.candidates(changed)
    config_file.write_text(json.dumps(changed))
    with pytest.raises(ValueError, match="changed"):
        tune_pls_ccm.check_manifest(args)
