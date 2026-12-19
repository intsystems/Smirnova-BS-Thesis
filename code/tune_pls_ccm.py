"""Search PLS-CCM on validation data, then evaluate the selected checkpoint once."""
import argparse
import csv
import itertools
import json
from pathlib import Path
import time

import numpy as np
import torch

from experiment.data import Standardizer, digest, load_npz, split_indices
from experiment.forecast import smap
from experiment.models import (fit_neural, make_autoencoder, neural_decode,
                               neural_representations)
from run_experiments import load_config, write_json
from torch_models.pls_ae import PLS_AE

ROOT = Path(__file__).resolve().parent


def write_csv(path, rows):
    with Path(path).open("w", newline="") as stream:
        writer = csv.DictWriter(stream, list(dict.fromkeys(k for row in rows for k in row)))
        writer.writeheader()
        writer.writerows(rows)


def candidates(config):
    if config["methods"] != ["pls_ccm"] or config["k_grid"] != [5] or len(config["seeds"]) != 1:
        raise ValueError("This search requires only pls_ccm, k=5 and one fixed seed")
    grid = config["grid"]
    allowed = {"hidden_width", "learning_rate", "lambda_x", "lambda_y",
               "lambda_cov", "lambda_cm", "eta"}
    if not grid or not set(grid).issubset(allowed):
        raise ValueError(f"Search parameters must be from {sorted(allowed)}")
    for key, values in grid.items():
        if not values or any(type(v) not in (int, float) or not np.isfinite(v) or v <= 0 for v in values):
            raise ValueError(f"{key} requires a nonempty list of finite positive numbers")
        if key == "hidden_width" and any(type(v) is not int for v in values):
            raise ValueError("hidden_width requires integers")
    return [dict(zip(grid, values)) for values in itertools.product(*grid.values())]


def prepare(args, config):
    """Require the same data, scaling and split as the saved sensor-only baseline."""
    series = load_npz(args.npz)
    split = split_indices(series.valid, config["train_fraction"], config["validation_fraction"])
    sx = Standardizer().fit(series.x[split["train"]])
    sy = Standardizer().fit(series.y[split["train"]])
    with np.load(args.baseline / args.npz.stem / "preprocessing.npz") as saved:
        for key, value in {"x_mean": sx.mean, "x_scale": sx.scale,
                           "y_mean": sy.mean, "y_scale": sy.scale,
                           "valid": series.valid, "time": series.time,
                           **split}.items():
            np.testing.assert_array_equal(saved[key], value, err_msg=f"Baseline differs: {key}")
    report = json.loads((args.baseline / args.npz.stem / "data_report.json").read_text())
    if report["source_sha256"]["npz"] != digest(args.npz):
        raise ValueError("The baseline was computed on a different NPZ")
    with (args.baseline / "metrics.csv").open() as stream:
        baseline = [r for r in csv.DictReader(stream) if r["method"] == "sensor_smap"]
    if len(baseline) != 1:
        raise ValueError("Expected exactly one saved sensor_smap result")
    x, y = np.nan_to_num(sx.transform(series.x)), np.nan_to_num(sy.transform(series.y))
    return series, split, x, y, sy, baseline[0]


def check_manifest(args):
    source_files = [Path(__file__), ROOT / "run_experiments.py",
                    *sorted((ROOT / "experiment").glob("*.py")),
                    *sorted((ROOT / "torch_models").glob("*.py"))]
    manifest = {"config": digest(args.config), "npz": digest(args.npz),
                "baseline_metrics": digest(args.baseline / "metrics.csv"),
                "source": {str(p.relative_to(ROOT)): digest(p) for p in source_files},
                "torch": torch.__version__}
    args.output.mkdir(parents=True, exist_ok=True)
    path = args.output / "manifest.json"
    if path.exists() and json.loads(path.read_text()) != manifest:
        raise ValueError("Data, config or code changed: choose a new output folder")
    write_json(path, manifest)


def search(args, config):
    grid = candidates(config)
    series, split, x, y, _, baseline = prepare(args, config)
    # The training function never receives the held-out tail, even for encoding.
    x, y = x[:split["val_end"]], y[:split["val_end"]]
    fit_split = dict(split, test=np.array([], dtype=int))
    reference = float(baseline["validation_mse_standardized"])
    write_json(args.output / "protocol.json", {
        "method": "pls_ccm", "k": 5, "seed": config["seeds"][0],
        "selection": "minimum validation forecast MSE; test excluded from search",
        "synchronization_verified": series.report["synchronization_verified"],
        "baseline": "saved sensor_smap", "baseline_validation_mse": reference,
        "n_candidates": len(grid), "train_fraction": config["train_fraction"],
        "validation_fraction": config["validation_fraction"],
    })
    print(f"PLS-CCM: {len(grid)} candidates; k=5; sensor_smap validation MSE={reference:.6f}", flush=True)
    results = []
    for number, params in enumerate(grid, 1):
        trial = f"trial_{number:03d}"
        directory = args.output / trial
        directory.mkdir(exist_ok=True)
        result_file = directory / "result.json"
        if result_file.exists():
            row = json.loads(result_file.read_text())
        else:
            started = time.perf_counter()
            training = dict(config["training"], theta_grid=config["theta_grid"])
            training.update({k: v for k, v in params.items() if k != "lambda_cm"})
            penalty = params.get("lambda_cm", training["lambda_cm_grid"][0])
            write_json(directory / "parameters.json", {**training, "lambda_cm": penalty})
            row = {"trial": trial, **params}
            try:
                model, selection, history = fit_neural(
                    x, y, fit_split, 5, config["seeds"][0], penalty,
                    training, torch.device("cpu"), directory)
                with torch.no_grad():
                    recovered = model.y_autoenc(torch.as_tensor(y, dtype=torch.float32)).numpy()
                row.update(status="ok", validation_mse=selection["validation_mse_standardized"],
                           epoch=selection["epoch"], theta=selection["theta"],
                           train_reconstruction_mse=float(np.mean((recovered[split["train"]] - y[split["train"]])**2)),
                           validation_reconstruction_mse=float(np.mean((recovered[split["val"]+1] - y[split["val"]+1])**2)))
                write_json(directory / "history.json", history)
            except (FloatingPointError, np.linalg.LinAlgError) as error:
                row.update(status="failed", error=str(error))
            row["seconds"] = time.perf_counter() - started
            write_json(result_file, row)
        results.append(row)
        write_csv(args.output / "search.csv", results)
        score = f"val={row['validation_mse']:.6f}" if row["status"] == "ok" else row["error"]
        print(f"[{number}/{len(grid)}] {trial} {params}: {score}", flush=True)
    successful = [r for r in results if r["status"] == "ok"]
    if not successful:
        raise RuntimeError("All candidates failed; inspect search.csv")
    winner = min(successful, key=lambda r: r["validation_mse"])
    write_json(args.output / "best.json", winner)
    print(f"Selected {winner['trial']}: validation MSE={winner['validation_mse']:.6f}; test not evaluated", flush=True)


def evaluate(args, config):
    """Evaluate only the winner already written by search; reuse its saved test result."""
    winner = json.loads((args.output / "best.json").read_text())
    checkpoint = args.output / winner["trial"] / "checkpoint.pt"
    identity = {"trial": winner["trial"], "checkpoint_sha256": digest(checkpoint)}
    completed = args.output / "evaluation.json"
    if completed.exists():
        if json.loads(completed.read_text())["winner"] != identity:
            raise ValueError("The selected model changed after test evaluation; use a new experiment")
        print(f"Using saved test comparison: {args.output / 'comparison.csv'}", flush=True)
        return
    series, split, x, y, sy, baseline = prepare(args, config)
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    width = state["hidden_width"]
    xe = make_autoencoder(x.shape[1], 5, torch.device("cpu"), hidden_width=width)
    ye = make_autoencoder(6, 5, torch.device("cpu"), hidden_width=width)
    xe.load_state_dict(state["x"])
    ye.load_state_dict(state["y"])
    model = PLS_AE(xe, ye)  # Prediction uses the encoders/decoders trained by PLS-CCM.
    t, u = neural_representations(model, x, y)
    pred, _ = smap(t, u, split["library"], split["test"], state["selection"]["theta"])
    pred = neural_decode(model, pred)
    if not np.isfinite(pred).all():
        raise FloatingPointError("Non-finite test predictions")
    ids = split["test"] + 1
    score = float(np.mean((pred-y[ids])**2))
    with np.load(args.baseline / args.npz.stem / "sensor_smap_seed0_predictions.npz") as saved:
        np.testing.assert_array_equal(saved["target_rows"], ids)
        np.testing.assert_array_equal(saved["truth"], series.y[ids])
        baseline_score = float(np.mean(((saved["prediction"]-saved["truth"])/sy.scale)**2))
        np.testing.assert_allclose(baseline_score, float(baseline["test_mse_standardized"]), rtol=1e-12)
    rows = [{"method": "sensor_smap (saved)", "validation_mse": float(baseline["validation_mse_standardized"]),
             "test_mse": baseline_score},
            {"method": "pls_ccm (selected by validation)", "validation_mse": winner["validation_mse"],
             "test_mse": score}]
    write_csv(args.output / "comparison.csv", rows)
    np.savez_compressed(args.output / "best_predictions.npz", prediction=sy.inverse(pred),
                        truth=series.y[ids], target_rows=ids, time=series.time[ids])
    write_json(completed, {"winner": identity, "comparison": rows,
                          "n_test": len(ids), "synchronization_verified": series.report["synchronization_verified"]})
    print(f"TEST: PLS-CCM={score:.6f}; saved sensor_smap={baseline_score:.6f}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["search", "evaluate"])
    for name in ["config", "npz", "baseline", "output"]:
        parser.add_argument("--" + name, required=True, type=Path)
    args = parser.parse_args()
    config = load_config(args.config)
    candidates(config)
    torch.set_num_threads(config.get("threads", 1))
    check_manifest(args)
    (search if args.command == "search" else evaluate)(args, config)


if __name__ == "__main__":
    main()
