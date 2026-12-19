import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import argparse
import csv
import importlib.metadata
import json
from pathlib import Path
import platform
import time
import torch
import numpy as np
from experiment.data import TARGETS, Standardizer, digest, load_npz, split_indices
from experiment.forecast import ccm_selection, smap
from experiment.models import LinearPair, fit_neural, neural_decode, neural_representations

ROOT = Path(__file__).resolve().parent
METHODS = ["persistence", "sensor_smap", "raw_smap", "pls", "cca", "ccm", "pls_ae", "pls_ccm"]


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n")


def load_config(path):
    config = json.loads(Path(path).read_text())
    required = ["train_fraction", "validation_fraction", "k_grid", "theta_grid", "seeds", "methods", "training"]
    for key in required:
        if key not in config:
            raise ValueError(f"Missing configuration field: {key}")
    if (not config["methods"] or len(set(config["methods"])) != len(config["methods"])
            or any(m not in METHODS for m in config["methods"])):
        raise ValueError("Use a nonempty list of distinct known methods")
    if (not config["seeds"] or any(type(s) is not int or s < 0 for s in config["seeds"])
            or len(set(config["seeds"])) != len(config["seeds"])):
        raise ValueError("Use distinct nonnegative integer seeds")
    if not config["theta_grid"] or any(not np.isfinite(t) or t < 0 for t in config["theta_grid"]):
        raise ValueError("Nonempty seeds and nonnegative theta_grid required")
    if not config["k_grid"] or any(type(k) is not int or k < 3 for k in config["k_grid"]):
        raise ValueError("k_grid requires integers >= 3")
    if type(config.get("threads", 1)) is not int or config.get("threads", 1) < 1:
        raise ValueError("threads must be a positive integer")
    tr = config["training"]
    for key in ["epochs", "eval_every", "lr_step"]:
        if type(tr[key]) is not int or tr[key] < 1:
            raise ValueError(f"{key} must be a positive integer")
    if type(tr["batch_size"]) is not int or tr["batch_size"] < 0 or tr["batch_size"] == 1:
        raise ValueError("batch_size must be 0 (full batch) or an integer >= 2")
    if any(not np.isfinite(tr[k]) or tr[k] <= 0 for k in ["learning_rate", "lambda_x", "lambda_y", "lambda_cov", "eta", "lr_gamma"]):
        raise ValueError("Training coefficients must be finite and positive")
    if not tr["lambda_cm_grid"] or any(not np.isfinite(v) or v <= 0 for v in tr["lambda_cm_grid"]):
        raise ValueError("PLS-CCM grid must be positive; PLS-AE is the lambda_cm=0 control")
    if "ccm" in config["methods"]:
        for key in ["ccm_embedding", "ccm_delay"]:
            if type(config.get(key)) is not int or config[key] < 1:
                raise ValueError(f"{key} must be a positive integer")
    return config


def preflight(series, config, microtest=False):
    issues = []
    if not series.report["synchronization_verified"] and not microtest:
        issues.append("Synchronization is unverified; prepare and check the video/IMU timing first.")
    if any(k >= min(series.x.shape[1], 6) for k in config["k_grid"]):
        issues.append("The manuscript requires 3 <= k < min(m, 6).")
    split = None
    try:
        split = split_indices(series.valid, config["train_fraction"], config["validation_fraction"])
    except ValueError as exc:
        issues.append(str(exc))
    return split, issues


def audit(args, series, split, issues):
    report = dict(series.report, ready_for_single_recording_run=not issues, issues=issues)
    if split is not None:
        report["split_samples"] = {k: len(split[k]) for k in ["train", "library", "val", "test"]}
    write_json(args.output / "data_audit.json", [report])
    columns = ["recording", "frames", "usable_frames", "input_dimension", "status", "ready_for_single_recording_run"]
    with (args.output / "data_audit.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerow(report)
    print(f"{report['recording']}: {report['usable_frames']}/{len(series.x)} usable frames; {report['status']}", flush=True)
    if issues:
        raise SystemExit("Audit failed: " + " ".join(issues))


def run_recording(args, config, name, device, series, split):
    directory = args.output / name
    directory.mkdir()
    write_json(directory / "data_report.json", series.report)
    sx, sy = Standardizer().fit(series.x[split["train"]]), Standardizer().fit(series.y[split["train"]])
    x = np.nan_to_num(sx.transform(series.x), nan=0.0, posinf=0.0, neginf=0.0)
    y = np.nan_to_num(sy.transform(series.y), nan=0.0, posinf=0.0, neginf=0.0)
    np.savez_compressed(directory / "preprocessing.npz", x_mean=sx.mean, x_scale=sx.scale,
                        y_mean=sy.mean, y_scale=sy.scale, time=series.time,
                        valid=series.valid, **split)
    summaries = []
    for method in config["methods"]:
        seeds = config["seeds"] if method in ["pls_ae", "pls_ccm"] else [0]
        for seed in seeds:
            start = time.perf_counter()
            candidates = []
            winner = None
            best_score = float("inf")
            ks = config["k_grid"] if method in ["pls", "cca", "ccm", "pls_ae", "pls_ccm"] else [None]
            for k in ks:
                penalties = config["training"]["lambda_cm_grid"] if method == "pls_ccm" else [0.0]
                for penalty in penalties:
                    if method in ["pls_ae", "pls_ccm"]:
                        case = directory / f"{method}_seed{seed}_k{k}_cm{penalty:g}"
                        case.mkdir()
                        tr = dict(config["training"], theta_grid=config["theta_grid"])
                        model, selection, history = fit_neural(x, y, split, k, seed, penalty, tr, device, case)
                        write_json(case / "history.json", history)
                        write_json(case / "selection.json", selection)
                        t, u = neural_representations(model, x, y)
                        candidates.append(selection)
                        if selection["validation_mse_standardized"] < best_score:
                            best_score = selection["validation_mse_standardized"]
                            winner = (selection, t, u, model, None)
                    else:
                        model, selected = None, None
                        if method in ["pls", "cca"]:
                            model = LinearPair(method, k).fit(x[split["train"]], y[split["train"]])
                            t, u = model.transform(x, y)
                        else:
                            # smap already includes every column of u; sensor_smap adds no video.
                            t, u = (x[:, :0] if method == "sensor_smap" else x), y
                        if method == "ccm":
                            selected, scores = ccm_selection(x, y, split["train_end"], series.valid, k,
                                                             config["ccm_embedding"], config["ccm_delay"])
                            np.savez_compressed(directory / f"ccm_k{k}.npz", selected=selected, scores=scores)
                        for theta in ([0] if method == "persistence" else config["theta_grid"]):
                            if method == "persistence":
                                prediction = y[split["val"]]
                            else:
                                prediction, _ = smap(t, u, split["library"], split["val"], theta, selected)
                                if model is not None:
                                    prediction = model.decode(prediction)
                            score = float(np.mean((prediction - y[split["val"] + 1]) ** 2))
                            if not np.isfinite(score):
                                raise FloatingPointError(f"Non-finite validation score: {method}")
                            selection = {"validation_mse_standardized": score, "theta": theta, "k": k, "seed": seed, "lambda_cm": penalty}
                            candidates.append(selection)
                            if score < best_score:
                                best_score, winner = score, (selection, t, u, model, selected)

            # Evaluate the validation winner once on the test period.
            selection, t, u, model, selected = winner
            test_start = time.perf_counter()
            if method == "persistence":
                prediction, diagnostics = y[split["test"]], {}
            else:
                prediction, diagnostics = smap(t, u, split["library"], split["test"], selection["theta"], selected)
                if method in ["pls_ae", "pls_ccm"]:
                    prediction = neural_decode(model, prediction)
                elif model is not None:
                    prediction = model.decode(prediction)
            forecast_seconds = time.perf_counter() - test_start
            if not np.isfinite(prediction).all():
                raise FloatingPointError(f"Non-finite test forecast: {method}")
            original_prediction = sy.inverse(prediction)
            target_rows = split["test"] + 1
            truth = series.y[target_rows]
            mse = np.mean((original_prediction - truth) ** 2, axis=0)
            record = {"recording": name, "method": method, "seed": seed,
                      "epoch": selection.get("epoch"), **selection,
                      "smap_state_dimension": None if method == "persistence" else
                          (t.shape[1] if selected is None else selected.shape[1]) + u.shape[1],
                      "test_mse_standardized": float(np.mean((prediction - y[target_rows]) ** 2)),
                      "n_test": len(target_rows), "total_seconds": time.perf_counter() - start,
                      "forecast_seconds": forecast_seconds, "status": series.report["status"],
                      **{f"mse_{col}": float(value) for col, value in zip(TARGETS, mse)}}
            summaries.append(record)
            stem = directory / f"{method}_seed{seed}"
            write_json(str(stem) + "_validation.json", candidates)
            write_json(str(stem) + "_result.json", {**record, "diagnostics": diagnostics})
            np.savez_compressed(str(stem) + "_predictions.npz", prediction=original_prediction, truth=truth,
                                target_rows=target_rows, query_rows=split["test"], time=series.time[target_rows])
            if method in ["pls", "cca"]:
                import joblib
                joblib.dump(model, str(stem) + "_model.joblib")
            print(f"{name} {method} seed={seed} k={selection['k']} val={best_score:.5g} test={record['test_mse_standardized']:.5g}", flush=True)
    return summaries


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["audit", "run"])
    parser.add_argument("--config", type=Path, default=ROOT / "configs/test_1_imu_hand.json")
    parser.add_argument("--npz", type=Path, required=True, help="One prepared synchronized recording")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=["cpu", "cuda", "auto"], default="cpu")
    parser.add_argument("--microtest", action="store_true",
                        help="Technical run only: allow explicitly unverified timing and label all results")
    args = parser.parse_args()
    config = load_config(args.config)
    series = load_npz(args.npz)
    name = args.npz.stem
    if args.microtest:
        series.report["run_purpose"] = "technical_microtest"
        series.report["status"] = "microtest_timing_verified" if series.report["synchronization_verified"] else "microtest_unverified_synchronization"
        print("TECHNICAL MICROTEST: these results are not final study results.", flush=True)
    split, issues = preflight(series, config, microtest=args.microtest)
    if args.command == "run" and issues:
        parser.error(" ".join(issues))
    if args.output.exists() and any(args.output.iterdir()):
        raise FileExistsError("Use a fresh output directory; existing results will not be overwritten")
    args.output.mkdir(parents=True, exist_ok=True)
    if args.command == "audit":
        audit(args, series, split, issues)
        return
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    device = torch.device("cuda:0" if args.device != "cpu" and torch.cuda.is_available() else "cpu")
    torch.set_num_threads(config.get("threads", 1))
    write_json(args.output / "config.json", config)
    versions = {p: importlib.metadata.version(p) for p in ["numpy", "scipy", "scikit-learn", "torch"]}
    write_json(args.output / "environment.json", {"python": platform.python_version(), "platform": platform.platform(),
               "device": str(device), "packages": versions,
               "source_sha256": {str(p.relative_to(ROOT)): digest(p) for p in ROOT.rglob("*.py") if not any(s.startswith('.') for s in p.relative_to(ROOT).parts)},
               "manuscript_sha256": digest(ROOT.parent / "overleaf/main.tex") if (ROOT.parent / "overleaf/main.tex").exists() else None})
    write_json(args.output / "protocol.json", {
        "scope": "single_continuous_recording", "split": "chronological",
        "train_fraction": config["train_fraction"], "validation_fraction": config["validation_fraction"],
        "horizon_rows": 1, "subject_disjoint": False, "smap_library": "training_transitions_only",
        "smap_state": "video_features_plus_all_current_sensor_or_latent_coordinates",
        "run_purpose": "technical_microtest" if args.microtest else "experiment",
        "synchronization_verified": series.report["synchronization_verified"],
    })
    results = run_recording(args, config, name, device, series, split)
    with (args.output / "metrics.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, list(dict.fromkeys(key for row in results for key in row)))
        writer.writeheader()
        writer.writerows(results)
    aggregates = []
    for method in config["methods"]:
        rows = [r for r in results if r["method"] == method]
        a = {"recording": name, "method": method, "n_seeds": len(rows)}
        for col in ["test_mse_standardized"] + ["mse_" + c for c in TARGETS]:
            values = np.array([r[col] for r in rows])
            a[col + "_mean"] = float(values.mean())
            a[col + "_std"] = float(values.std(ddof=1)) if len(values) > 1 else 0.0
        aggregates.append(a)
    write_json(args.output / "aggregate.json", aggregates)
    print(f"Completed. Results: {args.output / 'metrics.csv'}", flush=True)


if __name__ == "__main__":
    main()
