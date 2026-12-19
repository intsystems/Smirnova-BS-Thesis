import csv
import json
from pathlib import Path
from types import SimpleNamespace
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "whole_exp"))

import numpy
import pandas
import pytest

from common import discover_pairs, read_json, write_json
from experiments import run_job
from prepare import assemble, read_inertial
from summarize import summarize
from experiment.data import TARGETS


def settings(tmp_path):
    return SimpleNamespace(
        DATA_ROOT=tmp_path / "data", OUTPUT_ROOT=tmp_path / "output",
        APPLICATIONS=[], SUBJECTS=[], KEYPOINT_CONFIDENCE=0.2,
        EXPERIMENT_DEVICE="cpu", EXPERIMENT={
            "train_fraction": 0.6, "validation_fraction": 0.2,
            "k_grid": [5], "theta_grid": [0.0], "seeds": [0], "threads": 1,
            "methods": ["persistence", "sensor_smap"],
            "training": {"epochs": 1, "eval_every": 1, "batch_size": 0,
                         "learning_rate": 0.005, "lr_step": 500, "lr_gamma": 0.1,
                         "lambda_x": 1., "lambda_y": 1000., "lambda_cov": 0.0001,
                         "lambda_cm_grid": [0.1], "eta": 1., "hidden_width": 16},
        })


def make_pair(configuration, subject=1, application="tv", trial=1):
    root = configuration.DATA_ROOT / application / f"Subject{subject}"
    video = root / "VideoData" / f"video_sub{subject}_{application}{trial}.avi"
    inertial = root / "InertialData" / f"inertial_sub{subject}_{application}{trial}.csv"
    video.parent.mkdir(parents=True, exist_ok=True)
    inertial.parent.mkdir(parents=True, exist_ok=True)
    video.touch()
    inertial.touch()
    return video, inertial


def test_discovery_pairs_by_subject_application_and_trial(tmp_path):
    configuration = settings(tmp_path)
    make_pair(configuration, 1, "tv", 1)
    make_pair(configuration, 1, "tr", 1)
    _, missing = make_pair(configuration, 2, "tv", 2)
    missing.unlink()
    pairs = discover_pairs(configuration)
    assert {pair["recording"] for pair in pairs} == {"cmhad_sub1_tv1", "cmhad_sub1_tr1"}
    assert len(read_json(configuration.OUTPUT_ROOT / "missing_pairs.json")) == 1
    configuration.APPLICATIONS = ["tr"]
    assert len(discover_pairs(configuration)) == 1
    make_pair(configuration, 1, "tv", 1)
    duplicate = configuration.DATA_ROOT / "duplicate/Subject1/VideoData/video_sub1_tr1.avi"
    duplicate.parent.mkdir(parents=True)
    duplicate.touch()
    with pytest.raises(ValueError, match="Duplicate videos"):
        discover_pairs(configuration)


def test_pairing_uses_suffix_when_video_and_csv_are_in_different_folders(tmp_path):
    configuration = settings(tmp_path)
    video, inertial = make_pair(configuration)
    videos = configuration.DATA_ROOT / "all_videos"
    measurements = configuration.DATA_ROOT / "all_measurements"
    videos.mkdir()
    measurements.mkdir()
    video = video.rename(videos / video.name)
    inertial = inertial.rename(measurements / inertial.name)
    pair = discover_pairs(configuration)[0]
    assert pair["video"] == str(video) and pair["inertial"] == str(inertial)


def write_inertial(path, raw):
    with path.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["Time Stamp", *[f"Low Noise Accelerometer {axis}" for axis in "XYZ"],
                         *[f"Gyroscope {axis}" for axis in "XYZ"]])
        writer.writerow(["CAL"] * 7)
        writer.writerow(["milliseconds"] + ["m/(s^2)"] * 3 + ["degrees/s"] * 3)
        writer.writerows(raw)


def test_preparation_is_causal_preserves_gaps_and_units(tmp_path):
    configuration = settings(tmp_path)
    video, inertial = make_pair(configuration)
    raw = numpy.column_stack([1000 + numpy.arange(300) * 20,
                              numpy.arange(1800).reshape(300, 6)])
    write_inertial(inertial, raw)
    imu_time, values = read_inertial(inertial)
    numpy.testing.assert_array_equal(values, raw[:, [3, 2, 1, 6, 5, 4]])
    output = tmp_path / "prepared"
    output.mkdir()
    time = numpy.arange(80) / 15
    confidence = numpy.ones((80, 17))
    confidence[31, 5] = 0.01
    numpy.savez(output / "keypoints.npz", xy=numpy.full((80, 17, 2), 100.),
                confidence=confidence, time=time, width=640, height=480)
    write_json(output / "pose_metadata.json", {})
    pair = {"recording": "cmhad_sub1_tv1", "subject": 1, "application": "tv", "trial": 1,
            "video": str(video), "inertial": str(inertial)}
    path = assemble(pair, output, configuration)
    with numpy.load(path) as data:
        assert not data["valid"][31] and data["valid"][32]
        assert numpy.all(imu_time[data["imu_rows"]] <= data["time"])
        numpy.testing.assert_array_equal(data["y"], values[data["imu_rows"]])
        assert not json.loads(data["metadata"].item())["synchronization_verified"]


def test_method_resume_reuses_only_intact_outputs(tmp_path, monkeypatch):
    configuration = settings(tmp_path)
    source = tmp_path / "recording.npz"
    random = numpy.random.default_rng(2)
    numpy.savez(source, x=random.normal(size=(80, 12)), y=random.normal(size=(80, 6)),
                time=numpy.arange(80) / 15, valid=numpy.ones(80, dtype=bool),
                metadata=json.dumps({"target_columns": TARGETS, "synchronization_verified": False}))
    pair = {"recording": "recording"}
    assert run_job(pair, source, "persistence", 0, configuration) == "completed"

    def forbidden(*args, **kwargs):
        raise AssertionError("A new subprocess was requested")

    monkeypatch.setattr("experiments.subprocess.Popen", forbidden)
    assert run_job(pair, source, "persistence", 0, configuration) == "cached"
    prediction = configuration.OUTPUT_ROOT / "results/recording/persistence_seed0/output/recording/persistence_seed0_predictions.npz"
    prediction.unlink()
    with pytest.raises(AssertionError, match="new subprocess"):
        run_job(pair, source, "persistence", 0, configuration)


def add_summary_pair(configuration, subject, trial, mse):
    pair = {"recording": f"cmhad_sub{subject}_tv{trial}", "application": "tv", "subject": subject, "trial": trial}
    for method in configuration.EXPERIMENT["methods"]:
        directory = configuration.OUTPUT_ROOT / "results" / pair["recording"] / f"{method}_seed0"
        output = directory / "output"
        recording = output / pair["recording"]
        recording.mkdir(parents=True)
        prediction_path = recording / f"{method}_seed0_predictions.npz"
        numpy.savez(prediction_path, prediction=numpy.full((20, 6), numpy.sqrt(mse)),
                    truth=numpy.zeros((20, 6)), target_rows=numpy.arange(80, 100))
        numpy.savez(recording / "preprocessing.npz", y_scale=numpy.ones(6))
        with (output / "metrics.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, ["test_mse_standardized", "n_test"])
            writer.writeheader()
            writer.writerow({"test_mse_standardized": mse, "n_test": 20})
        write_json(directory / "complete.json", {"method": method, "seed": 0})
    return pair


def test_summary_weights_subjects_equally_and_uses_common_records(tmp_path):
    configuration = settings(tmp_path)
    pairs = [add_summary_pair(configuration, 1, 1, 1), add_summary_pair(configuration, 1, 2, 3),
             add_summary_pair(configuration, 2, 1, 10)]
    write_json(configuration.OUTPUT_ROOT / "pairs.json", pairs)
    coverage = summarize(configuration)
    assert coverage["complete"].all()
    mean = pandas.read_csv(configuration.OUTPUT_ROOT / "summary/mean_mse.csv")
    numpy.testing.assert_allclose(mean[configuration.EXPERIMENT["methods"]], 6.)
    # An incomplete pair must be excluded for every method, not just the missing method.
    marker = configuration.OUTPUT_ROOT / "results/cmhad_sub1_tv2/sensor_smap_seed0/complete.json"
    marker.unlink()
    coverage = summarize(configuration)
    assert coverage["complete"].tolist() == [True, False, True]
    mean = pandas.read_csv(configuration.OUTPUT_ROOT / "summary/mean_mse.csv")
    numpy.testing.assert_allclose(mean[configuration.EXPERIMENT["methods"]], 5.5)
