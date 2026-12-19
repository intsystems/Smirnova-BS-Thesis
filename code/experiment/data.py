"""Validate one prepared video/IMU recording and split its original timeline."""
from dataclasses import dataclass
from pathlib import Path
import hashlib
import json

import numpy as np

TARGETS = ["acc_z", "acc_y", "acc_x", "gyr_z", "gyr_y", "gyr_x"]


def digest(path):
    result = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(chunk)
    return result.hexdigest()


@dataclass
class Series:
    x: np.ndarray
    y: np.ndarray
    time: np.ndarray
    valid: np.ndarray
    report: dict


class Standardizer:
    def fit(self, values):
        if len(values) < 2 or not np.isfinite(values).all():
            raise ValueError("Standardizer requires at least two finite training rows")
        self.mean = values.mean(axis=0)
        self.scale = values.std(axis=0)
        self.scale[self.scale < 1e-12] = 1.0
        return self

    def transform(self, values):
        return (values - self.mean) / self.scale

    def inverse(self, values):
        return values * self.scale + self.mean


def load_npz(path):
    with np.load(path, allow_pickle=False) as z:
        required = {"x", "y", "time", "valid", "metadata"}
        if not required.issubset(z.files):
            raise ValueError(f"NPZ is missing fields: {sorted(required - set(z.files))}")
        x, y, time = (np.asarray(z[k], dtype=float) for k in ["x", "y", "time"])
        valid = np.asarray(z["valid"])
        meta = json.loads(str(z["metadata"].item()))
    if (x.ndim != 2 or x.shape[1] < 4 or y.shape != (len(x), 6)
            or time.shape != (len(x),) or valid.shape != time.shape):
        raise ValueError("NPZ requires x[N,m], m >= 4, y[N,6], time[N], valid[N], metadata JSON")
    if valid.dtype != np.dtype(bool):
        raise ValueError("NPZ valid must be a boolean array")
    if not isinstance(meta, dict):
        raise ValueError("NPZ metadata must be a JSON object")
    if type(meta.get("synchronization_verified")) is not bool:
        raise ValueError("metadata.synchronization_verified must be a JSON boolean")
    if not np.isfinite(time).all() or not np.all(np.diff(time) > 0):
        raise ValueError("NPZ timestamps must be finite and strictly increasing")
    if meta.get("target_columns") != TARGETS:
        raise ValueError(f"Explicit target order required: {TARGETS}")
    valid = valid & np.isfinite(x).all(axis=1) & np.isfinite(y).all(axis=1)
    meta.update(recording=Path(path).stem, input_dimension=x.shape[1], frames=len(x),
                usable_frames=int(valid.sum()), source_sha256={"npz": digest(path)})
    meta["status"] = "timing_verified" if meta["synchronization_verified"] else "unverified_synchronization"
    return Series(x, y, time, valid, meta)


def split_indices(valid, train_fraction, validation_fraction):
    n = len(valid)
    if not (0 < train_fraction < 1 and 0 < validation_fraction < 1 - train_fraction):
        raise ValueError("Need positive train/validation/test fractions")
    train_end = int(n * train_fraction)
    val_end = int(n * (train_fraction + validation_fraction))
    train = np.flatnonzero(valid[:train_end])
    # A one-step forecast requires two consecutive valid frames.
    transitions = valid[:-1] & valid[1:]
    library = np.flatnonzero(transitions[:train_end - 1])
    val = np.flatnonzero(transitions[train_end - 1:val_end - 1]) + train_end - 1
    test = np.flatnonzero(transitions[val_end - 1:]) + val_end - 1
    if len(train) < 30 or len(library) < 20 or len(val) < 5 or len(test) < 5:
        raise ValueError(f"Too few usable samples: train={len(train)}, library={len(library)}, val={len(val)}, test={len(test)}")
    return {"train": train, "library": library, "val": val, "test": test,
            "train_end": train_end, "val_end": val_end}
