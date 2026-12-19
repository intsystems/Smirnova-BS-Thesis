"""One-person UTD-MHAD technical run with AlphaPose FastPose on CPU.

Downloads pinned upstream layers/transforms and the official COCO-17 checkpoint.
Uses a fixed person box reviewed on a11_s6_t3 instead of a detector. The FastPose
inference topology matches upstream fastpose.py; ImageNet initialization is
unnecessary because a complete trained state_dict is loaded with strict=True.
The two streams are provisionally assumed to start together at 15/50 Hz (video
rate is read from the file). This assumption is NEVER marked verified.
"""
import argparse
import csv
from datetime import datetime
import importlib
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import time
import types
from urllib.request import Request, urlopen

import cv2
import numpy as np
from scipy.io import loadmat
import torch
from torch import nn

from experiment.data import TARGETS, digest, split_indices

ROOT = Path(__file__).resolve().parent
COMMIT = "c60106d19afb443e964df6f06ed1842962f5f1f7"
MODEL_ID = "1kQhnMRURFiy7NsdS8EFL-8vtqEXOgECn"
MODEL_SHA = "42808e905aa20133a89a6a2cba073265a2ce35fabe65edffd9f153ef5846b7b0"
SOURCE_HASHES = {
    "alphapose/models/layers/DUC.py": "64721bad314b6b1e7cce4faadbb21bfd67770d41d79955d15cc02bf4584a8a2a",
    "alphapose/models/layers/SE_Resnet.py": "d239a3ca0d925a40a7a82a6fe1b7533325e2598320087667b83f57c3df542a18",
    "alphapose/models/layers/SE_module.py": "c99ad848a0ffa4a625a6fb5ae6ed3e662dd5231c6c082d40a5ee0a25c90d88be",
    "alphapose/models/fastpose.py": "a7c13b5c1ebd3e081082549fd97326fbfb85af4110888231719c859bdac3b159",
    "alphapose/utils/bbox.py": "190436445493f8ff08db86f64dca9c8fbc2198a11827a8a60d5d1e947c08bdf3",
    "alphapose/utils/transforms.py": "d60227eae29d06a01eb72625da95ebdb476c61552e9df501825e6e7ae7b79280",
    "LICENSE": "08fded547a858988650c9468da90e76f0025065ea3e69fd0266e32e87f3d95d6",
}
ARM_JOINTS = [5, 6, 7, 8, 9, 10]
ARM_NAMES = ["left_shoulder", "right_shoulder", "left_elbow", "right_elbow", "left_wrist", "right_wrist"]


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n")


def download_checked(url, path, expected_sha):
    if path.is_file() and digest(path) == expected_sha:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(path.name + ".partial")
    for attempt in range(1, 4):
        print(f"Downloading {path.name} (attempt {attempt}/3)", flush=True)
        try:
            request = Request(url, headers={"User-Agent": "Mozilla/5.0 PLS-CCM-microtest"})
            with urlopen(request, timeout=60) as response, partial.open("wb") as stream:
                total = 0
                while chunk := response.read(1024 * 1024):
                    stream.write(chunk)
                    total += len(chunk)
                    if total % (32 * 1024 * 1024) == 0:
                        print(f"  {total // (1024 * 1024)} MiB", flush=True)
            if digest(partial) != expected_sha:
                raise RuntimeError(f"Checksum mismatch for {path.name}; download may have returned an error page")
            partial.replace(path)
            return
        except (OSError, RuntimeError) as error:
            if attempt == 3:
                raise
            print(f"Download failed: {error}; retrying", flush=True)
            time.sleep(attempt * 2)
        finally:
            partial.unlink(missing_ok=True)


def load_source(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def load_fastpose(cache):
    for name, sha in SOURCE_HASHES.items():
        download_checked(f"https://raw.githubusercontent.com/MVIG-SJTU/AlphaPose/{COMMIT}/{name}", cache / name, sha)
    checkpoint = cache / "fast_res50_256x192.pth"
    download_checked(f"https://drive.usercontent.google.com/download?id={MODEL_ID}&export=download&confirm=t", checkpoint, MODEL_SHA)

    # Import only the upstream layers needed by this non-DCN model.
    package = types.ModuleType("_microtest_alphapose_layers")
    package.__path__ = [str(cache / "alphapose/models/layers")]
    sys.modules[package.__name__] = package
    SEResnet = importlib.import_module(package.__name__ + ".SE_Resnet").SEResnet
    DUC = importlib.import_module(package.__name__ + ".DUC").DUC

    class FastPoseInference(nn.Module):
        def __init__(self):
            super().__init__()
            self.preact = SEResnet("resnet50")
            self.suffle1 = nn.PixelShuffle(2)
            self.duc1 = DUC(512, 1024, upscale_factor=2)
            self.duc2 = DUC(256, 512, upscale_factor=2)
            self.conv_out = nn.Conv2d(128, 17, kernel_size=3, stride=1, padding=1)

        def forward(self, x):
            return self.conv_out(self.duc2(self.duc1(self.suffle1(self.preact(x)))))

    model = FastPoseInference()
    model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True), strict=True)
    model.eval()
    transforms = load_source("_microtest_alphapose_transforms", cache / "alphapose/utils/transforms.py")
    bbox = load_source("_microtest_alphapose_bbox", cache / "alphapose/utils/bbox.py")
    return model, transforms, bbox


def extract_pose(video, output, cache, person_box, threshold):
    model, transforms, bbox_tools = load_fastpose(cache)
    x1, y1, x2, y2 = person_box
    if x2 <= x1 or y2 <= y1:
        raise ValueError("Person box must have positive width and height")
    center, scale = bbox_tools._box_to_center_scale(x1, y1, x2-x1, y2-y1, 192/256)
    transform = transforms.get_affine_transform(center, scale, 0, [192, 256])
    crop_box = bbox_tools._center_scale_to_box(center, scale)
    cap = cv2.VideoCapture(str(video))
    overlay = None
    points, scores, previews = [], [], []
    try:
        if not cap.isOpened():
            raise RuntimeError(f"Cannot open {video}")
        fps = cap.get(cv2.CAP_PROP_FPS)
        if not np.isfinite(fps) or fps <= 0:
            raise ValueError("Video has no usable FPS metadata")
        expected = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        width, height = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        overlay = cv2.VideoWriter(str(output / "pose_overlay.avi"), cv2.VideoWriter_fourcc(*"MJPG"), fps, (width, height))
        if not overlay.isOpened():
            raise RuntimeError("Could not create pose_overlay.avi")
        preview_indices = set(np.linspace(0, max(0, expected-1), 6).round().astype(int))
        with torch.inference_mode():
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                if frame.shape[:2] != (height, width):
                    raise ValueError("Video frame size changed")
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                crop = cv2.warpAffine(rgb, transform, (192, 256), flags=cv2.INTER_LINEAR)
                tensor = transforms.im_to_torch(crop)
                tensor -= torch.tensor([0.406, 0.457, 0.480])[:, None, None]
                heatmaps = model(tensor.unsqueeze(0))[0]
                xy, confidence = transforms.heatmap_to_coord_simple(heatmaps, crop_box)
                points.append(xy)
                scores.append(confidence[:, 0])
                for a, b in [(5, 6), (5, 7), (7, 9), (6, 8), (8, 10)]:
                    if min(confidence[a, 0], confidence[b, 0]) >= threshold:
                        cv2.line(frame, tuple(np.rint(xy[a]).astype(int)), tuple(np.rint(xy[b]).astype(int)), (40, 210, 40), 2)
                for j in ARM_JOINTS:
                    color = (40, 210, 40) if confidence[j, 0] >= threshold else (0, 0, 255)
                    cv2.circle(frame, tuple(np.rint(xy[j]).astype(int)), 4, color, -1)
                index = len(points)-1
                cv2.putText(frame, f"Frame {index}; FastPose COCO-17", (12, 24), cv2.FONT_HERSHEY_SIMPLEX, .6, (255, 255, 255), 2)
                overlay.write(frame)
                if index in preview_indices:
                    previews.append(cv2.resize(frame, (480, 360)))
                if len(points) % 10 == 0:
                    print(f"Pose frames: {len(points)}/{expected}", flush=True)
    finally:
        cap.release()
        if overlay is not None:
            overlay.release()
    if not points or (expected > 0 and len(points) != expected):
        raise RuntimeError(f"Decoded {len(points)} frames; metadata declared {expected}")
    points, scores = np.asarray(points), np.asarray(scores)
    np.savez_compressed(output / "keypoints.npz", xy=points, confidence=scores,
                        frame_index=np.arange(len(points)), fps=fps)
    if len(previews) == 6:
        cv2.imwrite(str(output / "pose_preview.jpg"), np.vstack([np.hstack(previews[:3]), np.hstack(previews[3:])]))
    return points, scores, fps, width, height


def assemble_npz(video, inertial, output, points, scores, fps, width, height, threshold, person_box):
    """Nominal shared origin; causal previous-sample IMU matching, no interpolation."""
    if video.stem.removesuffix("_color") != inertial.stem.removesuffix("_inertial"):
        raise ValueError("Video and IMU trial identifiers differ")
    raw = np.asarray(loadmat(inertial)["d_iner"], dtype=float)
    if raw.ndim != 2 or raw.shape[1] != 6 or not np.isfinite(raw).all():
        raise ValueError("Expected finite d_iner[N,6]")
    time = np.arange(len(points), dtype=float) / fps
    imu_rows = np.floor(time * 50 + 1e-9).astype(int)
    in_range = imu_rows < len(raw)
    y = np.full((len(points), 6), np.nan)
    y[in_range] = raw[imu_rows[in_range]][:, [2, 1, 0, 5, 4, 3]]
    chosen = points[:, ARM_JOINTS]
    x = chosen.reshape(len(points), -1).astype(float)
    valid = (in_range & np.isfinite(x).all(axis=1)
             & np.isfinite(scores[:, ARM_JOINTS]).all(axis=1)
             & (scores[:, ARM_JOINTS] >= threshold).all(axis=1)
             & (chosen[:, :, 0] >= 0).all(axis=1) & (chosen[:, :, 0] < width).all(axis=1)
             & (chosen[:, :, 1] >= 0).all(axis=1) & (chosen[:, :, 1] < height).all(axis=1))
    metadata = {
        "dataset": "UTD-MHAD", "recording_id": video.stem.removesuffix("_color"),
        "target_columns": TARGETS, "target_units": ["g"]*3 + ["degrees/s"]*3,
        "synchronization_verified": False, "run_purpose": "technical_microtest",
        "alignment": {"method": "assumed_common_start_causal_previous_imu_sample",
                      "video_fps_from_file": fps, "imu_nominal_hz": 50,
                      "offset_seconds_assumed": 0, "offset_measured": False,
                      "time_stretching": False, "interpolation": False},
        "pose": {"model": "AlphaPose FastPose ResNet50 COCO-17", "upstream_commit": COMMIT,
                 "checkpoint_sha256": MODEL_SHA, "detector": None,
                 "fixed_person_box_xyxy": person_box, "flip_test": False,
                 "selected_joints": ARM_NAMES, "confidence_threshold": threshold,
                 "feature_units": "pixels", "missing_keypoints_filled": False},
        "source_sha256": {"video": digest(video), "inertial": digest(inertial)},
        "frames": len(points), "usable_frames": int(valid.sum()),
    }
    prepared = output / (metadata["recording_id"] + ".npz")
    np.savez_compressed(prepared, x=x, y=y, time=time, valid=valid,
                        metadata=json.dumps(metadata), imu_rows=imu_rows)
    write_json(output / "preparation.json", metadata)
    return prepared, valid


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", type=Path, required=True)
    parser.add_argument("--inertial", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--cache", type=Path, default=ROOT / ".cache/alphapose")
    parser.add_argument("--person-box", type=float, nargs=4, default=[200, 40, 450, 470])
    parser.add_argument("--confidence", type=float, default=0.2)
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    if not args.video.is_file() or not args.inertial.is_file():
        parser.error("Both input files must exist")
    if args.threads < 1 or not 0 < args.confidence <= 1:
        parser.error("Use threads >= 1 and confidence in (0,1]")
    if args.video.name != "a11_s6_t3_color.avi":
        parser.error("This fixed-box microtest is prepared for a11_s6_t3_color.avi")
    output = args.output or ROOT / "outputs" / ("test_1_examp_" + datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
    output.mkdir(parents=True, exist_ok=False)
    print(f"Technical microtest output: {output}", flush=True)
    print("Timing assumption: same start, video FPS from file, IMU 50 Hz. Synchronization remains UNVERIFIED.", flush=True)
    torch.set_num_threads(args.threads)
    points, scores, fps, width, height = extract_pose(args.video, output, args.cache, args.person_box, args.confidence)
    prepared, valid = assemble_npz(args.video, args.inertial, output, points, scores, fps, width, height, args.confidence, args.person_box)
    config = json.loads((ROOT / "configs/test_1_imu_hand.json").read_text())
    split = split_indices(valid, config["train_fraction"], config["validation_fraction"])
    print(f"Usable frames: {int(valid.sum())}/{len(valid)}; train={len(split['train'])}, val={len(split['val'])}, test={len(split['test'])}", flush=True)
    print("[3/3] Running all configured methods on CPU", flush=True)
    subprocess.run([sys.executable, str(ROOT / "run_experiments.py"), "run",
                    "--config", str(ROOT / "configs/test_1_imu_hand.json"),
                    "--npz", str(prepared), "--output", str(output / "results"),
                    "--device", "cpu", "--microtest"], check=True)
    metrics = output / "results/metrics.csv"
    with metrics.open() as stream:
        rows = list(csv.DictReader(stream))
    print("\nTECHNICAL MICROTEST RESULTS (timing is unverified):", flush=True)
    for row in rows:
        print(f"{row['method']:16} standardized test MSE = {float(row['test_mse_standardized']):.6g}")
    print(f"\nMetrics: {metrics}\nPose preview: {output / 'pose_preview.jpg'}", flush=True)


if __name__ == "__main__":
    main()
