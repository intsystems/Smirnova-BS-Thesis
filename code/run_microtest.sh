#!/usr/bin/env bash
set -euo pipefail

microtest_code_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
microtest_project_dir="$(dirname -- "$microtest_code_dir")"
microtest_video="${1:-$microtest_project_dir/datasets/utd_mhad/RGB/a11_s6_t3_color.avi}"
microtest_imu="${2:-$microtest_project_dir/datasets/utd_mhad/Inertial/a11_s6_t3_inertial.mat}"
for microtest_input in "$microtest_video" "$microtest_imu"; do
    if [[ ! -r "$microtest_input" ]]; then
        printf 'Input file not found: %s\n' "$microtest_input" >&2
        exit 1
    fi
done

microtest_python="${MICROTEST_PYTHON:-}"
if [[ -z "$microtest_python" ]]; then
    for microtest_candidate in python3.11 python3.10 python3.12 python3; do
        if command -v "$microtest_candidate" >/dev/null 2>&1 &&
           "$microtest_candidate" -c 'import sys; sys.exit(not ((3,10) <= sys.version_info[:2] <= (3,12)))' 2>/dev/null; then
            microtest_python="$(command -v "$microtest_candidate")"
            break
        fi
    done
fi
if [[ -z "$microtest_python" ]]; then
    printf 'Python 3.10, 3.11 or 3.12 is required. Set MICROTEST_PYTHON to its executable.\n' >&2
    exit 1
fi

microtest_env="$microtest_code_dir/.venv-microtest"
if [[ ! -x "$microtest_env/bin/python" ]]; then
    "$microtest_python" -m venv "$microtest_env"
fi
printf '\n[1/3] Installing the isolated CPU environment\n'
"$microtest_env/bin/python" -m pip install --disable-pip-version-check -r "$microtest_code_dir/requirements-microtest.txt"
printf '\n[2/3] AlphaPose FastPose on the video; preparing the technical NPZ\n'
"$microtest_env/bin/python" -u "$microtest_code_dir/microtest.py" \
    --video "$microtest_video" --inertial "$microtest_imu"
