#!/usr/bin/env bash
# Isolated CPU runtime; no installation into the system Python.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
if [[ "$(uname -s)" != Linux || "$(uname -m)" != x86_64 ]]; then
    echo 'This profile is qualified for Linux x86_64 only.' >&2
    exit 1
fi
for cmd in uv ffmpeg ffprobe; do
    command -v "$cmd" >/dev/null || { echo "Missing prerequisite: $cmd" >&2; exit 1; }
done
[[ "$(uv --version | awk '{print $2}')" == 0.10.0 ]] || { echo 'Use uv 0.10.0 for this profile.' >&2; exit 1; }
env_dir="${ROOP_VENV:-$PWD/.venv-linux-cpu}"
if [[ ! -x "$env_dir/bin/python" ]]; then
    uv python install 3.11.14
    uv venv --python 3.11.14 "$env_dir"
fi
"$env_dir/bin/python" -c 'import sys; assert sys.version_info[:3] == (3, 11, 14)'
uv pip sync --python "$env_dir/bin/python" --index-url https://pypi.org/simple runtime/linux-cpu-py311.txt
# Legacy InsightFace/albumentations and GFPGAN/opennsfw2 require the two OpenCV
# distributions. They share cv2. Restore the GUI-capable build last because
# opennsfw2 0.10.2 calls destroyAllWindows even in the video CLI.
uv pip install --python "$env_dir/bin/python" --index-url https://pypi.org/simple \
    --reinstall-package opencv-python --constraint runtime/linux-cpu-py311.txt opencv-python==4.11.0.86
uv pip check --python "$env_dir/bin/python"
"$env_dir/bin/python" runtime/check-linux-cpu.py
printf 'Standalone Python: %s/bin/python\n' "$env_dir"
