#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
[[ "$(uname -s)" == Linux && "$(uname -m)" == x86_64 ]] || { echo 'Linux x86_64 required'; exit 1; }
for cmd in uv ffmpeg ffprobe; do
    command -v "$cmd" >/dev/null || { echo "Missing prerequisite: $cmd"; exit 1; }
done
[[ "$(uv --version | awk '{print $2}')" == 0.10.0 ]] || { echo 'Use uv 0.10.0'; exit 1; }
env_dir="${ROOP_CUDA_VENV:-$PWD/.venv-linux-cuda}"
if [[ ! -x "$env_dir/bin/python" ]]; then
    uv python install 3.11.14
    uv venv --python 3.11.14 "$env_dir"
fi
env_dir="$(cd -- "$env_dir" && pwd)"
"$env_dir/bin/python" -c 'import sys; assert sys.version_info[:3] == (3, 11, 14)'
uv pip sync --python "$env_dir/bin/python" --index-url https://pypi.org/simple runtime/linux-cuda-py311.txt
uv pip install --python "$env_dir/bin/python" --index-url https://pypi.org/simple \
    --reinstall-package opencv-python --constraint runtime/linux-cuda-py311.txt opencv-python==4.11.0.86
uv pip check --python "$env_dir/bin/python"
site="$env_dir/lib/python3.11/site-packages"
target="$site/nvidia/cuda_nvrtc/lib/libnvrtc.so.11.2"
test -f "$target"
mkdir -p "$env_dir/cuda-compat"
alias_path="$env_dir/cuda-compat/libnvrtc.so"
if [[ -L "$alias_path" ]]; then
    [[ "$(readlink -f "$alias_path")" == "$target" ]] || { echo 'Unexpected NVRTC link'; exit 1; }
elif [[ -e "$alias_path" ]]; then
    echo 'Unexpected NVRTC file'; exit 1
else
    ln -s "$target" "$alias_path"
fi
export ROOP_CUDA_VENV="$env_dir"
bash runtime/run-linux-cuda.sh --check-runtime
printf 'CUDA runtime: %s/bin/python\n' "$env_dir"
