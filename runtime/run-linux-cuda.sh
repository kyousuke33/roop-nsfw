#!/usr/bin/env bash
# Keep all CUDA library paths and compatibility aliases inside the dedicated runtime.
set -euo pipefail
root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
env_dir="${ROOP_CUDA_VENV:-$root/.venv-linux-cuda}"
env_dir="$(cd -- "$env_dir" && pwd)"
site="$env_dir/lib/python3.11/site-packages"
export LD_LIBRARY_PATH="$env_dir/cuda-compat:$site/torch/lib:/usr/lib/wsl/lib:${LD_LIBRARY_PATH:-}"
for lib in "$site"/nvidia/*/lib; do
    [[ -d "$lib" ]] && export LD_LIBRARY_PATH="$lib:$LD_LIBRARY_PATH"
done
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}"
export TF_NUM_INTRAOP_THREADS="${TF_NUM_INTRAOP_THREADS:-1}"
export TF_NUM_INTEROP_THREADS="${TF_NUM_INTEROP_THREADS:-1}"
ulimit -c 0
if [[ "${1:-}" == --check-runtime ]]; then
    exec "$env_dir/bin/python" "$root/runtime/check-linux-cuda.py"
fi
"$env_dir/bin/python" "$root/runtime/check-linux-cuda.py"
if [[ "${1:-}" == --verify-runtime ]]; then
    shift
    exec "$env_dir/bin/python" "$root/runtime/verify-linux-cuda.py" "$@"
fi
exec "$env_dir/bin/python" "$root/run.py" "$@"
