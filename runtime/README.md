# R2 standalone runtime — Linux CPU

Qualified compatibility profile: Linux x86_64, CPython 3.11.14, CPU ONNX Runtime, CPU PyTorch. No hosted notebook runtime or desktop UI dependency. The existing CLI `run.py` remains the entrypoint. The desktop requirements are unchanged and are not part of this qualification.

## Setup

Prerequisites: uv 0.10.0, ffmpeg and ffprobe on PATH, standard Linux wheel/system libraries (including OpenCV's Qt/GL runtime). Use a dedicated checkout and virtual environment.

```sh
bash runtime/setup-linux-cpu.sh
.venv-linux-cpu/bin/python run.py --version
```

The setup script syncs the complete dependency pin file into `.venv-linux-cpu` (or a dedicated path specified by `ROOP_VENV`). Never point it at a shared environment. It verifies imports, versions, CPU provider availability and OpenCV compatibility. The CPU Torch wheels are sourced directly from the official PyTorch wheel index; other packages are resolved from PyPI.

`linux-cpu-py311.in` records direct pins; `linux-cpu-py311.txt` records all 100 resolved packages. ONNX 1.16.2 avoids the ml-dtypes conflict between ONNX 1.20.1 and TensorFlow 2.15.1. Legacy transitive dependencies declare both OpenCV distributions; their versions match, and setup reinstalls the GUI-capable distribution last to retain the HighGUI function required by opennsfw2 0.10.2. This overlap is a known maintenance limitation, not a GUI requirement for Roop CLI.

## Model inputs

Use only trusted model files with appropriate permissions and licenses. The following SHA-256 identities were recorded from the qualified local assets. Runtime setup does not silently replace existing weights; the application's existing model download behavior is unchanged. To verify assets already present in the checkout and current HOME, run:

```sh
sha256sum -c runtime/model-repo.sha256
(cd "$HOME" && sha256sum -c "$OLDPWD/runtime/model-home.sha256")
```

Repository model locations: `models/` and `gfpgan/weights/`. User-cache locations: `~/.insightface/models/buffalo_l/` and `~/.opennsfw2/weights/`. Download provenance for these exact bytes is recorded in PR #1's CI workflow and the official opennsfw2 v0.1.0 weights release. The buffalo_l zip has SHA-256 `80ffe37d8a5940d59a7384c201a2a38d4741f2f3c51eef46ebb28218a7b0ca2f`.

## Run

Use media you have permission to edit. For the existing benign repository example, with trusted model assets installed:

```sh
CUDA_VISIBLE_DEVICES=-1 TF_NUM_INTRAOP_THREADS=2 TF_NUM_INTEROP_THREADS=2 \
  .venv-linux-cpu/bin/python run.py \
  -s .github/examples/source.jpg -t .github/examples/target.mp4 \
  -o result.mp4 --keep-fps --keep-frames --execution-provider cpu \
  --frame-processor face_swapper face_enhancer
```

## Verification scope

CPU only. This is a compatibility baseline for the existing processors, not a dependency security certification. Full GPU, Windows/macOS runtime, desktop UI, performance, identity quality and hosted notebook compatibility remain unqualified. Existing predictor behavior and model selection are unchanged. No HyperSwap/Ghost or dual-identity changes.
