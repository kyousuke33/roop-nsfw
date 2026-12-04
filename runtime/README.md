# R2 standalone runtime — Linux CPU

Qualified compatibility profile: Linux x86_64, CPython 3.11.14, CPU ONNX Runtime, CPU PyTorch. No hosted notebook runtime or desktop UI dependency. The existing CLI `run.py` remains the entrypoint. The desktop requirements are unchanged and are not part of this qualification.

For sustained CPU video jobs on HOME WSL2, use the [CoreShield thermal-aware job guard](THERMAL.md) with the existing job checkpoint lifecycle.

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

## CUDA 11.8 profile (Linux x86_64 / WSL2)

Separate opt-in profile: Python 3.11.14, PyTorch 2.1.2+cu118, torchvision 0.16.2+cu118, ONNX Runtime GPU 1.18.1, cuDNN 8.7. The 107-package CUDA lock preserves the CPU profile's compatible ONNX/TensorFlow pins. NVIDIA runtime libraries are installed into the dedicated virtualenv; the NVRTC alias is local to that environment. No system driver or CUDA toolkit installation. WSL2 requires GPU passthrough and an appropriate Windows NVIDIA driver.

```sh
bash runtime/setup-linux-cuda.sh
bash runtime/run-linux-cuda.sh --check-runtime
bash runtime/run-linux-cuda.sh -s source.jpg -t target.mp4 -o result.mp4 \
  --keep-fps --keep-frames --execution-provider cuda \
  --frame-processor face_swapper face_enhancer
```

`ROOP_CUDA_VENV` may select a dedicated GPU virtualenv; do not point it at a CPU or shared environment. The launcher sets the local library paths and checks real Torch convolution and ONNX CUDA kernel execution before the application starts. The normal application retains its existing provider behavior (some operators may legitimately execute on CPU). Use the explicit CUDA provider flag. For an opt-in traced integration test on the repository example, supply a new receipt directory:

```sh
bash runtime/run-linux-cuda.sh --verify-runtime /path/to/new-qualification-dir
```

This test instruments actual ONNX session execution and GFPGAN forwards and checks pixel changes and decoded output. The model files must already be present and verified as above. It is a small integration fixture, not a production throughput or long-duration VRAM test. The profile was exercised on GTX 1050 Ti (4 GiB, compute 6.1), WSL2, host driver 582.66. Modern GPUs, native Windows GPU, other CUDA versions, and GUI remain outside this qualification. No predictor/model-selection behavior changes.

## R3 model selection (CLI)

`--face-swapper-model` accepts `inswapper_128` (default, native InsightFace), `hyperswap_1a_256`, and `ghost_1_256`. All other existing CLI arguments retain their meanings. Optional models use the model-specific five-point alignment, ArcFace recognition and RGB tensor normalization; Ghost also uses CrossFace conversion. The adapter uses a feathered aligned crop, not an occlusion or dual-identity mask. The selected model, adapter code and model asset hashes are bound to the video checkpoint identity. Older pipeline checkpoints remain on disk but are not adopted across the R3 source change.

Optional assets must be installed explicitly into `models/` from the FaceFusion assets repository, subject to their licenses. No model weights are bundled, no automatic download or fallback is performed for optional models. Exact asset SHA-256 and release tags are in `roop/swap_models.py`. The pinned upstream inference contract was inspected at [FaceFusion commit a498f3d](https://github.com/facefusion/facefusion/tree/a498f3d6182e318fdb0d9ec0f597f1a15b7a559d); this is a separate Roop adapter using InsightFace landmarks, not a reproduction of the full FaceFusion pipeline. [Model licenses](https://docs.facefusion.io/introduction/licenses) differ: HyperSwap ResearchRAIL, Ghost Apache-2.0, CrossFace OpenRAIL-M, ArcFace Non-Commercial. Verify upstream terms before use; this profile is for local authorized evaluation, not commercial redistribution.

| Asset | Release tag | Needed for |
|---|---|---|
| hyperswap_1a_256.onnx | models-3.3.0 | HyperSwap |
| ghost_1_256.onnx | models-3.0.0 | Ghost |
| crossface_ghost.onnx | models-3.4.0 | Ghost |
| arcface_w600k_r50.onnx | models-3.0.0 | Both |

Asset URL pattern: `https://github.com/facefusion/facefusion-assets/releases/download/<tag>/<asset>`.

Example on the CPU profile with verified assets and authorized source/target images:

```sh
.venv-linux-cpu/bin/python run.py -s source.jpg -t target.mp4 -o output.mp4 \
  --execution-provider cpu --keep-fps --face-swapper-model hyperswap_1a_256
```

The same flag can be supplied to the CUDA launcher; optional-model GPU integration is not implied by the existing INSwapper CUDA qualification. R3 introduces a CLI engine selection, not a desktop model picker. Visual similarity, long-video consistency, occlusion handling and per-person model selection remain separate acceptance criteria.

## R4 dual source / per-role model (video CLI)

Supply two single-face source portraits, and explicitly select one reference face for each role. Reference positions are zero-based, ordered left-to-right in the selected extracted frame. The second reference frame defaults to the first. This mode is headless video only, mutually exclusive with `--many-faces`. Existing single-source CLI and UI remain unchanged.

```sh
.venv-linux-cpu/bin/python run.py \
  -s source-a.jpg --second-source source-b.jpg \
  -t target.mp4 -o result.mp4 --keep-fps --keep-frames \
  --execution-provider cpu \
  --face-swapper-model hyperswap_1a_256 \
  --second-face-swapper-model ghost_1_256 \
  --reference-frame-number 0 --reference-face-position 0 \
  --second-reference-frame-number 0 --second-reference-face-position 1
```

The roles are explicit, not inferred from gender. Select a clear reference frame and verify the face indices yourself. If the two reference faces are insufficiently separated by the existing distance threshold, the job is rejected. For every original frame, mutual best matching with a fixed separation margin (0.15 squared normalized embedding distance) rejects ambiguous assignments, duplicate candidates and unrelated detections. Missing/ambiguous targets are left unchanged; there is no position-only fallback. Each selected engine receives the original frame. Edits are limited to a padded target region and exclude other detected face boxes. The second input bytes, model, reference and matching code are bound to the checkpoint identity; changing them creates a separate job. Existing caches are not automatically reused across this code change.

Opt-in real CPU smoke test using the repository's example media and verified INSwapper/HyperSwap assets (new receipt directory required):

```sh
.venv-linux-cpu/bin/python runtime/verify-dual-cpu.py /path/to/new-dual-qa
```

This is deterministic per-frame association, not temporal motion tracking. Thresholds and blend clipping are conservative; occlusion segmentation, pose recovery, glasses removal and actual video visual acceptance are not implemented by this change. Simultaneous model sessions can require significant RAM/VRAM; the GTX 1050 Ti runtime's prior single-model CUDA test does not qualify two-model CUDA or every model pairing. Use authorized media and observe model license restrictions.

## R5 chronological association and protection (dual video)

Dual mode now builds a chronological detection/association plan from the original extracted frames before rendering. The fixed reference identities remain authoritative. Recent spatial and embedding continuity can retain a borderline but non-conflicting match; absent, ambiguous or contradictory targets remain untouched. Small normalized five-point landmark jitter is damped in the current bounding-box coordinate system (35% previous alignment, 65% current); large pose/position changes and detection gaps reset smoothing. A newly acquired/reacquired role uses 85% blend opacity on its first frame, then full opacity. Rendering is indexed, so resume priority and missing-frame repair do not reorder tracking state. The plan is recomputed on restart; exact GPU cross-run numerical determinism and long-clip cost remain unqualified.

R5 narrows edits to the detected 106-point face hull, with an inward feather and protection for other detected face boxes. This preserves pixels outside the editable hull at the frame stage; it is **geometric masking**, not semantic hair/glasses/hand segmentation. If landmarks are missing or invalid, no face pixels are replaced by this mask.

Additional dual CLI options:

- `--protect-eye-region b` preserves the original target eye/glasses band for role B; `a`, `both`, `none` are also accepted. It preserves original eye appearance as well, so identity fidelity around eyes may decrease. It does not reconstruct source glasses or classify eyewear automatically.
- `--protection-masks /path/to/masks` accepts a complete per-extracted-frame PNG sequence (`00000000.png`, etc.) matching target resolution and extracted FPS. Nonzero pixels are protected. Masks must be supplied from an authorized manual matte or external segmentation workflow. Missing/extra files and incorrect dimensions fail closed. Mask bytes and eye-region configuration are bound to the checkpoint identity and rechecked before publishing output.
- Explicit protection options require `--frame-processor face_swapper` only; a later enhancement pass could overwrite protected pixels. The automatic hull limits the swap stage only. Lossy video encoding does not preserve exact RGB values even for unedited pixels.

Use `runtime/verify-temporal-cpu.py <existing R4 fixture directory> <new QA directory>` with the already-qualified R4 fixture (created by `runtime/verify-dual-cpu.py`). It tests slight motion, swapped positions, missing target and a marked artificial foreground occluder, with out-of-order resume priority. No new model, dependency, desktop picker or version. Real-world flicker, hair crossing the face, occlusion mask generation, long-video accuracy and simultaneous dual GPU remain separate acceptance work.
