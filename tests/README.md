# R1 video pipeline regression tests

Run from the repository root using an isolated Python 3.12 environment with NumPy 2.2.6, opencv-python-headless 4.12.0.88, FFmpeg and ffprobe on PATH:

```sh
python -m unittest discover -s tests -v
```

Tests use real synthetic media and deterministic fake processors. They do not download face models, import TensorFlow, test visual identity, or qualify the complete Colab/desktop application.

## Resume contract

- The active video path owns extraction, ordered processor stages, final encoding and validation in `roop/video_pipeline.py`.
- Checkpoints live under `<target-directory>/temp/<target-stem>/r1/<job-identity>/`. Job identity binds source/target bytes, relevant settings, processor code, installed dependency versions and available local model files.
- `--resume-frame` remains one-based; it prioritizes missing work from that frame, then repairs earlier gaps. It never skips missing frames or forces already verified frames to be redone.
- Changing a bound input or setting starts a separate job. Existing legacy `_swapped` files are not adopted or deleted.
- Cancellation and processing errors retain checkpoints irrespective of `--keep-frames`. The flag controls cleanup only after successful publication.
- Output is encoded in a temporary directory adjacent to the selected destination, validated and atomically replaced. First source audio stream is encoded as AAC (Opus for WebM); audio bitstream preservation is not promised.
- Video is CFR at the selected FPS (source average with `--keep-fps`, otherwise 30). VFR timestamp parity, GPU encoders, all non-MP4 containers and real model/UI integration remain unqualified.
- Internal processor contract now uses `prepare_video(source_path, original_frames)`, returning a frame transform; old duplicated internal resume methods have been removed. Existing CLI flags remain available. External notebooks directly importing old internal methods need migration.
