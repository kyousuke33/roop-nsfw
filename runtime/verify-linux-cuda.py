"""Opt-in real GPU processor qualification on the repository's benign example.
Instrument native CLI execution without changing model math or processors.
"""
import json
import os
from pathlib import Path
import sys
import tempfile

import numpy as np
import onnxruntime as ort
import torch


def main():
    root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(root))
    from roop import video_pipeline as vp
    from gfpgan.utils import GFPGANer

    assert len(sys.argv) == 2, 'Specify a NEW receipt directory'
    work = Path(sys.argv[1]).resolve()
    work.mkdir(parents=True, exist_ok=False)
    target, output = work / 'target.mp4', work / 'result.mp4'
    vp.execute(['ffmpeg', '-v', 'error', '-xerror', '-y', '-i',
                str(root / '.github/examples/target.mp4'),
                '-vf', 'scale=640:360,fps=6', '-frames:v', '3',
                '-an', '-c:v', 'libx264', str(target)])
    profiles = {}
    restored = []
    native_init = ort.InferenceSession.__init__
    native_run = ort.InferenceSession.run
    native_enhance = GFPGANer.enhance
    with tempfile.TemporaryDirectory(prefix='roop-gpu-trace-') as tmp:
        def traced_init(session, path_or_bytes, sess_options=None, *args, **kwargs):
            name = Path(path_or_bytes).name if isinstance(path_or_bytes, (str, os.PathLike)) else 'bytes'
            opts = sess_options or ort.SessionOptions()
            opts.enable_profiling = True
            opts.profile_file_prefix = str(Path(tmp) / name)
            native_init(session, path_or_bytes, opts, *args, **kwargs)
            assert session.get_providers()[0] == 'CUDAExecutionProvider', (name, session.get_providers())
            session.disable_fallback()
            session._qa_model_name = name
            session._qa_traced = False

        def traced_run(session, *args, **kwargs):
            result = native_run(session, *args, **kwargs)
            if not session._qa_traced:
                events = json.loads(Path(session.end_profiling()).read_text())
                counts = {}
                for event in events:
                    provider = event.get('args', {}).get('provider')
                    if provider:
                        counts[provider] = counts.get(provider, 0) + 1
                assert counts.get('CUDAExecutionProvider', 0) > 0, (session._qa_model_name, counts)
                profiles[session._qa_model_name] = counts
                session._qa_traced = True
                print('MODEL_GPU_TRACE', session._qa_model_name, counts, flush=True)
            return result

        def traced_enhance(engine, *args, **kwargs):
            assert next(engine.gfpgan.parameters()).is_cuda
            count = len(restored)

            def observe(module, inputs, output_value):
                assert inputs[0].is_cuda and output_value[0].is_cuda
                torch.cuda.synchronize()
                restored.append(str(output_value[0].device))

            hook = engine.gfpgan.register_forward_hook(observe)
            try:
                result = native_enhance(engine, *args, **kwargs)
            finally:
                hook.remove()
            assert len(restored) > count, 'No successful CUDA restoration forward'
            return result

        ort.InferenceSession.__init__ = traced_init
        ort.InferenceSession.run = traced_run
        GFPGANer.enhance = traced_enhance
        try:
            from roop import core
            sys.argv = ['run.py', '-s', str(root / '.github/examples/source.jpg'),
                        '-t', str(target), '-o', str(output), '--keep-fps', '--keep-frames',
                        '--execution-provider', 'cuda', '--frame-processor', 'face_swapper', 'face_enhancer']
            core.run()
        finally:
            ort.InferenceSession.__init__ = native_init
            ort.InferenceSession.run = native_run
            GFPGANer.enhance = native_enhance
    assert {'det_10g.onnx', 'w600k_r50.onnx', 'inswapper_128.onnx'} <= profiles.keys()
    assert len(restored) >= 3, restored
    job = next(p for p in (vp.temp_root(target) / 'r1').iterdir() if p.is_dir())
    changes = []
    for index in range(3):
        name = f'{index:08d}.png'
        frames = [vp.read_frame(job / stage / name) for stage in ('raw', 'stage-00', 'stage-01')]
        row = [int(np.count_nonzero(np.max(abs(a.astype(np.int16) - b.astype(np.int16)), axis=2) > 5))
               for a, b in zip(frames, frames[1:])]
        assert min(row) > 100, row
        changes.append(row)
    stream, audio = vp.probe(output, count=True)
    assert stream['nb_read_frames'] == '3' and stream['avg_frame_rate'] == '6/1'
    assert (stream['width'], stream['height']) == (640, 360) and not audio
    vp.execute(['ffmpeg', '-v', 'error', '-xerror', '-i', str(output), '-f', 'null', '-'])
    receipt = dict(gpu=torch.cuda.get_device_name(0), ort=ort.__version__,
                   torch=torch.__version__, profiles=profiles, restoration_devices=restored,
                   changed_pixels=changes, frames=3, width=640, height=360, fps='6/1',
                   output_sha256=vp.digest(output))
    (work / 'receipt.json').write_text(json.dumps(receipt, indent=2), encoding='utf-8')
    print('REAL_GPU_PIPELINE_PASS', json.dumps(receipt), flush=True)


if __name__ == '__main__':
    main()
