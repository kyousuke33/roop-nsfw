"""Opt-in CPU integration against the repository's benign example media.

Only the UI status import is stubbed; real detector, swapper, enhancer, frame
checkpoints and FFmpeg are exercised. Not a complete CLI/TensorFlow test.
"""
import argparse
import json
import sys
import tempfile
import types
from pathlib import Path

import cv2
import numpy as np

# Run from repository root. Keep optional UI/TensorFlow dependencies out of this
# processor-seam test; this does not alter production CLI or content checks.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from roop import globals as settings
from roop import video_pipeline as vp

core_status = types.ModuleType('roop.core')
core_status.update_status = lambda *args: print(*args, flush=True)
sys.modules['roop.core'] = core_status

from roop.processors.frame import face_swapper
from roop.face_analyser import get_one_face

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--enhancer', action='store_true')
    parser.add_argument('--receipt', type=Path)
    args = parser.parse_args()
    cv2.setNumThreads(2)
    root = Path(__file__).resolve().parents[1]
    source = root / '.github/examples/source.jpg'
    fixture = root / '.github/examples/target.mp4'
    with tempfile.TemporaryDirectory(prefix='roop-real-smoke-') as directory:
        work = Path(directory)
        target = work / 'target.mp4'
        output = work / 'result.mp4'
        vp.execute(['ffmpeg', '-v', 'error', '-xerror', '-y', '-i', str(fixture),
                    '-map', '0:v:0', '-vf', 'scale=640:360,fps=6',
                    '-frames:v', '3', '-an', '-c:v', 'libx264', str(target)])
        for key, value in dict(source_path=str(source), target_path=str(target),
                               output_path=str(output), keep_fps=True, keep_frames=True,
                               skip_audio=False, many_faces=False, reference_face_position=0,
                               reference_frame_number=0, similar_face_distance=.85,
                               temp_frame_format='png', temp_frame_quality=0,
                               output_video_encoder='libx264', output_video_quality=25,
                               execution_providers=['CPUExecutionProvider'], resume_frame=1).items():
            setattr(settings, key, value)
        assert face_swapper.pre_start()
        processors = [face_swapper]
        if args.enhancer:
            from roop.processors.frame import face_enhancer
            assert face_enhancer.pre_start()
            processors.append(face_enhancer)
        vp.run_video(processors, print)
        job = next(p for p in (vp.temp_root(target) / 'r1').iterdir() if p.is_dir())
        raw = sorted((job / 'raw').glob('*.png'))
        swapped = sorted((job / 'stage-00').glob('*.png'))
        assert len(raw) == len(swapped) == 3
        changes = []
        for before, after in zip(raw, swapped):
            x, y = vp.read_frame(before), vp.read_frame(after)
            assert get_one_face(x) is not None
            changed = int(np.count_nonzero(np.max(abs(x.astype(np.int16) - y.astype(np.int16)), axis=2) > 5))
            assert changed > 100, f'No meaningful swap pixels: {before}'
            changes.append(changed)
        if args.enhancer:
            enhanced = sorted((job / 'stage-01').glob('*.png'))
            assert len(enhanced) == 3
            enhancement_changes = [int(np.count_nonzero(vp.read_frame(a) != vp.read_frame(b))) for a, b in zip(swapped, enhanced)]
            assert all(n > 0 for n in enhancement_changes)
        else:
            enhancement_changes = []
        before_hashes = [vp.digest(p) for p in swapped]
        swapped[1].unlink()
        settings.resume_frame = 3
        vp.run_video(processors, print)
        assert all(p.is_file() for p in swapped)
        # Numerical determinism is not promised across providers. Verify the untouched
        # checkpoints remain identical and the repaired middle frame is nontrivial.
        assert vp.digest(swapped[0]) == before_hashes[0]
        assert vp.digest(swapped[2]) == before_hashes[2]
        assert vp.digest(swapped[1]) != vp.digest(raw[1])
        stream, audio = vp.probe(output, count=True)
        assert stream['nb_read_frames'] == '3' and not audio
        receipt = dict(frames=3, fps=stream['avg_frame_rate'], swap_changed_pixels=changes,
                       enhancer_changed_channels=enhancement_changes, resume_gap_repaired=True,
                       output_sha256=vp.digest(output), processor_names=[p.NAME for p in processors])
        print('REAL_PROCESSOR_PASS', json.dumps(receipt), flush=True)
        if args.receipt:
            args.receipt.write_text(json.dumps(receipt, indent=2), encoding='utf-8')

if __name__ == '__main__':
    main()
