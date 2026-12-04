"""Opt-in dual video smoke test using only the repository's benign example media."""
import json
from pathlib import Path
import sys

import cv2
import numpy as np


def main():
    root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(root))
    from roop import globals as settings, video_pipeline as vp
    from roop.face_analyser import get_many_faces, clear_face_analyser
    from roop.dual_identity import match_roles, select_reference
    work = Path(sys.argv[1]).resolve()
    work.mkdir(parents=True, exist_ok=False)
    settings.execution_providers = ['CPUExecutionProvider']
    source = vp.read_frame(root / '.github/examples/source.jpg')
    cap = cv2.VideoCapture(str(root / '.github/examples/target.mp4'))
    ok, target = cap.read()
    cap.release()
    assert ok

    def portrait(image):
        face = max(get_many_faces(image), key=lambda f: np.prod(f.bbox[2:] - f.bbox[:2]))
        x, y, x1, y1 = face.bbox
        cx, cy = (x + x1) / 2, (y + y1) / 2
        scale = 1.9 * max(x1 - x, y1 - y)
        m = np.array([[320 / scale, 0, 160 - 320 * cx / scale],
                      [0, 320 / scale, 180 - 320 * cy / scale]])
        crop = cv2.warpAffine(image, m, (320, 360), borderMode=cv2.BORDER_REPLICATE)
        assert len(get_many_faces(crop) or []) == 1
        return crop

    a, b = portrait(target), portrait(source)
    left_right = np.concatenate([a, b], axis=1)
    right_left = np.concatenate([b, a], axis=1)
    missing = np.concatenate([a, np.zeros_like(b)], axis=1)
    frames = [left_right, right_left, missing]
    for i, frame in enumerate(frames):
        assert cv2.imwrite(str(work / f'{i:08d}.png'), frame)
    assert cv2.imwrite(str(work / 'source-a.png'), b)
    assert cv2.imwrite(str(work / 'source-b.png'), a)
    refs = [select_reference(get_many_faces(left_right), i) for i in (0, 1)]
    assert len(match_roles(refs, get_many_faces(right_left), .85)) == 2
    assert set(match_roles(refs, get_many_faces(missing), .85)) == {0}
    clear_face_analyser()
    vp.execute(['ffmpeg', '-v', 'error', '-y', '-framerate', '6', '-start_number', '0',
                '-i', str(work / '%08d.png'), '-frames:v', '3', '-c:v', 'libx264',
                '-pix_fmt', 'yuv420p', str(work / 'target.mp4')])
    from roop import core
    sys.argv = ['run.py', '-s', str(work / 'source-a.png'), '--second-source', str(work / 'source-b.png'),
                '-t', str(work / 'target.mp4'), '-o', str(work / 'result.mp4'),
                '--face-swapper-model', 'inswapper_128', '--second-face-swapper-model', 'hyperswap_1a_256',
                '--reference-face-position', '0', '--second-reference-face-position', '1',
                '--execution-provider', 'cpu', '--keep-fps', '--keep-frames']
    core.run()
    job = next(p for p in (vp.temp_root(work / 'target.mp4') / 'r1').iterdir() if p.is_dir())
    changes = []
    for i in range(3):
        name = f'{i:08d}.png'
        before = vp.read_frame(job / 'raw' / name)
        after = vp.read_frame(job / 'stage-00' / name)
        mask = np.max(abs(before.astype(np.int16) - after.astype(np.int16)), axis=2) > 5
        changes.append([int(mask[:, :320].sum()), int(mask[:, 320:].sum())])
    assert min(changes[0] + changes[1]) > 100, changes
    assert changes[2][0] > 100 and changes[2][1] == 0, changes
    stream, audio = vp.probe(work / 'result.mp4', count=True)
    assert stream['nb_read_frames'] == '3' and not audio
    receipt = {'model_a': 'inswapper_128', 'model_b': 'hyperswap_1a_256',
               'changed_pixels_left_right': changes, 'frames': 3,
               'output_sha256': vp.digest(work / 'result.mp4')}
    (work / 'receipt.json').write_text(json.dumps(receipt, indent=2))
    print('DUAL_CPU_PASS', json.dumps(receipt), flush=True)


if __name__ == '__main__':
    main()
