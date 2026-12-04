"""Opt-in R5 test on the existing R4 benign example fixture."""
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
    from roop.dual_identity import select_reference, match_roles
    from roop.face_protection import face_alpha
    fixture = Path(sys.argv[1]).resolve()
    work = Path(sys.argv[2]).resolve()
    work.mkdir(parents=True, exist_ok=False)
    masks = work / 'masks'
    masks.mkdir()
    settings.execution_providers = ['CPUExecutionProvider']
    frames = [vp.read_frame(fixture / f'{i:08d}.png') for i in range(3)]
    shifted = cv2.warpAffine(frames[0], np.array([[1, 0, 2], [0, 1, 1]], np.float32), (640, 360), borderMode=cv2.BORDER_REPLICATE)
    frames.insert(1, shifted)
    refs = [select_reference(get_many_faces(frames[0]), i) for i in (0, 1)]
    for i, frame in enumerate(frames):
        mask = np.zeros(frame.shape[:2], np.uint8)
        detections = get_many_faces(frame)
        matches = match_roles(refs, detections, .85)
        if 0 in matches:
            f = detections[matches[0]]
            x, y = np.rint(f.kps[2]).astype(int)
            # Small foreground object in the face, with a known protection matte.
            cv2.rectangle(mask, (x - 12, y + 7), (x + 12, y + 18), 255, -1)
            frame[mask > 0] = [20, 200, 120]
        assert cv2.imwrite(str(work / f'{i:08d}.png'), frame)
        assert cv2.imwrite(str(masks / f'{i:08d}.png'), mask)
    clear_face_analyser()
    vp.execute(['ffmpeg', '-v', 'error', '-y', '-framerate', '6', '-start_number', '0',
                '-i', str(work / '%08d.png'), '-frames:v', str(len(frames)), '-c:v', 'libx264',
                '-pix_fmt', 'yuv420p', str(work / 'target.mp4')])
    from roop import core
    sys.argv = ['run.py', '-s', str(fixture / 'source-a.png'),
                '--second-source', str(fixture / 'source-b.png'), '-t', str(work / 'target.mp4'),
                '-o', str(work / 'result.mp4'), '--face-swapper-model', 'inswapper_128',
                '--second-face-swapper-model', 'hyperswap_1a_256', '--reference-face-position', '0',
                '--second-reference-face-position', '1', '--execution-provider', 'cpu',
                '--protect-eye-region', 'b', '--protection-masks', str(masks),
                '--keep-fps', '--keep-frames', '--resume-frame', '3']
    core.run()
    job = next(p for p in (vp.temp_root(work / 'target.mp4') / 'r1').iterdir() if p.is_dir())
    rows = []
    for i in range(len(frames)):
        name = f'{i:08d}.png'
        raw, out = [vp.read_frame(job / stage / name) for stage in ('raw', 'stage-00')]
        protected = cv2.imread(str(masks / name), cv2.IMREAD_GRAYSCALE) > 0
        changed = np.any(raw != out, axis=2)
        assert not changed[protected].any()
        faces = get_many_faces(raw) or []
        matches = match_roles(refs, faces, .85)
        editable = np.zeros(raw.shape[:2], bool)
        for role, index in matches.items():
            editable |= face_alpha(faces[index], raw.shape, role == 1) > 0
        assert not changed[~editable].any()
        counts = [int(changed[:, :320].sum()), int(changed[:, 320:].sum())]
        assert counts[0] > 100 and (counts[1] > 100 if i < len(frames) - 1 else counts[1] == 0), counts
        rows.append({'changed_left_right': counts, 'protected_pixels': int(protected.sum()),
                     'protected_changed': 0, 'outside_editable_changed': 0})
    stream, audio = vp.probe(work / 'result.mp4', count=True)
    assert int(stream['nb_read_frames']) == len(frames) and not audio
    vp.execute(['ffmpeg', '-v', 'error', '-xerror', '-i', str(work / 'result.mp4'), '-f', 'null', '-'])
    receipt = {'frames': rows, 'output_sha256': vp.digest(work / 'result.mp4'),
               'scope': 'CPU, 4-frame synthetic sequence, explicit protection and landmark hull; pre-encode pixels',
               'render_priority': 3}
    (work / 'receipt.json').write_text(json.dumps(receipt, indent=2) + '\n')
    print('R5_TEMPORAL_PROTECTION_PASS', json.dumps(receipt), flush=True)


if __name__ == '__main__':
    main()
