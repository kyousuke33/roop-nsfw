"""Single owner of video extraction, processor checkpoints and verified publication."""
import hashlib
from importlib.metadata import version, PackageNotFoundError
import json
import os
import shutil
import subprocess
import tempfile
from contextlib import contextmanager
from fractions import Fraction
from pathlib import Path

import cv2
import numpy as np
import roop.globals as settings


def digest(path):
    h = hashlib.sha256()
    with open(path, 'rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def atomic_json(path, data):
    tmp = path.with_suffix('.pending')
    with tmp.open('w', encoding='utf-8') as f:
        json.dump(data, f, sort_keys=True)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def read_json(path):
    try:
        return json.loads(path.read_text(encoding='utf-8'))
    except (OSError, ValueError):
        return None


def temp_root(target_path):
    target = Path(target_path).resolve()
    return target.parent / 'temp' / target.stem


@contextmanager
def job_lock(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('a+b') as f:
        if f.tell() == 0:
            f.write(b'0')
            f.flush()
        f.seek(0)
        if os.name == 'nt':
            import msvcrt
            msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            yield
        finally:
            f.seek(0)
            if os.name == 'nt':
                msvcrt.locking(f.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(f, fcntl.LOCK_UN)


def execute(args):
    # Fail closed on media processing errors. Preserve diagnostic stderr.
    result = subprocess.run(args, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                            encoding='utf-8', errors='replace')
    if result.returncode:
        raise RuntimeError(f'{args[0]} failed ({result.returncode}): {result.stderr[-4000:]}')
    return result.stdout


def probe(path, count=False):
    cmd = ['ffprobe', '-v', 'error']
    if count:
        cmd.append('-count_frames')
    data = json.loads(execute(cmd + ['-show_streams', '-of', 'json', str(path)]))
    videos = [s for s in data['streams'] if s['codec_type'] == 'video']
    if not videos:
        raise RuntimeError('No video stream')
    return videos[0], any(s['codec_type'] == 'audio' for s in data['streams'])


def read_frame(path):
    frame = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
    if frame is None or not frame.size:
        raise RuntimeError(f'Unreadable frame: {path}')
    return frame


def frame_paths(directory, ext):
    files = sorted((p for p in directory.glob(f'*.{ext}') if p.stem.isdecimal()),
                   key=lambda p: int(p.stem))
    if not files or [int(p.stem) for p in files] != list(range(len(files))):
        raise RuntimeError(f'Incomplete frame sequence: {directory}')
    return files


def extract(job, target, fps, ext):
    raw = job / 'raw'
    manifest = job / 'raw.json'
    previous = read_json(manifest)
    if isinstance(previous, dict):
        try:
            files = frame_paths(raw, ext)
            if len(files) == previous['count'] and [digest(p) for p in files] == previous['hashes']:
                return files
        except (OSError, RuntimeError, KeyError, TypeError):
            pass
    # Extraction can be interrupted: only commit a complete fresh sequence.
    with tempfile.TemporaryDirectory(prefix='extract-', dir=job) as staging:
        stage = Path(staging)
        log = execute(['ffmpeg', '-v', 'error', '-xerror', '-nostdin', '-y',
                       '-i', str(target), '-map', '0:v:0', '-an', '-vf', f'fps={fps}',
                       '-start_number', '0', '-q:v', str(settings.temp_frame_quality * 31 // 100),
                       '-progress', 'pipe:1', str(stage / f'%08d.{ext}')])
        counts = [int(line.split('=', 1)[1]) for line in log.splitlines() if line.startswith('frame=')]
        files = frame_paths(stage, ext)
        if not counts or counts[-1] != len(files) or 'progress=end' not in log:
            raise RuntimeError('Extraction did not finish with the expected number of frames')
        shape = read_frame(files[0]).shape
        for path in files:
            if read_frame(path).shape != shape:
                raise RuntimeError(f'Frame dimensions changed: {path}')
        data = {'count': len(files), 'hashes': [digest(p) for p in files]}
        if raw.exists():
            shutil.rmtree(raw)
        os.replace(stage, raw)
        atomic_json(manifest, data)
    return frame_paths(raw, ext)


def process_stage(inputs, directory, processor, resume_frame=1):
    """Resume every missing/corrupt frame, never skip a gap or trust a filename alone."""
    directory.mkdir(parents=True, exist_ok=True)
    # A requested resume position is a priority hint, not permission to omit earlier holes.
    start = min(max(resume_frame - 1, 0), len(inputs))
    order = list(range(start, len(inputs))) + list(range(start))
    outputs = [directory / p.name for p in inputs]
    for i in order:
        src, dst = inputs[i], outputs[i]
        marker = dst.with_suffix('.json')
        input_sha = digest(src)
        saved = read_json(marker)
        if isinstance(saved, dict) and saved.get('input') == input_sha and dst.is_file():
            if saved.get('output') == digest(dst):
                continue
        frame = read_frame(src)
        indexed = getattr(processor, "process_indexed", None)
        result = indexed(i, frame) if indexed is not None else processor(frame)
        if result is None or result.shape != frame.shape or result.dtype != frame.dtype:
            raise RuntimeError(f'Invalid processor result at frame {i + 1}')
        tmp = dst.with_name(dst.stem + '.pending' + dst.suffix)
        ok, encoded = cv2.imencode(dst.suffix, result)
        if not ok:
            raise RuntimeError(f'Frame write failed at {i + 1}')
        encoded.tofile(tmp)
        if read_frame(tmp).shape != frame.shape:
            raise RuntimeError(f'Frame verification failed at {i + 1}')
        os.replace(tmp, dst)
        atomic_json(marker, {'input': input_sha, 'output': digest(dst)})
        print(f'[{directory.name}] frame {i + 1}/{len(inputs)}', flush=True)
    return outputs


def verify_output(path, count, fps, shape, expected_audio):
    video, audio = probe(path, count=True)
    if (int(video.get('nb_read_frames', '0')) != count
            or Fraction(video['avg_frame_rate']) != fps
            or (video['height'], video['width']) != shape[:2]
            or audio != expected_audio):
        raise RuntimeError('Output frame count/FPS/dimensions/audio mismatch')
    execute(['ffmpeg', '-v', 'error', '-xerror', '-nostdin', '-i', str(path),
             '-map', '0:v:0', '-map', '0:a?', '-f', 'null', '-'])


def run_video(processors, update):
    target = Path(settings.target_path).resolve()
    source = Path(settings.source_path).resolve()
    output = Path(settings.output_path).resolve()
    if not target.is_file() or not source.is_file() or output in (source, target):
        raise RuntimeError('Invalid input/output paths; output must not overwrite an input')
    second_source = Path(settings.second_source_path).resolve() if settings.second_source_path else None
    if second_source and (not second_source.is_file() or second_source in (source, output, target)):
        raise RuntimeError('Invalid second source; inputs must be distinct and not overwritten')
    if output.is_relative_to(temp_root(target)):
        raise RuntimeError('Output must be outside the temporary workspace')
    if not output.suffix or not output.parent.is_dir():
        raise RuntimeError('Output directory/extension is invalid')
    video, has_audio = probe(target)
    fps = Fraction(video['avg_frame_rate']) if settings.keep_fps else Fraction(30)
    if fps <= 0:
        raise RuntimeError('Invalid video FPS')
    ext = settings.temp_frame_format
    if ext not in ('jpg', 'png') or not processors:
        raise RuntimeError('Invalid frame format or empty processor list')
    if settings.resume_frame < 1:
        raise RuntimeError('Resume frame must be >= 1')
    # Do not adopt legacy _swapped files or reuse a job with different inputs/settings.
    identity = {'schema': 1, 'target': digest(target), 'source': digest(source),
                'fps': str(fps), 'format': ext, 'quality': settings.temp_frame_quality,
                'many_faces': settings.many_faces, 'reference_position': settings.reference_face_position,
                'reference_frame': settings.reference_frame_number,
                'distance': settings.similar_face_distance,
                'providers': settings.execution_providers,
                'swap_model': settings.face_swapper_model,
                'swap_adapter': digest(Path(__file__).with_name('swap_models.py')),
                'code': digest(__file__),
                'processors': [[p.NAME, digest(p.__file__)] for p in processors]}
    if second_source:
        identity['dual'] = {'source': digest(second_source), 'model': settings.second_face_swapper_model,
                            'reference_frame': settings.second_reference_frame_number,
                            'reference_position': settings.second_reference_face_position,
                            'code': digest(Path(__file__).with_name('dual_identity.py')),
                            'tracking_code': digest(Path(__file__).with_name('temporal_identity.py')),
                            'protection_code': digest(Path(__file__).with_name('face_protection.py')),
                            'protect_eye_region': settings.protect_eye_region}
        if settings.protection_masks:
            mask_root = Path(settings.protection_masks).resolve()
            if not mask_root.is_dir():
                raise RuntimeError('Protection mask directory missing')
            masks = sorted(mask_root.glob('*.png'))
            if output in (p.resolve() for p in masks):
                raise RuntimeError('Output must not overwrite a protection mask')
            identity['dual']['masks'] = [[p.name, digest(p)] for p in masks]
    identity['dependencies'] = {'opencv': cv2.__version__, 'numpy': np.__version__}
    for package in ('insightface', 'onnxruntime', 'onnxruntime-gpu', 'gfpgan', 'torch'):
        try:
            identity['dependencies'][package] = version(package)
        except PackageNotFoundError:
            pass
    # Bind local model files when present. No model download policy changes in R1.
    model_dir = Path(__file__).resolve().parent.parent / 'models'
    identity['models'] = [[p.name, digest(p)] for p in sorted(model_dir.glob('*'))
                          if p.is_file() and p.suffix.lower() in ('.onnx', '.pth')]
    analyser_dir = Path.home() / '.insightface' / 'models' / 'buffalo_l'
    identity['analyser_models'] = [[p.name, digest(p)] for p in sorted(analyser_dir.glob('*.onnx'))]
    identity['analyser_code'] = digest(Path(__file__).with_name('face_analyser.py'))
    key = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    root = temp_root(target) / 'r1'
    job = root / key
    with job_lock(root / (key + '.lock')):
        job.mkdir(parents=True, exist_ok=True)
        atomic_json(job / 'job.json', identity)
        update('Extract/validate source frames...')
        original = extract(job, target, fps, ext)
        paths = original
        for i, processor in enumerate(processors):
            update(f'Processing {processor.NAME}...')
            try:
                transform = processor.prepare_video(str(source), [str(p) for p in original])
                paths = process_stage(paths, job / f'stage-{i:02d}', transform, settings.resume_frame)
            finally:
                processor.post_process()
        update('Encode and verify output...')
        expected_audio = has_audio and not settings.skip_audio
        with tempfile.TemporaryDirectory(prefix='.roop-output-', dir=output.parent) as staging:
            candidate = Path(staging) / output.name
            args = ['ffmpeg', '-v', 'error', '-xerror', '-nostdin', '-y',
                    '-framerate', str(fps), '-start_number', '0',
                    '-i', str(paths[0].parent / f'%08d.{ext}')]
            if expected_audio:
                args += ['-i', str(target), '-map', '0:v:0', '-map', '1:a:0',
                         '-c:a', 'libopus' if output.suffix.lower() == '.webm' else 'aac']
            else:
                args += ['-map', '0:v:0', '-an']
            encoder = settings.output_video_encoder
            quality = str((settings.output_video_quality + 1) * 51 // 100)
            args += ['-c:v', encoder]
            if encoder in ('libx264', 'libx265', 'libvpx-vp9'):
                args += ['-crf', quality]
                if encoder == 'libvpx-vp9':
                    args += ['-b:v', '0']
            elif encoder in ('h264_nvenc', 'hevc_nvenc'):
                args += ['-cq', quality]
            args += ['-pix_fmt', 'yuv420p', str(candidate)]
            execute(args)
            verify_output(candidate, len(original), fps, read_frame(original[0]).shape, expected_audio)
            if digest(source) != identity['source'] or digest(target) != identity['target']:
                raise RuntimeError('Input changed while processing')
            if second_source and digest(second_source) != identity['dual']['source']:
                raise RuntimeError('Second source changed while processing')
            if second_source and settings.protection_masks:
                masks = [[p.name, digest(p)] for p in sorted(Path(settings.protection_masks).resolve().glob('*.png'))]
                if masks != identity['dual']['masks']:
                    raise RuntimeError('Protection masks changed while processing')
            os.replace(candidate, output)
        # Only remove the exact R1 job after successful publication; legacy caches remain intact.
        if not settings.keep_frames:
            try:
                shutil.rmtree(job)
            except OSError as exc:
                update(f'Output verified; checkpoint cleanup incomplete: {exc}')
    return output
