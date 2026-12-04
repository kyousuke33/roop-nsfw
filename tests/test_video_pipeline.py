"""Real FFmpeg + real frame I/O, deterministic test processors (no model downloads)."""
import ast
import shutil
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import cv2
import numpy as np
import roop.globals as settings
from roop import video_pipeline as vp


class Processor:
    __file__ = __file__

    def __init__(self, name, increment):
        self.NAME = name
        self.increment = increment
        self.calls = 0
        self.fail_at = None
        self.closed = 0

    def prepare_video(self, source, originals):
        self.originals = originals

        def transform(frame):
            self.calls += 1
            if self.fail_at == self.calls:
                raise RuntimeError('injected processor error')
            return (frame.astype(np.int16) + self.increment).clip(0, 255).astype(np.uint8)
        return transform

    def post_process(self):
        self.closed += 1


@unittest.skipUnless(shutil.which('ffmpeg') and shutil.which('ffprobe'), 'FFmpeg required')
class VideoPipelineTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.source = self.root / 'source.png'
        self.target = self.root / 'target.mp4'
        self.output = self.root / 'result.mp4'
        cv2.imwrite(str(self.source), np.zeros((48, 64, 3), np.uint8))
        vp.execute(['ffmpeg', '-v', 'error', '-y', '-f', 'lavfi', '-i',
                    'color=c=black:s=64x48:r=5:d=1', '-f', 'lavfi', '-i',
                    'sine=frequency=440:sample_rate=48000:duration=1',
                    '-c:v', 'libx264', '-c:a', 'aac', '-shortest', str(self.target)])
        for key, value in dict(source_path=str(self.source), target_path=str(self.target),
                               output_path=str(self.output), keep_fps=True, keep_frames=True,
                               skip_audio=False, many_faces=True, reference_face_position=0,
                               reference_frame_number=0, similar_face_distance=.85,
                               temp_frame_format='png', temp_frame_quality=0,
                               output_video_encoder='libx264', output_video_quality=25,
                               execution_providers=['CPUExecutionProvider'], resume_frame=1,
                               face_swapper_model='inswapper_128', second_source_path=None, protect_eye_region='none', protection_masks=None).items():
            setattr(settings, key, value)
        self.a = Processor('swap', 20)
        self.b = Processor('enhance', 30)

    def tearDown(self):
        self.tmp.cleanup()

    def run_job(self):
        return vp.run_video([self.a, self.b], lambda _: None)

    def job(self):
        return next(p for p in (vp.temp_root(self.target) / 'r1').iterdir() if p.is_dir())

    def test_order_count_audio_and_resume_gap(self):
        self.assertEqual(self.run_job(), self.output.resolve())
        self.assertEqual((self.a.calls, self.b.calls), (5, 5))
        j = self.job()
        self.assertEqual(int(vp.read_frame(j / 'stage-01/00000000.png')[0, 0, 0]), 50)
        self.assertEqual(vp.probe(self.output, count=True)[0]['nb_read_frames'], '5')
        self.assertTrue(vp.probe(self.output)[1])
        # A missing early stage and corrupt later stage must be recovered, not skipped.
        (j / 'stage-00/00000001.png').unlink()
        (j / 'stage-01/00000003.png').write_bytes(b'corrupt')
        settings.resume_frame = 5
        self.run_job()
        self.assertEqual((self.a.calls, self.b.calls), (6, 6))
        self.assertEqual(int(vp.read_frame(j / 'stage-01/00000003.png')[0, 0, 0]), 50)

    def test_processor_failure_preserves_output_and_checkpoint(self):
        self.output.write_bytes(b'previous artifact')
        self.b.fail_at = 3
        with self.assertRaisesRegex(RuntimeError, 'injected processor'):
            self.run_job()
        self.assertEqual(self.output.read_bytes(), b'previous artifact')
        j = self.job()
        self.assertEqual(len(list((j / 'stage-00').glob('*.json'))), 5)
        self.assertEqual(len(list((j / 'stage-01').glob('*.json'))), 2)
        self.b.fail_at = None
        self.run_job()
        self.assertEqual((self.a.calls, self.b.calls), (5, 6))

    def test_verify_failure_and_success_cleanup(self):
        self.output.write_bytes(b'prior')
        settings.keep_frames = False
        with patch.object(vp, 'verify_output', side_effect=RuntimeError('decode mismatch')):
            with self.assertRaisesRegex(RuntimeError, 'decode mismatch'):
                self.run_job()
        self.assertEqual(self.output.read_bytes(), b'prior')
        self.assertTrue(self.job().exists())
        self.run_job()
        self.assertFalse(any(p.is_dir() for p in (vp.temp_root(self.target) / 'r1').iterdir()))

    def test_settings_change_new_job_legacy_cache_untouched(self):
        legacy = vp.temp_root(self.target) / '0000_swapped.png'
        legacy.parent.mkdir(parents=True, exist_ok=True)
        legacy.write_bytes(b'legacy')
        self.run_job()
        settings.reference_face_position = 1
        self.run_job()
        self.assertEqual((self.a.calls, self.b.calls), (10, 10))
        self.assertEqual(legacy.read_bytes(), b'legacy')
        self.assertEqual(len([p for p in (legacy.parent / 'r1').iterdir() if p.is_dir()]), 2)

    def test_model_switch_uses_separate_checkpoints(self):
        self.run_job()
        first = self.job()
        settings.face_swapper_model = 'ghost_1_256'
        self.run_job()
        self.assertEqual((self.a.calls, self.b.calls), (10, 10))
        self.assertTrue(first.is_dir())
        self.assertEqual(len([p for p in first.parent.iterdir() if p.is_dir()]), 2)
        settings.face_swapper_model = 'inswapper_128'
        self.run_job()
        self.assertEqual((self.a.calls, self.b.calls), (10, 10))

    def test_second_source_and_model_bind_resume(self):
        second = self.root / 'second.png'
        cv2.imwrite(str(second), np.ones((48, 64, 3), np.uint8))
        settings.second_source_path = str(second)
        settings.second_face_swapper_model = 'hyperswap_1a_256'
        settings.second_reference_frame_number = 0
        settings.second_reference_face_position = 1
        self.run_job()
        settings.second_face_swapper_model = 'ghost_1_256'
        self.run_job()
        cv2.imwrite(str(second), np.full((48, 64, 3), 2, np.uint8))
        self.run_job()
        self.assertEqual((self.a.calls, self.b.calls), (15, 15))
        self.assertEqual(len([p for p in self.job().parent.iterdir() if p.is_dir()]), 3)

    def test_second_source_cannot_be_overwritten(self):
        settings.second_source_path = str(self.output)
        self.output.write_bytes(b'protected second input')
        with self.assertRaisesRegex(RuntimeError, 'Invalid second source'):
            self.run_job()
        self.assertEqual(self.output.read_bytes(), b'protected second input')

    def test_indexed_render_is_resume_order_independent(self):
        calls = []

        class Indexed:
            def process_indexed(self, i, frame):
                calls.append(i)
                return np.full_like(frame, i + 10)

        self.a.prepare_video = lambda *args: Indexed()
        settings.resume_frame = 4
        self.run_job()
        self.assertEqual(calls, [3, 4, 0, 1, 2])
        j = self.job()
        (j / 'stage-00/00000001.png').unlink()
        self.run_job()
        self.assertEqual(calls, [3, 4, 0, 1, 2, 1])
        self.assertEqual(int(vp.read_frame(j / 'stage-00/00000001.png')[0, 0, 0]), 11)

    def test_protection_mask_change_binds_checkpoint(self):
        second = self.root / 'second.png'
        cv2.imwrite(str(second), np.ones((48, 64, 3), np.uint8))
        settings.second_source_path = str(second)
        settings.second_face_swapper_model = 'hyperswap_1a_256'
        settings.second_reference_frame_number = 0
        settings.second_reference_face_position = 1
        masks = self.root / 'masks'
        masks.mkdir()
        for i in range(5):
            cv2.imwrite(str(masks / f'{i:08d}.png'), np.zeros((48, 64), np.uint8))
        settings.protection_masks = str(masks)
        self.run_job()
        first = self.job()
        cv2.imwrite(str(masks / '00000000.png'), np.ones((48, 64), np.uint8))
        self.run_job()
        self.assertEqual((self.a.calls, self.b.calls), (10, 10))
        self.assertEqual(len([p for p in first.parent.iterdir() if p.is_dir()]), 2)

    def test_no_audio_and_resampling(self):
        settings.skip_audio = True
        settings.keep_fps = False
        self.run_job()
        v, audio = vp.probe(self.output, count=True)
        self.assertEqual(v['nb_read_frames'], '30')
        self.assertFalse(audio)

    def test_source_without_audio(self):
        silent = self.root / 'silent.mp4'
        vp.execute(['ffmpeg', '-v', 'error', '-y', '-i', str(self.target),
                    '-map', '0:v:0', '-c:v', 'copy', '-an', str(silent)])
        settings.target_path = str(silent)
        self.run_job()
        self.assertFalse(vp.probe(self.output)[1])

    def test_corrupt_raw_reextract(self):
        self.run_job()
        raw = self.job() / 'raw/00000002.png'
        before = vp.digest(raw)
        raw.write_bytes(b'broken raw frame')
        self.run_job()
        self.assertEqual(vp.digest(raw), before)
        self.assertEqual((self.a.calls, self.b.calls), (5, 5))

    def test_interrupted_stage_resumes(self):
        original = self.b.prepare_video

        def prepare(*args):
            transform = original(*args)

            def interrupt(frame):
                if self.b.calls == 2:
                    raise KeyboardInterrupt()
                return transform(frame)
            return interrupt
        self.b.prepare_video = prepare
        settings.keep_frames = False
        with self.assertRaises(KeyboardInterrupt):
            self.run_job()
        self.assertTrue(self.job().exists())
        self.assertFalse(self.output.exists())
        self.b.prepare_video = original
        self.run_job()
        self.assertEqual((self.a.calls, self.b.calls), (5, 5))
        self.assertTrue(self.output.is_file())

    def test_encoder_failure_preserves_previous(self):
        self.output.write_bytes(b'old')
        settings.output_video_encoder = 'not_an_encoder'
        with self.assertRaisesRegex(RuntimeError, 'ffmpeg failed'):
            self.run_job()
        self.assertEqual(self.output.read_bytes(), b'old')
        self.assertTrue(self.job().exists())

    def test_input_cannot_be_overwritten(self):
        before = vp.digest(self.target)
        settings.output_path = str(self.target)
        with self.assertRaisesRegex(RuntimeError, 'must not overwrite'):
            self.run_job()
        self.assertEqual(vp.digest(self.target), before)

    def test_bad_frame_result_stops(self):
        self.a.prepare_video = lambda *_: lambda frame: frame[:1]
        with self.assertRaisesRegex(RuntimeError, 'Invalid processor result'):
            self.run_job()
        self.assertFalse(self.output.exists())


class CoreStatusTest(unittest.TestCase):
    def test_failed_video_is_not_reported_success(self):
        # Execute the exact start function without TensorFlow, Tk or model dependencies.
        tree = ast.parse(Path('roop/core.py').read_text(encoding='utf-8'))
        start = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'start')
        messages = []
        g = SimpleNamespace(frame_processors=['face_swapper'], headless=True, target_path='clip.mp4')
        processor = SimpleNamespace(pre_start=lambda: True)

        def failure(*args):
            raise RuntimeError('injected encode failure')
        ns = dict(roop=SimpleNamespace(globals=g), get_frame_processors_modules=lambda _: [processor],
                  has_image_extension=lambda _: False, predict_video=lambda _: False,
                  run_video=failure, update_status=messages.append)
        exec(compile(ast.Module(body=[start], type_ignores=[]), 'roop/core.py', 'exec'), ns)
        with self.assertRaises(SystemExit) as err:
            ns['start']()
        self.assertEqual(err.exception.code, 1)
        self.assertFalse(any('thành công' in m for m in messages))

if __name__ == '__main__':
    unittest.main()
