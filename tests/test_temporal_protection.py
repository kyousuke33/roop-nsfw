import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np

from roop.dual_identity import match_roles, process_dual
from roop.face_protection import face_alpha, mask_files, protected_pixels
from roop.temporal_identity import DualTrack, smooth_alignment


def face(vector, box=(20, 20, 80, 80)):
    e = np.zeros(512, np.float32)
    e[:len(vector)] = vector
    x0, y0, x1, y1 = box
    center = np.array([(x0 + x1) / 2, (y0 + y1) / 2])
    radii = np.array([(x1 - x0) / 2, (y1 - y0) / 2])
    theta = np.arange(106) * 2 * np.pi / 106
    points = center + np.column_stack([np.cos(theta), np.sin(theta)]) * radii
    kps = center + np.array([[-12, -10], [12, -10], [0, 0], [-10, 13], [10, 13]])
    return SimpleNamespace(normed_embedding=e / np.linalg.norm(e), bbox=np.asarray(box),
                           landmark_2d_106=points, kps=kps)


class TrackingTest(unittest.TestCase):
    def test_borderline_identity_only_continues_with_recent_spatial_support(self):
        a = face([1, 0])
        b = face([0, 1], (110, 20, 170, 80))
        # Near the decision margin: slightly closer to A than B.
        weak = face([.735, .678])
        previous = face([.93, .37])
        self.assertEqual(match_roles([a, b], [weak], .85), {})
        track = DualTrack([a, b], .85)
        self.assertEqual(track.step([previous, b])[0], {0: 0, 1: 1})
        self.assertEqual(track.step([weak, b])[0], {0: 0, 1: 1})
        track.step([])
        track.step([])
        self.assertEqual(track.step([weak, b])[0], {1: 1})

    def test_conflicting_identity_does_not_follow_location(self):
        a = face([1, 0])
        b = face([0, 1], (110, 20, 170, 80))
        t = DualTrack([a, b], .85)
        self.assertEqual(t.step([a, b])[0], {0: 0, 1: 1})
        crossed = [face([0, 1]), face([1, 0], (110, 20, 170, 80))]
        self.assertEqual(t.step(crossed)[0], {0: 1, 1: 0})
        self.assertEqual(t.step([])[0], {})
        matches, weights = t.step([a])
        self.assertEqual(matches, {0: 0})
        self.assertEqual(weights, {0: .85})
        self.assertEqual(t.step([a])[1], {0: 1.0})

    def test_landmark_jitter_damped_motion_and_pose_jumps_reset(self):
        a = face([1, 0])
        jitter = face([1, 0])
        jitter.kps = a.kps + 2
        smoothed = smooth_alignment(a, jitter, a.kps)
        np.testing.assert_allclose(smoothed, a.kps + 1.3, atol=1e-5)
        moved = face([1, 0], (25, 20, 85, 80))
        np.testing.assert_allclose(smooth_alignment(a, moved, a.kps), moved.kps, atol=1e-5)
        jitter.kps = a.kps + 10
        np.testing.assert_array_equal(smooth_alignment(a, jitter, a.kps), jitter.kps)
        np.testing.assert_array_equal(smooth_alignment(None, jitter, None), jitter.kps)

    def test_ambiguity_not_bridged_by_position(self):
        a, b = face([1, 0]), face([0, 1])
        t = DualTrack([a, b], .85)
        t.step([a])
        self.assertEqual(t.step([a, a])[0], {})


class ProtectionTest(unittest.TestCase):
    def test_geometry_and_eye_protection(self):
        f = face([1, 0])
        alpha = face_alpha(f, (100, 100, 3), True)
        self.assertEqual(alpha[40, 50], 0)
        self.assertEqual(alpha[0, 0], 0)
        self.assertGreater(alpha[65, 50], .9)
        self.assertEqual(face_alpha(SimpleNamespace(bbox=f.bbox), (100, 100, 3)).sum(), 0)
        self.assertGreater(face_alpha(f, (100, 100, 3), False)[40, 50], .9)

    def test_explicit_occlusion_and_no_background_edits(self):
        a, b = face([1, 0]), face([0, 1], (110, 20, 170, 80))
        frame = np.zeros((100, 200, 3), np.uint8)
        protected = np.zeros(frame.shape[:2], bool)
        protected[50:60, 40:60] = True
        engine = SimpleNamespace(get=lambda image, target, source, paste_back: np.full_like(image, 200))
        output = process_dual(frame, [a, b], [a, b], [engine, engine], [a, b], .85,
                              {0: 0, 1: 1}, {0: 1., 1: 1.},
                              lambda role, f, shape: face_alpha(f, shape, role == 0), protected)
        self.assertFalse(output[protected].any())
        self.assertFalse(output[40, 50].any())
        self.assertFalse(output[0].any())
        self.assertEqual(output[65, 50, 0], 200)
        self.assertEqual(output[40, 140, 0], 200)

    def test_mask_sequence_and_dimensions_fail_closed(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(RuntimeError, 'one PNG'):
                mask_files(tmp, 1)
            path = Path(tmp) / '00000000.png'
            cv2.imwrite(str(path), np.full((8, 8), 255, np.uint8))
            self.assertEqual(mask_files(tmp, 1), [path])
            self.assertTrue(protected_pixels(path, (8, 8, 3)).all())
            with self.assertRaisesRegex(RuntimeError, 'dimensions'):
                protected_pixels(path, (16, 8, 3))
