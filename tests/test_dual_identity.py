import unittest
from types import SimpleNamespace

import numpy as np

from roop.dual_identity import match_roles, process_dual, select_reference


def face(vector, box):
    a = np.zeros(512, np.float32)
    a[:len(vector)] = vector
    return SimpleNamespace(normed_embedding=a / np.linalg.norm(a), bbox=np.asarray(box))


class DualIdentityTest(unittest.TestCase):
    def setUp(self):
        self.a = face([1, 0, 0], [10, 10, 30, 30])
        self.b = face([0, 1, 0], [60, 10, 80, 30])
        self.c = face([0, 0, 1], [40, 10, 50, 30])
        self.refs = [self.a, self.b]

    def test_reordered_detections_and_reversed_positions(self):
        left = face([0, 1], self.a.bbox)
        right = face([1, 0], self.b.bbox)
        self.assertEqual(match_roles(self.refs, [left, right], .85), {0: 1, 1: 0})
        self.assertEqual(match_roles(self.refs, [right, left], .85), {0: 0, 1: 1})

    def test_missing_and_distractor(self):
        self.assertEqual(match_roles(self.refs, [self.b, self.c], .85), {1: 0})
        self.assertEqual(match_roles(self.refs, [self.c], .85), {})
        self.assertEqual(match_roles(self.refs, [], .85), {})

    def test_ambiguous_and_duplicate_detection_abstain(self):
        equal = face([1, 1], [10, 10, 30, 30])
        self.assertEqual(match_roles(self.refs, [equal], .85), {})
        self.assertEqual(match_roles(self.refs, [self.a, self.a, self.b], .85), {1: 2})

    def test_reference_order_and_strict_index(self):
        self.assertIs(select_reference([self.b, self.a], 0), self.a)
        with self.assertRaisesRegex(RuntimeError, 'out of range'):
            select_reference([self.a], 1)

    def test_independent_engines_and_no_background_or_distractor_edits(self):
        original = np.zeros((48, 100, 3), np.uint8)
        calls = []

        def engine(role, value):
            def get(frame, target, source, paste_back):
                self.assertTrue(np.array_equal(frame, original))
                self.assertEqual(source, role)
                calls.append((role, target))
                frame[:] = value
                return frame
            return SimpleNamespace(get=get)

        output = process_dual(original, self.refs, [0, 1], [engine(0, 90), engine(1, 180)],
                              [self.b, self.c, self.a], .85)
        self.assertEqual(calls, [(0, self.a), (1, self.b)])
        self.assertEqual(output[20, 20, 0], 90)
        self.assertEqual(output[20, 70, 0], 180)
        self.assertFalse(output[:, 40:50].any())
        self.assertFalse(output[0].any())
        self.assertFalse(original.any())
