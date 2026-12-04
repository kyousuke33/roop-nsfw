import hashlib
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from roop import swap_models as models


class ModelContractTest(unittest.TestCase):
    def test_default_is_native_inswapper(self):
        self.assertEqual(models.DEFAULT_MODEL, 'inswapper_128')
        self.assertEqual(len(models.MODELS), 3)

    def test_missing_and_corrupt_optional_asset_fail_closed(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            names = models.REQUIRED['ghost_1_256']
            with self.assertRaisesRegex(RuntimeError, 'Missing optional model'):
                models.verify_assets('ghost_1_256', root)
            for name in names:
                (root / name).write_bytes(b'fixture')
            with self.assertRaisesRegex(RuntimeError, 'SHA-256 mismatch'):
                models.verify_assets('ghost_1_256', root)
            fake = {name: ('fixture', hashlib.sha256(b'fixture').hexdigest()) for name in names}
            with patch.dict(models.ASSETS, fake):
                models.verify_assets('ghost_1_256', root)

    def test_invalid_embedding(self):
        for value in (np.zeros(512), np.ones(10), np.full(512, np.nan)):
            with self.assertRaisesRegex(RuntimeError, 'Invalid source embedding'):
                models.normalized(value)
        self.assertAlmostEqual(float(np.linalg.norm(models.normalized(np.ones(512)))), 1, places=6)

    def test_alignment_and_blend_support(self):
        frame = np.full((512, 512, 3), 40, dtype=np.uint8)
        for name in models.MODELS[1:]:
            points = models.TEMPLATES[name] * 256 + 100
            crop, matrix = models.aligned(frame, points, name, 256)
            self.assertEqual(crop.shape, (256, 256, 3))
            self.assertEqual(models.rgb_tensor(crop).shape, (1, 3, 256, 256))
            result = models.compose(frame, np.full_like(crop, 200), matrix)
            self.assertTrue(np.array_equal(result[:90], frame[:90]))
            self.assertTrue(np.array_equal(result[:, :90], frame[:, :90]))
            self.assertTrue(np.array_equal(result[360:], frame[360:]))
            self.assertTrue(np.array_equal(result[:, 360:], frame[:, 360:]))
            self.assertEqual(result[220, 220, 0], 200)
            self.assertEqual(result.dtype, frame.dtype)

    def test_bad_landmarks_rejected(self):
        with self.assertRaisesRegex(RuntimeError, 'Invalid face landmarks'):
            models.aligned(np.zeros((10, 10, 3), np.uint8), np.zeros((4, 2)), 'recognizer', 112)
