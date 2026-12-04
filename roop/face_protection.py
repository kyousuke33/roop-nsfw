"""Conservative geometric face mask plus explicit per-frame occluder protection."""
from pathlib import Path

import cv2
import numpy as np


def face_alpha(face, shape, protect_eyes=False):
    h, w = shape[:2]
    landmarks = getattr(face, 'landmark_2d_106', None)
    mask = np.zeros((h, w), np.uint8)
    if landmarks is None:
        return mask.astype(np.float32)
    points = np.asarray(landmarks, dtype=np.float32)
    if points.shape != (106, 2) or not np.isfinite(points).all():
        return mask.astype(np.float32)
    hull = cv2.convexHull(np.rint(points).astype(np.int32))
    cv2.fillConvexPoly(mask, hull, 255)
    # Inward feather: no output outside the landmark hull, including hair/background.
    width = max(1, float(face.bbox[2] - face.bbox[0]))
    feather = max(2, min(16, int(width * .045)))
    dist = cv2.distanceTransform(mask, cv2.DIST_L2, 3)
    alpha = np.clip(dist / feather, 0, 1).astype(np.float32)
    if protect_eyes:
        kps = np.asarray(face.kps, dtype=np.float32)
        if kps.shape != (5, 2) or not np.isfinite(kps).all():
            return np.zeros_like(alpha)
        left, right = kps[:2]
        axis = right - left
        length = float(np.linalg.norm(axis))
        if length < 2:
            return np.zeros_like(alpha)
        u = axis / length
        v = np.array([-u[1], u[0]])
        center = (left + right) / 2
        corners = [center + a * length * u + b * length * v
                   for a, b in [(-1.05, -.52), (1.05, -.52), (1.05, .42), (-1.05, .42)]]
        protected = np.zeros_like(mask)
        cv2.fillConvexPoly(protected, np.rint(corners).astype(np.int32), 255)
        # Fade away from the protected band, not into it.
        edge = cv2.distanceTransform(255 - protected, cv2.DIST_L2, 3)
        alpha *= np.clip(edge / feather, 0, 1)
    return alpha


def mask_files(directory, count):
    if not directory:
        return []
    root = Path(directory)
    if not root.is_dir():
        raise RuntimeError('Protection mask directory missing')
    files = [root / f'{i:08d}.png' for i in range(count)]
    if any(not p.is_file() for p in files):
        raise RuntimeError('Protection masks must contain one PNG per extracted frame')
    if {p.name for p in root.glob('*.png')} != {p.name for p in files}:
        raise RuntimeError('Protection mask sequence does not match extracted frames')
    return files


def protected_pixels(path, shape):
    data = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
    if data is None or data.shape != shape[:2]:
        raise RuntimeError('Protection mask dimensions do not match frame')
    return data > 0
