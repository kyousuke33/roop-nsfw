"""Deterministic two-role association; no gender inference or position-only tracking."""
import numpy as np
from types import SimpleNamespace

MARGIN = 0.15


def embedding(face):
    value = np.asarray(face.normed_embedding, dtype=np.float32)
    if value.shape != (512,) or not np.isfinite(value).all():
        raise RuntimeError('Invalid reference/detection embedding')
    return value


def select_reference(faces, position):
    ordered = sorted(faces or [], key=lambda f: float(f.bbox[0]))
    if not 0 <= position < len(ordered):
        raise RuntimeError('Dual reference position out of range')
    return ordered[position]


def match_roles(references, detections, threshold):
    """One-to-one mutual best matches with separation; abstain on ambiguous faces.

    Stateless by design, so out-of-order resume produces the same assignment.
    """
    if not detections:
        return {}
    refs = np.stack([embedding(f) for f in references])
    found = np.stack([embedding(f) for f in detections])
    distance = np.sum((refs[:, None, :] - found[None, :, :]) ** 2, axis=2)
    result = {}
    for role in range(2):
        j = int(np.argmin(distance[role]))
        score = distance[role, j]
        if score >= threshold or distance[1 - role, j] - score < MARGIN:
            continue
        alternatives = np.delete(distance[role], j)
        if alternatives.size and np.min(alternatives) - score < MARGIN:
            continue
        result[role] = j
    return result


def bounds(face, shape, padding=0.0):
    x0, y0, x1, y1 = np.asarray(face.bbox, dtype=float)
    dx, dy = (x1 - x0) * padding, (y1 - y0) * padding
    h, w = shape[:2]
    return (max(0, int(np.floor(x0 - dx))), max(0, int(np.floor(y0 - dy))),
            max(0, min(w, int(np.ceil(x1 + dx)))), max(0, min(h, int(np.ceil(y1 + dy)))))


def process_dual(frame, references, sources, engines, detections, threshold,
                 matches=None, weights=None, alpha_factory=None, protected=None, render_points=None):
    # Each model receives the unmodified original, never the other role's swap.
    if matches is None:
        matches = match_roles(references, detections, threshold)
    result = frame.copy()
    claimed = np.zeros(frame.shape[:2], dtype=bool)
    for role, j in sorted(matches.items()):
        face = detections[j]
        x0, y0, x1, y1 = bounds(face, frame.shape, .25)
        if x1 <= x0 or y1 <= y0:
            continue
        allowed = np.zeros(frame.shape[:2], dtype=bool)
        allowed[y0:y1, x0:x1] = True
        for k, other in enumerate(detections):
            if k != j:
                a, b, c, d = bounds(other, frame.shape)
                allowed[b:d, a:c] = False
        # Overlapping edited pixels must never be written twice.
        allowed &= ~claimed
        if protected is not None:
            allowed &= ~protected
        # Both supported swap adapters consume only target.kps for alignment.
        aligned_face = SimpleNamespace(kps=render_points[role]) if render_points is not None else face
        swapped = engines[role].get(frame.copy(), aligned_face, sources[role], paste_back=True)
        if swapped.shape != frame.shape or swapped.dtype != frame.dtype:
            raise RuntimeError('Invalid dual model output')
        changed = allowed & np.any(swapped != frame, axis=2)
        if alpha_factory is None:
            result[changed] = swapped[changed]
        else:
            alpha = alpha_factory(role, face, frame.shape)
            changed &= alpha > 0
            weight = alpha[changed, None] * weights[role]
            result[changed] = np.rint(frame[changed] * (1 - weight) + swapped[changed] * weight).clip(0, 255).astype(frame.dtype)
        claimed |= changed
    return result
