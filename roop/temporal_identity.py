"""Chronological dual association, independent of frame render/resume order."""
import numpy as np

from roop.dual_identity import embedding, match_roles


def overlap(a, b):
    a, b = np.asarray(a), np.asarray(b)
    intersection = np.maximum(0, np.minimum(a[2:], b[2:]) - np.maximum(a[:2], b[:2]))
    area = float(np.prod(intersection))
    union = float(np.prod(np.maximum(0, a[2:] - a[:2])) + np.prod(np.maximum(0, b[2:] - b[:2])) - area)
    return area / union if union > 0 else 0.0


def smooth_alignment(previous, current, previous_points):
    """Damp small normalized landmark jitter, but reset on pose/position jumps."""
    points = np.asarray(current.kps, np.float32)
    if previous is None or previous_points is None or overlap(previous.bbox, current.bbox) < .45:
        return points.copy()
    old_box, box = np.asarray(previous.bbox, np.float32), np.asarray(current.bbox, np.float32)
    old_size, size = old_box[2:] - old_box[:2], box[2:] - box[:2]
    if np.min(old_size) < 2 or np.min(size) < 2:
        return points.copy()
    projected = (np.asarray(previous_points) - old_box[:2]) / old_size * size + box[:2]
    if np.max(np.abs((projected - points) / size)) > .08:
        return points.copy()
    return (.65 * points + .35 * projected).astype(np.float32)


class DualTrack:
    """Fixed reference identity; continuity never overrides a conflicting identity."""
    def __init__(self, references, threshold):
        self.references = references
        self.threshold = threshold
        self.previous = [None, None]
        self.gaps = [0, 0]
        self.age = [0, 0]
        self.alignment = [None, None]
        self.render_points = {}

    def step(self, detections):
        strong = match_roles(self.references, detections, self.threshold)
        matches = dict(strong)
        occupied = set(matches.values())
        for role in range(2):
            old = self.previous[role]
            if role in matches or old is None or self.gaps[role] > 1:
                continue
            candidates = []
            for j, face in enumerate(detections):
                if j in occupied:
                    continue
                e = embedding(face)
                score = float(np.sum((embedding(self.references[role]) - e) ** 2))
                other = float(np.sum((embedding(self.references[1 - role]) - e) ** 2))
                continuity = float(np.sum((embedding(old) - e) ** 2))
                # Never bridge a missing detection or a contradictory identity.
                if score < self.threshold and other - score >= .10 and continuity < .25 and overlap(old.bbox, face.bbox) >= .45:
                    candidates.append(j)
            if len(candidates) == 1:
                j = candidates[0]
                # Require a unique spatial continuation even among unassigned detections.
                if sum(overlap(old.bbox, f.bbox) >= .45 for f in detections) == 1:
                    matches[role] = j
                    occupied.add(j)
        weights = {}
        self.render_points = {}
        for role in range(2):
            if role in matches:
                self.age[role] = min(self.age[role] + 1, 2) if not self.gaps[role] else 1
                face = detections[matches[role]]
                points = smooth_alignment(self.previous[role] if not self.gaps[role] else None,
                                          face, self.alignment[role])
                self.alignment[role] = points
                self.render_points[role] = points
                self.previous[role] = face
                self.gaps[role] = 0
                weights[role] = .85 if self.age[role] == 1 else 1.0
            else:
                self.gaps[role] += 1
                self.age[role] = 0
                self.alignment[role] = None
                if self.gaps[role] > 1:
                    self.previous[role] = None
        return matches, weights
