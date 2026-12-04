"""Optional ONNX model contracts, independent of the default InsightFace swapper."""
import hashlib
from pathlib import Path

import cv2
import numpy as np

DEFAULT_MODEL = 'inswapper_128'
MODELS = (DEFAULT_MODEL, 'hyperswap_1a_256', 'ghost_1_256')
ASSETS = {
    'hyperswap_1a_256.onnx': ('models-3.3.0', 'c0e98a8a03a238f461ed3d2570e426b49f46745ee400854a60dceeb70c246add'),
    'ghost_1_256.onnx': ('models-3.0.0', '4eac28021ae80128e9262080cf0da850e3190e41862650c9e805f9a516b3e924'),
    'crossface_ghost.onnx': ('models-3.4.0', '9ec5862d9ff1f723a7380ea89baf87cddec9c56670d4db766702657939284957'),
    'arcface_w600k_r50.onnx': ('models-3.0.0', 'f1f79dc3b0b79a69f94799af1fffebff09fbd78fd96a275fd8f0cbbea23270d1'),
}
REQUIRED = {
    'hyperswap_1a_256': ('hyperswap_1a_256.onnx', 'arcface_w600k_r50.onnx'),
    'ghost_1_256': ('ghost_1_256.onnx', 'arcface_w600k_r50.onnx', 'crossface_ghost.onnx'),
}
# Model-specific five-point geometry, normalized to unit crop coordinates.
TEMPLATES = {
    'recognizer': np.array([[.34191607, .46157411], [.65653393, .45983393],
                            [.50022500, .64050536], [.37097589, .82469196],
                            [.63151696, .82325089]], np.float32),
    'hyperswap_1a_256': np.array([[.36167656, .40387734], [.63696719, .40235469],
                                  [.50019687, .56044219], [.38710391, .72160547],
                                  [.61507734, .72034453]], np.float32),
    'ghost_1_256': np.array([[.35473214, .45658929], [.64526786, .45658929],
                            [.5, .61154464], [.37913393, .77687500],
                            [.62086607, .77687500]], np.float32),
}


def verify_assets(model, root):
    for name in REQUIRED[model]:
        path = Path(root) / name
        if not path.is_file():
            raise RuntimeError(f'Missing optional model: {path}; see runtime/README.md')
        h = hashlib.sha256()
        with path.open('rb') as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b''):
                h.update(block)
        if h.hexdigest() != ASSETS[name][1]:
            raise RuntimeError(f'Model SHA-256 mismatch: {path}')


def aligned(frame, landmarks, template, size):
    points = np.asarray(landmarks, dtype=np.float32)
    if points.shape != (5, 2) or not np.isfinite(points).all():
        raise RuntimeError('Invalid face landmarks')
    matrix, _ = cv2.estimateAffinePartial2D(points, TEMPLATES[template] * size, method=cv2.LMEDS)
    if matrix is None or not np.isfinite(matrix).all():
        raise RuntimeError('Unable to align face')
    crop = cv2.warpAffine(frame, matrix, (size, size), borderMode=cv2.BORDER_REPLICATE)
    return crop, matrix


def rgb_tensor(crop):
    return np.ascontiguousarray((crop[:, :, ::-1].astype(np.float32) / 127.5 - 1).transpose(2, 0, 1)[None])


def normalized(embedding):
    embedding = np.asarray(embedding, dtype=np.float32).reshape(1, -1)
    norm = np.linalg.norm(embedding)
    if embedding.shape != (1, 512) or not np.isfinite(norm) or norm < 1e-8:
        raise RuntimeError('Invalid source embedding')
    return embedding / norm


def compose(frame, crop, matrix):
    # Feather only the aligned crop; exact pixels outside the blend support stay unchanged.
    alpha = np.zeros((256, 256), dtype=np.float32)
    alpha[16:-16, 16:-16] = 1
    alpha = cv2.GaussianBlur(alpha, (31, 31), 0)
    inverse = cv2.invertAffineTransform(matrix)
    size = (frame.shape[1], frame.shape[0])
    patch = cv2.warpAffine(crop, inverse, size)
    mask = cv2.warpAffine(alpha, inverse, size).clip(0, 1)
    result = frame.copy()
    active = mask > 0
    weight = mask[active, None]
    result[active] = np.rint(frame[active] * (1 - weight) + patch[active] * weight).clip(0, 255).astype(np.uint8)
    return result


class OptionalSwapper:
    def __init__(self, model, root, providers, source_image):
        import onnxruntime as ort
        verify_assets(model, root)
        self.model = model
        self.source_image = source_image
        self.source_key = None
        self.embedding = None
        root = Path(root)

        def session(name):
            opts = ort.SessionOptions()
            opts.intra_op_num_threads = 2
            opts.inter_op_num_threads = 1
            sess = ort.InferenceSession(str(root / name), sess_options=opts, providers=providers)
            if 'CUDAExecutionProvider' in providers and sess.get_providers()[0] != 'CUDAExecutionProvider':
                raise RuntimeError(f'CUDA provider unavailable for {name}')
            sess.disable_fallback()
            return sess

        self.recognizer = session('arcface_w600k_r50.onnx')
        self.converter = session('crossface_ghost.onnx') if model == 'ghost_1_256' else None
        self.swapper = session(model + '.onnx')
        if {i.name for i in self.swapper.get_inputs()} != {'source', 'target'}:
            raise RuntimeError('Unexpected swapper input contract')

    def source_embedding(self, face):
        key = np.asarray(face.kps, np.float32).tobytes()
        if self.source_key != key:
            crop, _ = aligned(self.source_image, face.kps, 'recognizer', 112)
            embedding = self.recognizer.run(None, {'input': rgb_tensor(crop)})[0]
            embedding = np.asarray(embedding, np.float32).reshape(1, 512)
            if self.converter is not None:
                embedding = self.converter.run(None, {'input': embedding})[0].reshape(1, 512)
                if not np.isfinite(embedding).all() or np.linalg.norm(embedding) < 1e-8:
                    raise RuntimeError('Invalid converted embedding')
            else:
                embedding = normalized(embedding)
            self.embedding = np.ascontiguousarray(embedding, dtype=np.float32)
            self.source_key = key
        return self.embedding

    def get(self, frame, target_face, source_face, paste_back=True):
        crop, matrix = aligned(frame, target_face.kps, self.model, 256)
        result = self.swapper.run(None, {'source': self.source_embedding(source_face),
                                         'target': rgb_tensor(crop)})[0]
        if result.shape != (1, 3, 256, 256) or not np.isfinite(result).all():
            raise RuntimeError('Invalid model output')
        crop = np.rint((result[0].transpose(1, 2, 0)[:, :, ::-1] + 1) * 127.5).clip(0, 255).astype(np.uint8)
        return compose(frame, crop, matrix) if paste_back else (crop, matrix)
