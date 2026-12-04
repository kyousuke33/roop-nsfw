import typing
from typing import List, Callable

import os
import cv2
import insightface
import threading
import requests

import roop.globals
from roop.core import update_status
from roop.video_pipeline import read_frame
from roop.swap_models import DEFAULT_MODEL, OptionalSwapper, verify_assets
from roop.dual_identity import MARGIN, embedding, process_dual, select_reference
from roop.temporal_identity import DualTrack
from roop.face_protection import face_alpha, mask_files, protected_pixels
import numpy as np
from roop.face_analyser import get_one_face, get_many_faces, find_similar_face, clear_face_analyser
from roop.face_reference import clear_face_reference
from roop.typing import Face, Frame
from roop.utilities import (
    resolve_relative_path,
    is_image,
    is_video
)

FACE_SWAPPER: typing.Any = None
FACE_SWAPPER_KEY = None
THREAD_LOCK = threading.Lock()
NAME = "ROOP.FACE-SWAPPER"

def get_face_swapper() -> typing.Any:
    global FACE_SWAPPER, FACE_SWAPPER_KEY
    with THREAD_LOCK:
        model = roop.globals.face_swapper_model
        key = (model, tuple(roop.globals.execution_providers), roop.globals.source_path)
        if FACE_SWAPPER is None or FACE_SWAPPER_KEY != key:
            if model == DEFAULT_MODEL:
                model_path = resolve_relative_path('../models/inswapper_128.onnx')
                FACE_SWAPPER = insightface.model_zoo.get_model(
                    model_path, providers=roop.globals.execution_providers)
            else:
                FACE_SWAPPER = OptionalSwapper(model, resolve_relative_path('../models'),
                                              roop.globals.execution_providers,
                                              read_frame(roop.globals.source_path))
            FACE_SWAPPER_KEY = key
    return FACE_SWAPPER


def clear_face_swapper() -> None:
    global FACE_SWAPPER, FACE_SWAPPER_KEY
    FACE_SWAPPER = None
    FACE_SWAPPER_KEY = None

def download_file(url: str, dest_path: str) -> None:
    response = requests.get(url, stream=True)
    response.raise_for_status()
    total_size = int(response.headers.get('content-length', 0))
    with open(dest_path, 'wb') as f:
        for chunk in response.iter_content(chunk_size=8192):
            if chunk:
                f.write(chunk)
    actual_size = os.path.getsize(dest_path)
    if total_size and actual_size < total_size:
        raise IOError(f"File tải xuống không đầy đủ: {actual_size} < {total_size}")

def pre_check() -> bool:
    models_dir = resolve_relative_path("../models")
    models = {roop.globals.face_swapper_model}
    if roop.globals.second_source_path:
        models.add(roop.globals.second_face_swapper_model)
    try:
        for model in models - {DEFAULT_MODEL}:
            verify_assets(model, models_dir)
    except (OSError, RuntimeError, KeyError) as exc:
        update_status(str(exc), NAME)
        return False
    if DEFAULT_MODEL not in models:
        return True
    if not os.path.exists(models_dir):
        os.makedirs(models_dir)
    model_path = os.path.join(models_dir, "inswapper_128.onnx")
    if not os.path.exists(model_path):
        print(f"File mô hình không tồn tại tại {model_path}. Đang tải lại file model...")
        # URL tải về: đảm bảo đây là direct download link từ Hugging Face hoặc dịch vụ khác.
        model_url = "https://huggingface.co/TMElyralab/MuseV/resolve/9c911e064d6c3de4cf5a344a3c6a6981df8cd720/insightface/models/inswapper_128.onnx"
        try:
            download_file(model_url, model_path)
            print("Tải file mô hình thành công!")
        except Exception as e:
            print("Lỗi khi tải file mô hình:", e)
            return False
    return True

def pre_start() -> bool:
    if not is_image(roop.globals.source_path):
        update_status("Chọn một ảnh làm nguồn (source).", NAME)
        return False
    elif not get_one_face(cv2.imread(roop.globals.source_path)):
        update_status("Không phát hiện khuôn mặt trong ảnh nguồn (source).", NAME)
        return False
    if roop.globals.second_source_path and not is_image(roop.globals.second_source_path):
        update_status("Invalid second source image", NAME)
        return False
    if not is_image(roop.globals.target_path) and not is_video(roop.globals.target_path):
        update_status("Chọn một ảnh hoặc video làm mục tiêu (target).", NAME)
        return False
    return True

def post_process() -> None:
    clear_face_swapper()
    clear_face_reference()

def swap_face(source_face: Face, target_face: Face, temp_frame: Frame) -> Frame:
    return get_face_swapper().get(temp_frame, target_face, source_face, paste_back=True)

def process_frame(source_face: Face, reference_face: Face, temp_frame: Frame) -> Frame:
    if roop.globals.many_faces:
        many_faces = get_many_faces(temp_frame)
        if many_faces:
            for target_face in many_faces:
                temp_frame = swap_face(source_face, target_face, temp_frame)
    else:
        target_face = find_similar_face(temp_frame, reference_face)
        if target_face:
            temp_frame = swap_face(source_face, target_face, temp_frame)
    return temp_frame

def process_image(source_path: str, target_path: str, output_path: str) -> None:
    source_face = get_one_face(cv2.imread(source_path))
    target_frame = cv2.imread(target_path)
    reference_face = None if roop.globals.many_faces else get_one_face(
        target_frame, roop.globals.reference_face_position
    )
    result = process_frame(source_face, reference_face, target_frame)
    cv2.imwrite(output_path, result)

def prepare_video(source_path: str, original_frames: List[str]) -> Callable[[Frame], Frame]:
    if roop.globals.second_source_path:
        return prepare_dual_video(source_path, original_frames)
    source_face = get_one_face(read_frame(source_path))
    if source_face is None:
        raise RuntimeError('No source face')
    reference_face = None
    if not roop.globals.many_faces:
        index = roop.globals.reference_frame_number
        if index is None or not 0 <= index < len(original_frames):
            raise RuntimeError('Reference frame is out of range')
        reference_face = get_one_face(read_frame(original_frames[index]), roop.globals.reference_face_position)
        if reference_face is None:
            raise RuntimeError('No reference face in selected original frame')
    return lambda frame: process_frame(source_face, reference_face, frame)


def prepare_dual_video(source_path, original_frames):
    settings = roop.globals
    paths = [source_path, settings.second_source_path]
    model_names = [settings.face_swapper_model, settings.second_face_swapper_model]
    indexes = [(settings.reference_frame_number, settings.reference_face_position),
               (settings.second_reference_frame_number, settings.second_reference_face_position)]
    sources, references, images = [], [], []
    for path, (frame_index, position) in zip(paths, indexes):
        image = read_frame(path)
        found = get_many_faces(image) or []
        if len(found) != 1:
            raise RuntimeError('Each dual source portrait must contain exactly one face')
        if not 0 <= frame_index < len(original_frames):
            raise RuntimeError('Dual reference frame out of range')
        reference = select_reference(get_many_faces(read_frame(original_frames[frame_index])), position)
        sources.append(found[0])
        references.append(reference)
        images.append(image)
    separation = float(np.sum((embedding(references[0]) - embedding(references[1])) ** 2))
    if separation < max(MARGIN, settings.similar_face_distance):
        raise RuntimeError('Dual references are not sufficiently distinct')
    tracked = TrackedDual(original_frames, references, sources, [], settings)
    clear_face_analyser()
    engines = []
    native = None
    for model, image in zip(model_names, images):
        if model == DEFAULT_MODEL:
            if native is None:
                native = insightface.model_zoo.get_model(resolve_relative_path('../models/inswapper_128.onnx'),
                                                         providers=settings.execution_providers)
            engines.append(native)
        else:
            engines.append(OptionalSwapper(model, resolve_relative_path('../models'), settings.execution_providers, image))
    tracked.engines = engines
    return tracked


class TrackedDual:
    def __init__(self, originals, references, sources, engines, settings):
        self.references = references
        self.sources = sources
        self.engines = engines
        self.threshold = settings.similar_face_distance
        self.eye_region = settings.protect_eye_region
        self.masks = mask_files(settings.protection_masks, len(originals))
        self.plan = []
        tracker = DualTrack(references, self.threshold)
        # Complete chronological association before rendering; no mutable state in render order.
        for path in originals:
            detections = get_many_faces(read_frame(path)) or []
            matches, weights = tracker.step(detections)
            self.plan.append((detections, matches, weights, dict(tracker.render_points)))
        print(f'Dual tracking plan: {len(self.plan)} frames', flush=True)

    def process_indexed(self, index, frame):
        detections, matches, weights, points = self.plan[index]
        protected = protected_pixels(self.masks[index], frame.shape) if self.masks else None

        def alpha(role, face, shape):
            return face_alpha(face, shape, self.eye_region in ('both', ('a', 'b')[role]))

        return process_dual(frame, self.references, self.sources, self.engines, detections,
                            self.threshold, matches, weights, alpha, protected, points)
