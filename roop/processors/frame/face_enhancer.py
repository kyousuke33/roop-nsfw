from typing import Any, List, Callable

import cv2
import threading

from gfpgan.utils import GFPGANer

import roop.globals
from roop.core import update_status
from roop.face_analyser import get_many_faces
from roop.typing import Frame, Face
from roop.utilities import (
    conditional_download,
    resolve_relative_path,
    is_image,
    is_video
)

FACE_ENHANCER: Any = None
THREAD_SEMAPHORE = threading.Semaphore()
THREAD_LOCK = threading.Lock()
NAME = "face_enhancer"

def get_face_enhancer() -> Any:
    """
    Lấy model GFPGAN để tăng cường khuôn mặt.
    Nếu chưa có, tải model từ đường dẫn chỉ định.
    """
    global FACE_ENHANCER
    with THREAD_LOCK:
        if FACE_ENHANCER is None:
            model_path = resolve_relative_path('../models/GFPGANv1.4.pth')
            # Lưu ý: Điều chỉnh đường dẫn model nếu cần (tham khảo: https://github.com/TencentARC/GFPGAN/issues/399)
            FACE_ENHANCER = GFPGANer(model_path=model_path, upscale=1, device=get_device())
    return FACE_ENHANCER

def get_device() -> str:
    """
    Xác định thiết bị xử lý: nếu có GPU thì trả về 'cuda'; nếu có CoreML/MPS thì 'mps'; ngược lại trả về 'cpu'.
    """
    if 'CUDAExecutionProvider' in roop.globals.execution_providers:
        return 'cuda'
    if 'CoreMLExecutionProvider' in roop.globals.execution_providers:
        return 'mps'
    return 'cpu'

def clear_face_enhancer() -> None:
    """
    Xóa model tăng cường khuôn mặt khỏi bộ nhớ.
    """
    global FACE_ENHANCER
    FACE_ENHANCER = None

def pre_check() -> bool:
    """
    Kiểm tra và tải file model GFPGAN nếu chưa có.
    """
    download_directory_path = resolve_relative_path('../models')
    conditional_download(download_directory_path, ['https://huggingface.co/henryruhs/roop/resolve/main/GFPGANv1.4.pth'])
    return True

def pre_start() -> bool:
    """
    Kiểm tra đầu vào: đảm bảo rằng target (ảnh hoặc video) được chọn.
    """
    if not is_image(roop.globals.target_path) and not is_video(roop.globals.target_path):
        update_status('Chọn một ảnh hoặc video làm mục tiêu (target).', NAME)
        return False
    return True

def post_process() -> None:
    """
    Thực hiện dọn dẹp sau khi xử lý.
    """
    clear_face_enhancer()

def enhance_face(target_face: Face, temp_frame: Frame) -> Frame:
    """
    Tăng cường chất lượng khuôn mặt trong frame.
    """
    start_x, start_y, end_x, end_y = map(int, target_face['bbox'])
    padding_x = int((end_x - start_x) * 0.5)
    padding_y = int((end_y - start_y) * 0.5)
    start_x = max(0, start_x - padding_x)
    start_y = max(0, start_y - padding_y)
    end_x = max(0, end_x + padding_x)
    end_y = max(0, end_y + padding_y)
    temp_face = temp_frame[start_y:end_y, start_x:end_x]
    if temp_face.size:
        with THREAD_SEMAPHORE:
            _, _, enhanced = get_face_enhancer().enhance(temp_face, paste_back=True)
            if enhanced is None or enhanced.shape != temp_face.shape:
                raise RuntimeError('Face enhancer returned invalid crop')
            temp_face = enhanced
        temp_frame[start_y:end_y, start_x:end_x] = temp_face
    return temp_frame

def process_frame(source_face: Face, reference_face: Face, temp_frame: Frame) -> Frame:
    """
    Áp dụng tăng cường cho tất cả các khuôn mặt trong frame.
    """
    many_faces = get_many_faces(temp_frame)
    if many_faces:
        for target_face in many_faces:
            temp_frame = enhance_face(target_face, temp_frame)
    return temp_frame

def process_image(source_path: str, target_path: str, output_path: str) -> None:
    """
    Xử lý ảnh: tăng cường khuôn mặt trong ảnh target.
    """
    target_frame = cv2.imread(target_path)
    result = process_frame(None, None, target_frame)
    cv2.imwrite(output_path, result)

def prepare_video(source_path: str, original_frames: List[str]) -> Callable[[Frame], Frame]:
    return lambda frame: process_frame(None, None, frame)
