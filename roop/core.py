#!/usr/bin/env python3

import os
import sys
# Đặt biến môi trường: sử dụng single thread giúp cải thiện hiệu suất với CUDA – cần thiết lập trước khi import torch
if any(arg.startswith('--execution-provider') for arg in sys.argv):
    os.environ['OMP_NUM_THREADS'] = '1'
# Giảm mức log của tensorflow
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

import warnings
from typing import List
import platform
import signal
import shutil
import argparse
import onnxruntime
import tensorflow
import roop.globals
import roop.metadata

from roop.predictor import predict_image, predict_video
from roop.video_pipeline import run_video
from roop.swap_models import MODELS, DEFAULT_MODEL
from roop.processors.frame.core import get_frame_processors_modules
from roop.utilities import (
    has_image_extension, is_image, is_video, normalize_output_path
)

ui = None

# Bỏ qua một số cảnh báo không cần thiết
warnings.filterwarnings('ignore', category=FutureWarning, module='insightface')
warnings.filterwarnings('ignore', category=UserWarning, module='torchvision')

def parse_args() -> None:
    """
    Hàm parse_args() xử lý các đối số dòng lệnh.
    Đã thêm tham số --resume-frame để hỗ trợ tiếp tục xử lý video từ một frame cụ thể.
    """
    # Bắt sự kiện Ctrl+C
    signal.signal(signal.SIGINT, lambda signal_number, frame: destroy())
    
    program = argparse.ArgumentParser(formatter_class=lambda prog: argparse.HelpFormatter(prog, max_help_position=100))
    
    program.add_argument('-s', '--source', help='Chọn ảnh khuôn mặt', dest='source_path')
    program.add_argument('-t', '--target', help='Chọn ảnh hoặc video đầu vào', dest='target_path')
    program.add_argument('-o', '--output', help='Chọn file hoặc thư mục đầu ra', dest='output_path')
    program.add_argument('--frame-processor', help='Các bộ xử lý frame (ví dụ: face_swapper, face_enhancer, ...)', 
                         dest='frame_processor', default=['face_swapper'], nargs='+')
    program.add_argument('--face-swapper-model', choices=MODELS, default=DEFAULT_MODEL, help='Face swap model')
    program.add_argument('--second-source', help='Second source portrait (dual video mode)')
    program.add_argument('--second-face-swapper-model', choices=MODELS, default=DEFAULT_MODEL)
    program.add_argument('--second-reference-face-position', type=int, help='Second target face index, left to right')
    program.add_argument('--second-reference-frame-number', type=int, help='Second target reference frame (zero-based)')
    program.add_argument('--protect-eye-region', choices=['none', 'a', 'b', 'both'], default='none', help='Keep original eye/glasses region for selected dual roles')
    program.add_argument('--protection-masks', help='Directory of per-frame PNG masks (nonzero pixels protected)')
    program.add_argument('--keep-fps', help='Giữ nguyên FPS của video đầu vào', dest='keep_fps', action='store_true')
    program.add_argument('--keep-frames', help='Lưu các frame tạm thời', dest='keep_frames', action='store_true')
    program.add_argument('--skip-audio', help='Bỏ qua âm thanh của video đầu vào', dest='skip_audio', action='store_true')
    program.add_argument('--many-faces', help='Xử lý tất cả các khuôn mặt', dest='many_faces', action='store_true')
    program.add_argument('--reference-face-position', help='Vị trí khuôn mặt tham chiếu', dest='reference_face_position', type=int, default=0)
    program.add_argument('--reference-frame-number', help='Số thứ tự frame tham chiếu', dest='reference_frame_number', type=int, default=0)
    program.add_argument('--similar-face-distance', help='Khoảng cách khuôn mặt dùng để nhận diện', dest='similar_face_distance', type=float, default=0.85)
    program.add_argument('--temp-frame-format', help='Định dạng ảnh cho frame tạm', dest='temp_frame_format', default='png', choices=['jpg', 'png'])
    program.add_argument('--temp-frame-quality', help='Chất lượng ảnh cho frame tạm', dest='temp_frame_quality', type=int, default=0, choices=range(101), metavar='[0-100]')
    program.add_argument('--output-video-encoder', help='Bộ mã hóa video đầu ra', dest='output_video_encoder', default='libx264', 
                         choices=['libx264', 'libx265', 'libvpx-vp9', 'h264_nvenc', 'hevc_nvenc'])
    program.add_argument('--output-video-quality', help='Chất lượng video đầu ra', dest='output_video_quality', type=int, default=35, choices=range(101), metavar='[0-100]')
    program.add_argument('--max-memory', help='Giới hạn RAM sử dụng (GB)', dest='max_memory', type=int)
    program.add_argument('--execution-provider', help='Execution provider (ví dụ: cpu, ...)', dest='execution_provider', 
                         default=['cpu'], choices=suggest_execution_providers(), nargs='+')
    program.add_argument('--execution-threads', help='Số luồng xử lý', dest='execution_threads', type=int, default=suggest_execution_threads())
    # --- THÊM THAM SỐ HỖ TRỢ RESUME ---
    program.add_argument('--resume-frame', help='Ưu tiên resume từ frame (1-based); luôn bù các frame thiếu',
                         dest='resume_frame', type=int, default=1)
    program.add_argument('-v', '--version', action='version', version=f'{roop.metadata.name} {roop.metadata.version}')

    args = program.parse_args()

    # Gán các giá trị nhận được vào biến toàn cục của roop
    roop.globals.source_path = args.source_path
    roop.globals.target_path = args.target_path
    roop.globals.output_path = normalize_output_path(roop.globals.source_path, roop.globals.target_path, args.output_path)
    roop.globals.headless = roop.globals.source_path is not None and roop.globals.target_path is not None and roop.globals.output_path is not None
    roop.globals.frame_processors = args.frame_processor
    roop.globals.face_swapper_model = args.face_swapper_model
    roop.globals.second_source_path = args.second_source
    roop.globals.second_face_swapper_model = args.second_face_swapper_model
    roop.globals.second_reference_face_position = args.second_reference_face_position
    roop.globals.second_reference_frame_number = (args.second_reference_frame_number
                                                 if args.second_reference_frame_number is not None
                                                 else args.reference_frame_number)
    roop.globals.protect_eye_region = args.protect_eye_region
    roop.globals.protection_masks = args.protection_masks
    if not args.second_source and (args.protect_eye_region != "none" or args.protection_masks):
        program.error("Protection options require dual video mode")
    if args.second_source:
        if (args.protect_eye_region != "none" or args.protection_masks) and args.frame_processor != ["face_swapper"]:
            program.error("Explicit protection requires face_swapper only; later enhancers can alter protected pixels")
        if not roop.globals.headless or not is_video(args.target_path) or args.many_faces:
            program.error('Dual mode requires headless video and cannot use --many-faces')
        if args.second_reference_face_position is None or min(args.reference_face_position, args.second_reference_face_position,
                                                               args.reference_frame_number, roop.globals.second_reference_frame_number) < 0:
            program.error('Dual mode requires nonnegative reference frame/face indexes for both roles')
        if args.frame_processor.count('face_swapper') != 1 or args.frame_processor[0] != 'face_swapper':
            program.error('Dual mode requires face_swapper first and exactly once')
    elif args.second_reference_face_position is not None or args.second_reference_frame_number is not None:
        program.error('Second reference requires --second-source')
    roop.globals.keep_fps = args.keep_fps
    roop.globals.keep_frames = args.keep_frames
    roop.globals.skip_audio = args.skip_audio
    roop.globals.many_faces = args.many_faces
    roop.globals.reference_face_position = args.reference_face_position
    roop.globals.reference_frame_number = args.reference_frame_number
    roop.globals.similar_face_distance = args.similar_face_distance
    roop.globals.temp_frame_format = args.temp_frame_format
    roop.globals.temp_frame_quality = args.temp_frame_quality
    roop.globals.output_video_encoder = args.output_video_encoder
    roop.globals.output_video_quality = args.output_video_quality
    roop.globals.max_memory = args.max_memory
    roop.globals.execution_providers = decode_execution_providers(args.execution_provider)
    roop.globals.execution_threads = args.execution_threads
    # Lưu giá trị resume_frame vào globals
    roop.globals.resume_frame = args.resume_frame

def encode_execution_providers(execution_providers: List[str]) -> List[str]:
    return [execution_provider.replace('ExecutionProvider', '').lower() for execution_provider in execution_providers]

def decode_execution_providers(execution_providers: List[str]) -> List[str]:
    return [provider for provider, encoded_execution_provider in zip(onnxruntime.get_available_providers(), encode_execution_providers(onnxruntime.get_available_providers()))
            if any(execution_provider in encoded_execution_provider for execution_provider in execution_providers)]

def suggest_execution_providers() -> List[str]:
    return encode_execution_providers(onnxruntime.get_available_providers())

def suggest_execution_threads() -> int:
    if 'CUDAExecutionProvider' in onnxruntime.get_available_providers():
        return 8
    return 1

def limit_resources() -> None:
    # Ngăn ngừa rò rỉ bộ nhớ của tensorflow
    gpus = tensorflow.config.experimental.list_physical_devices('GPU')
    for gpu in gpus:
        tensorflow.config.experimental.set_virtual_device_configuration(gpu, [
            tensorflow.config.experimental.VirtualDeviceConfiguration(memory_limit=1024)
        ])
    # Giới hạn sử dụng bộ nhớ
    if roop.globals.max_memory:
        memory = roop.globals.max_memory * 1024 ** 3
        if platform.system().lower() == 'darwin':
            memory = roop.globals.max_memory * 1024 ** 6
        if platform.system().lower() == 'windows':
            import ctypes
            kernel32 = ctypes.windll.kernel32  # type: ignore[attr-defined]
            kernel32.SetProcessWorkingSetSize(-1, ctypes.c_size_t(memory), ctypes.c_size_t(memory))
        else:
            import resource
            resource.setrlimit(resource.RLIMIT_DATA, (memory, memory))

def pre_check() -> bool:
    if sys.version_info < (3, 9):
        update_status('Phiên bản Python không được hỗ trợ - hãy nâng cấp lên 3.9 hoặc cao hơn.')
        return False
    if not shutil.which('ffmpeg') or not shutil.which('ffprobe'):
        update_status('ffmpeg/ffprobe chưa được cài đặt.')
        return False
    return True

def update_status(message: str, scope: str = 'ROOP.CORE') -> None:
    print(f'[{scope}] {message}')
    if ui is not None and not roop.globals.headless:
        ui.update_status(message)

def start() -> None:
    """
    Hàm start() xử lý logic chính của quá trình chuyển đổi.
    Đối với ảnh: xử lý theo quy trình image-to-image.
    Đối với video: trích xuất frame, áp dụng tính năng resume (nếu có), xử lý từng frame, ghép lại video và phục hồi âm thanh.
    """
    # Kiểm tra các điều kiện trước khi bắt đầu
    for frame_processor in get_frame_processors_modules(roop.globals.frame_processors):
        if not frame_processor.pre_start():
            if roop.globals.headless:
                raise SystemExit(1)
            return

    # Nếu đầu vào là ảnh
    if has_image_extension(roop.globals.target_path):
        if predict_image(roop.globals.target_path):
            destroy()
        shutil.copy2(roop.globals.target_path, roop.globals.output_path)
        for frame_processor in get_frame_processors_modules(roop.globals.frame_processors):
            update_status('Đang xử lý...', frame_processor.NAME)
            frame_processor.process_image(roop.globals.source_path, roop.globals.output_path, roop.globals.output_path)
            frame_processor.post_process()
        if is_image(roop.globals.target_path):
            update_status('Xử lý ảnh thành công!')
        else:
            update_status('Xử lý ảnh thất bại!')
        return

    # Nếu đầu vào là video
    if predict_video(roop.globals.target_path):
        destroy()
    try:
        run_video(get_frame_processors_modules(roop.globals.frame_processors), update_status)
    except Exception as exc:
        update_status(f'Xử lý video thất bại; giữ checkpoint: {exc}')
        if roop.globals.headless:
            raise SystemExit(1) from exc
        return
    update_status('Xử lý video thành công!')


def destroy() -> None:
    # Cancellation must not delete recoverable checkpoints.
    sys.exit(130)

def run() -> None:
    global ui
    parse_args()
    if not pre_check():
        raise SystemExit(1)
    for frame_processor in get_frame_processors_modules(roop.globals.frame_processors):
        if not frame_processor.pre_check():
            raise SystemExit(1)
    limit_resources()
    if roop.globals.headless:
        start()
    else:
        import roop.ui as ui
        window = ui.init(start, destroy)
        window.mainloop()
