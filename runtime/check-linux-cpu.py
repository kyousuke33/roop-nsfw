"""Fail early when the qualified standalone CPU dependency contract is broken."""
import importlib.metadata as metadata
import platform
import shutil
import sys

import cv2
import insightface
import onnxruntime
import opennsfw2
import tensorflow
import torch
import torchvision
from gfpgan.utils import GFPGANer


def main():
    expected = {
        'numpy': '1.26.4', 'onnx': '1.16.2', 'onnxruntime': '1.24.3',
        'tensorflow': '2.15.1', 'keras': '2.15.0', 'opennsfw2': '0.10.2',
        'torch': '2.1.2+cpu', 'torchvision': '0.16.2+cpu', 'gfpgan': '1.3.8',
        'insightface': '0.7.3', 'opencv-python': '4.11.0.86',
        'opencv-python-headless': '4.11.0.86', 'protobuf': '4.25.8',
    }
    assert platform.system() == 'Linux' and platform.machine() == 'x86_64'
    assert sys.version_info[:3] == (3, 11, 14)
    for package, version in expected.items():
        actual = metadata.version(package)
        if actual != version:
            raise RuntimeError(f'{package}: expected {version}, got {actual}')
    for name in ('ffmpeg', 'ffprobe'):
        if shutil.which(name) is None:
            raise RuntimeError(f'{name} not on PATH')
    assert 'CPUExecutionProvider' in onnxruntime.get_available_providers()
    assert torch.version.cuda is None
    assert cv2.__version__ == '4.11.0'
    cv2.destroyAllWindows()
    print('STANDALONE_PREFLIGHT_PASS', expected)
    print('Imports:', insightface.__version__, tensorflow.__version__, torchvision.__version__,
          opennsfw2.__name__, GFPGANer.__name__)


if __name__ == '__main__':
    main()
