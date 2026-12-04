"""Opt-in CUDA compute preflight. Provider enumeration alone is insufficient."""
import json
import platform
import sys
import tempfile
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
from onnx import helper, TensorProto


def main():
    assert platform.system() == 'Linux' and platform.machine() == 'x86_64'
    assert sys.version_info[:3] == (3, 11, 14)
    assert torch.__version__ == '2.1.2+cu118' and torch.version.cuda == '11.8'
    assert torch.backends.cudnn.version() == 8700
    assert ort.__version__ == '1.18.1'
    assert torch.cuda.is_available(), 'CUDA not available to PyTorch'
    print('GPU:', torch.cuda.get_device_name(0), torch.cuda.get_device_capability(0))
    with torch.inference_mode():
        x = torch.ones((1, 3, 32, 32), device='cuda')
        w = torch.ones((8, 3, 3, 3), device='cuda')
        y = torch.nn.functional.conv2d(x, w)
        torch.cuda.synchronize()
        assert torch.all(y == 27).item()
    del x, w, y
    torch.cuda.empty_cache()
    with tempfile.TemporaryDirectory() as tmp:
        graph = helper.make_graph(
            [helper.make_node('MatMul', ['X', 'W'], ['Y'])], 'cuda-smoke',
            [helper.make_tensor_value_info(k, TensorProto.FLOAT, [16, 16]) for k in ('X', 'W')],
            [helper.make_tensor_value_info('Y', TensorProto.FLOAT, [16, 16])])
        model = helper.make_model(graph, opset_imports=[helper.make_opsetid('', 13)], ir_version=8)
        opts = ort.SessionOptions()
        opts.enable_profiling = True
        opts.profile_file_prefix = str(Path(tmp) / 'profile')
        opts.intra_op_num_threads = opts.inter_op_num_threads = 1
        sess = ort.InferenceSession(
            model.SerializeToString(), sess_options=opts,
            providers=[('CUDAExecutionProvider', {'gpu_mem_limit': 268435456,
                                                  'cudnn_conv_algo_search': 'HEURISTIC'}),
                       'CPUExecutionProvider'])
        sess.disable_fallback()
        assert sess.get_providers()[0] == 'CUDAExecutionProvider', sess.get_providers()
        a = np.ones((16, 16), np.float32)
        assert np.allclose(sess.run(None, {'X': a, 'W': a})[0], 16)
        profile = json.loads(Path(sess.end_profiling()).read_text())
        assert any(e.get('args', {}).get('provider') == 'CUDAExecutionProvider' for e in profile)
    print('GPU_PREFLIGHT_PASS', ort.__version__, torch.__version__)


if __name__ == '__main__':
    main()
