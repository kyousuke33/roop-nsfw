"""Local runtime entrypoint; constrain inference sessions without changing model logic."""
import os
import runpy
import sys

import onnxruntime as ort

native_init = ort.InferenceSession.__init__
threads = int(os.environ.get("ROOP_GUARD_THREADS", "2"))
if threads not in (1, 2):
    raise ValueError("Invalid guarded thread budget")

def bounded_init(self, path_or_bytes, sess_options=None, *args, **kwargs):
    options = sess_options if sess_options is not None else ort.SessionOptions()
    options.intra_op_num_threads = threads
    options.inter_op_num_threads = 1
    options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    options.add_session_config_entry('session.intra_op.allow_spinning', '0')
    options.add_session_config_entry('session.inter_op.allow_spinning', '0')
    native_init(self, path_or_bytes, options, *args, **kwargs)
    print('ORT_THREAD_LIMIT', self.get_session_options().intra_op_num_threads,
          self.get_session_options().inter_op_num_threads, flush=True)

ort.InferenceSession.__init__ = bounded_init
sys.path.insert(0, os.getcwd())
sys.argv[0] = 'run.py'
runpy.run_path('run.py', run_name='__main__')
