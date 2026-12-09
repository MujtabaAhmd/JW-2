"""CPU ONNX Runtime and GPU TensorRT 10.x; no PyCUDA or PyTorch on Jetson."""
import ctypes as C
import ctypes.util
from pathlib import Path
import numpy as np

class CPU:
    def __init__(self, path, threads):
        import onnxruntime as ort
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = threads
        opts.inter_op_num_threads = 1
        opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.session = ort.InferenceSession(str(path), sess_options=opts,
                                            providers=['CPUExecutionProvider'])
        assert self.session.get_providers() == ['CPUExecutionProvider']
        self.input = self.session.get_inputs()[0].name
        self.names = [x.name for x in self.session.get_outputs()]
    def run(self, x):
        return dict(zip(self.names, self.session.run(self.names, {self.input: x})))
    def close(self):
        self.session = None

class GPU:
    def __init__(self, path):
        import tensorrt as trt
        self.buffers = {}
        self.stream = C.c_void_p()
        self.cu = None
        try:
            lib = ctypes.util.find_library('cudart') or 'libcudart.so.13'
            try:
                self.cu = C.CDLL(lib)
            except OSError:
                self.cu = C.CDLL('/usr/local/cuda-13.2/lib64/libcudart.so.13')
            signatures = {
                'cudaSetDevice': [C.c_int], 'cudaMalloc': [C.POINTER(C.c_void_p), C.c_size_t],
                'cudaFree': [C.c_void_p], 'cudaStreamCreate': [C.POINTER(C.c_void_p)],
                'cudaStreamDestroy': [C.c_void_p], 'cudaStreamSynchronize': [C.c_void_p],
                'cudaMemcpy': [C.c_void_p, C.c_void_p, C.c_size_t, C.c_int],
            }
            for name, args in signatures.items():
                f = getattr(self.cu, name); f.argtypes = args; f.restype = C.c_int
            self.cu.cudaGetErrorString.argtypes = [C.c_int]
            self.cu.cudaGetErrorString.restype = C.c_char_p
            self.call('cudaSetDevice', 0)
            self.logger = trt.Logger(trt.Logger.WARNING)
            self.runtime = trt.Runtime(self.logger)
            self.engine = self.runtime.deserialize_cuda_engine(Path(path).read_bytes())
            if self.engine is None: raise RuntimeError('TensorRT engine failed to deserialize')
            self.context = self.engine.create_execution_context()
            if self.context is None: raise RuntimeError('TensorRT context creation failed')
            self.call('cudaStreamCreate', C.byref(self.stream))
            inputs = []
            for i in range(self.engine.num_io_tensors):
                name = self.engine.get_tensor_name(i)
                shape = tuple(self.context.get_tensor_shape(name))
                if any(d <= 0 for d in shape):
                    raise ValueError(f'{name}: expected fixed dimensions, got {shape}')
                if self.engine.get_tensor_location(name) != trt.TensorLocation.DEVICE:
                    raise ValueError(f'{name}: expected device tensor')
                host = np.empty(shape, dtype=trt.nptype(self.engine.get_tensor_dtype(name)))
                ptr = C.c_void_p()
                self.call('cudaMalloc', C.byref(ptr), host.nbytes)
                self.buffers[name] = (host, ptr)
                if not self.context.set_tensor_address(name, ptr.value):
                    raise RuntimeError(f'Cannot bind {name}')
                if self.engine.get_tensor_mode(name) == trt.TensorIOMode.INPUT:
                    inputs.append(name)
            if len(inputs) != 1: raise ValueError('Expected exactly one input')
            self.input = inputs[0]
        except BaseException:
            self.close()
            raise
    def call(self, name, *args):
        status = getattr(self.cu, name)(*args)
        if status:
            raise RuntimeError(f'{name}: {self.cu.cudaGetErrorString(status).decode()}')
    def run(self, x):
        host, ptr = self.buffers[self.input]
        if host.shape != x.shape: raise ValueError((host.shape, x.shape))
        x = np.ascontiguousarray(x, dtype=host.dtype)
        # Blocking copy plus stream synchronization: measured time includes all transfers.
        self.call('cudaMemcpy', ptr, x.ctypes.data, x.nbytes, 1)
        if not self.context.execute_async_v3(stream_handle=self.stream.value):
            raise RuntimeError('GPU execution failed')
        self.call('cudaStreamSynchronize', self.stream)
        out = {}
        for name, (host, ptr) in self.buffers.items():
            if name != self.input:
                self.call('cudaMemcpy', host.ctypes.data, ptr, host.nbytes, 2)
                out[name] = host
        return out  # Buffers reused; consume immediately or make copies.
    def close(self):
        if self.cu is None: return
        if self.stream.value: self.cu.cudaStreamSynchronize(self.stream)
        self.context = None
        for host, ptr in self.buffers.values(): self.cu.cudaFree(ptr)
        self.buffers.clear()
        if self.stream.value:
            self.cu.cudaStreamDestroy(self.stream); self.stream = C.c_void_p()
        self.engine = None
        self.runtime = None
