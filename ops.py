import os
from torch.utils.cpp_extension import load

_here = os.path.dirname(os.path.abspath(__file__))

_ext = load(
    name="int4_gemv_ext",
    sources=[os.path.join(_here, "kernel.cu")],
    extra_cuda_cflags=["-O3", "--use_fast_math"],
    verbose=True,
)

dequant = _ext.dequant
gemv_int4 = _ext.gemv_int4
