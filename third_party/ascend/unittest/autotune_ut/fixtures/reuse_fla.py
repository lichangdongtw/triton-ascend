# FLA e6cf7c9 checkout / upstream 5752e83; MIT, see reuse_fla.LICENSE.
import triton.language as tl


# sigmoid_fwd_kernel/kernels.py sha256=873577414f431023f4985fbd48e85a8d0efe5742e949827cf8d5981d9acc345f
def exp(x): return tl.exp(x.to(tl.float32))


# sigmoid_fwd_kernel/kernels.py sha256=873577414f431023f4985fbd48e85a8d0efe5742e949827cf8d5981d9acc345f
def sigmoid_fwd_kernel(
    x, y,
    T,
    D: tl.constexpr,
    stride_x_row,
    stride_y_row,
    B: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * B + tl.arange(0, B)
    mask = offs < T
    row = offs // D
    col = offs % D
    x_off = row * stride_x_row + col
    y_off = row * stride_y_row + col
    x_val = tl.load(x + x_off, mask=mask, other=0.).to(tl.float32)
    y_val = 1.0 / (1.0 + exp(-x_val))
    tl.store(y + y_off, y_val.to(y.dtype.element_ty), mask=mask)


# logsigmoid_fwd_kernel/kernels.py sha256=811c6e6dc1bcae717f4be67cd3a001101e25ab556ea154f0be42192a6da28dc6
def log(x): return tl.log(x.to(tl.float32))


# logsigmoid_fwd_kernel/kernels.py sha256=811c6e6dc1bcae717f4be67cd3a001101e25ab556ea154f0be42192a6da28dc6
def logsigmoid_fwd_kernel(
    x,
    y,
    temperature,
    T,
    D: tl.constexpr,
    stride_x_row,
    stride_y_row,
    B: tl.constexpr,
):
    i = tl.program_id(0)
    o_i = i * B + tl.arange(0, B)
    m_i = o_i < T
    row = o_i // D
    col = o_i % D
    x_off = row * stride_x_row + col
    y_off = row * stride_y_row + col

    b_x = tl.load(x + x_off, mask=m_i, other=0.).to(tl.float32)
    b_m = tl.minimum(0., b_x)
    b_z = 1. + exp(-tl.abs(b_x))
    b_y = (b_m - log(b_z)) / temperature
    tl.store(y + y_off, b_y.to(y.dtype.element_ty), mask=m_i)


# sigmoid_bwd_kernel/kernels.py sha256=a5f1f646d16692e7bd7da1082d8e9765ef169d5eaa5e082879736b1bb0b76444
def sigmoid_bwd_kernel(
    x, dy, dx,
    T,
    D: tl.constexpr,
    stride_x_row,
    stride_dy_row,
    stride_dx_row,
    B: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * B + tl.arange(0, B)
    mask = offs < T
    row = offs // D
    col = offs % D
    x_off = row * stride_x_row + col
    dy_off = row * stride_dy_row + col
    dx_off = row * stride_dx_row + col
    x_val = tl.load(x + x_off, mask=mask, other=0.).to(tl.float32)
    g_val = tl.load(dy + dy_off, mask=mask, other=0.).to(tl.float32)
    s = 1.0 / (1.0 + exp(-x_val))
    dx_val = g_val * s * (1.0 - s)
    tl.store(dx + dx_off, dx_val.to(dx.dtype.element_ty), mask=mask)
