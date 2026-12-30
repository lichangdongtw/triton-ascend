# DSL fixture only: parsed as AST, never imported or executed.
# Mojo 2b6640e8981624553899bb1bb0adaac0b62743ba, hw/950-perf.
# Extracted functions: Apache-2.0, see reuse_pointwise.LICENSE.
import triton.language as tl

# silu.py sha256=b58577d95055cf93a2c75658f091cdce28d9ce6dbace1b26bacfff1708d19703

def silu_activation(x):
    """SiLU activation function: x / (1 + exp(-x))

    Uses tl.fdiv + tl.exp instead of x * tl.sigmoid(x) for better NPU performance.
    Reference: docs_for_triton_agent/19-fused-swiglu-migration.md fast_silu pattern.
    """
    return tl.fdiv(x, 1.0 + tl.exp(-x))


def _silu_fwd_flatten_kernel(
        x,
        y,
        n_elements,
        BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(axis=0)
    grid_size = tl.num_programs(axis=0)

    num_blocks = (n_elements + BLOCK_SIZE - 1) // BLOCK_SIZE
    blocks_per_core = (num_blocks + grid_size - 1) // grid_size
    block_start = pid * blocks_per_core
    block_end = min(block_start + blocks_per_core, num_blocks)

    for block_id in range(block_start, block_end):
        offsets = block_id * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        mask = offsets < n_elements
        x_chunk = tl.load(x + offsets, mask=mask, other=0.0)
        x_fp32 = x_chunk.to(tl.float32)
        y_fp32 = silu_activation(x_fp32)
        y_chunk = y_fp32.to(x_chunk.dtype)
        tl.store(y + offsets, y_chunk, mask=mask)

# gelu.py sha256=0fc87ce16092d7dc5156326de9b8ad6221d2bfcee81582ad03fd2428de30bc02

def gelu_tanh_approx(x):
    """GELU activation using sigmoid (exp) approximation."""
    c = 1.5957691216057308   # 2 * sqrt(2/pi)
    k = 0.07135481627260025  # c * 0.044715
    x_sq = x * x
    inner = x * (c + k * x_sq)
    return x / (1 + tl.math.exp(-inner))


def _gelu_fwd_kernel(
    x,
    y,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    """
    1D flattened GELU kernel.
    """
    pid = tl.program_id(axis=0)
    grid_size = tl.num_programs(axis=0)

    num_blocks = tl.cdiv(n_elements, BLOCK_SIZE)

    for block_id in range(pid, num_blocks, grid_size):
        offsets = block_id * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        mask = offsets < n_elements
        x_chunk = tl.load(x + offsets, mask=mask, other=0.0)
        x_f32 = x_chunk.to(tl.float32)
        y_f32 = gelu_tanh_approx(x_f32)
        y_chunk = y_f32.to(x_chunk.dtype)
        tl.store(y + offsets, y_chunk, mask=mask)
