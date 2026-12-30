# Real Mojo 2b6640e function bodies, parsed only. Apache-2.0; see reuse_pointwise.LICENSE.
import triton.language as tl


# silu.py sha256=b58577d95055cf93a2c75658f091cdce28d9ce6dbace1b26bacfff1708d19703
def _silu_fwd_nomask_kernel(
    x,
    y,
    stride_row,
    n_rows,
    n_cols,
    BLOCK_SIZE_N: tl.constexpr,
    BLOCK_SIZE_M: tl.constexpr,
):
    pid = tl.program_id(axis=0)
    grid_size = tl.num_programs(axis=0)

    num_row_tasks = (n_rows + BLOCK_SIZE_M - 1) // BLOCK_SIZE_M

    for row_task_id in range(pid, num_row_tasks, grid_size):
        block_start_row = row_task_id * BLOCK_SIZE_M
        rows_off = block_start_row + tl.arange(0, BLOCK_SIZE_M)

        for col_offset in range(0, n_cols, BLOCK_SIZE_N):
            cols_off = col_offset + tl.arange(0, BLOCK_SIZE_N)

            x_ptrs = x + rows_off[:, None] * stride_row + cols_off[None, :]
            y_ptrs = y + rows_off[:, None] * stride_row + cols_off[None, :]

            x_chunk = tl.load(x_ptrs)
            x_f32 = x_chunk.to(tl.float32)
            y_f32 = silu_activation(x_f32)
            y_chunk = y_f32.to(x_chunk.dtype)

            tl.store(y_ptrs, y_chunk)


# gelu.py sha256=0fc87ce16092d7dc5156326de9b8ad6221d2bfcee81582ad03fd2428de30bc02
def _gelu_fwd_2d_kernel(
    x,
    y,
    stride_row,
    n_rows,
    n_cols,
    BLOCK_SIZE_N: tl.constexpr,
    BLOCK_SIZE_M: tl.constexpr,
    COL_ALIGNED: tl.constexpr,
):
    """
    2D GELU kernel for large column counts (n_cols > FWD_2D_THRESHOLD).
    Iterates over column blocks per row block to avoid loading entire rows at once.
    """
    pid = tl.program_id(axis=0)
    grid_size = tl.num_programs(axis=0)

    num_row_tasks = (n_rows + BLOCK_SIZE_M - 1) // BLOCK_SIZE_M

    for row_task_id in range(pid, num_row_tasks, grid_size):
        block_start_row = row_task_id * BLOCK_SIZE_M
        rows_off = block_start_row + tl.arange(0, BLOCK_SIZE_M)
        rows_mask = rows_off < n_rows

        for col_offset in range(0, n_cols, BLOCK_SIZE_N):
            cols_off = col_offset + tl.arange(0, BLOCK_SIZE_N)

            x_ptrs = x + rows_off[:, None] * stride_row + cols_off[None, :]
            y_ptrs = y + rows_off[:, None] * stride_row + cols_off[None, :]

            if COL_ALIGNED:
                rows_only_mask = rows_mask[:, None]
                x_chunk = tl.load(x_ptrs, mask=rows_only_mask, other=0.0)
            else:
                cols_mask = cols_off < n_cols
                block_mask = rows_mask[:, None] & cols_mask[None, :]
                x_chunk = tl.load(x_ptrs, mask=block_mask, other=0.0)

            x_f32 = x_chunk.to(tl.float32)
            y_f32 = gelu_tanh_approx(x_f32)
            y_chunk = y_f32.to(x_chunk.dtype)

            if COL_ALIGNED:
                tl.store(y_ptrs, y_chunk, mask=rows_mask[:, None])
            else:
                cols_mask = cols_off < n_cols
                block_mask = rows_mask[:, None] & cols_mask[None, :]
                tl.store(y_ptrs, y_chunk, mask=block_mask)


# quant.py sha256=7f03a6838f3a991b6e40f1305268b36c32ce941f739db04459e6e32ca60a2a80
def scale_dynamic_quant_kernel(
    input,
    scale,
    output,
    quant_scale,
    total_tokens: tl.constexpr,
    dims: tl.constexpr,
    align_dims: tl.constexpr,
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
):
    """
    Dynamic quantization kernel for N-dim tensors, quantizing only the last dimension.

    Args:
        input: Pointer to input tensor, flattened to [total_tokens, dims]
        scale: Pointer to scale tensor with shape [dims]
        output: Pointer to output tensor (int8), flattened to [total_tokens, dims]
        quant_scale: Pointer to quantization scale tensor, flattened to [total_tokens]
        total_tokens: Total number of tokens (product of all leading dimensions)
        dims: Number of columns (last dimension size)
        align_dims: Aligned column size (power of 2)
        BLOCK_SIZE_M: Block size for M dimension (token dimension)
        BLOCK_SIZE_N: Block size for N dimension (dims)

    Memory layout: [..., dims] where ... represents any number of leading dimensions
    Scale shape: [dims] (broadcast to all tokens)
    Output shape: [..., dims] (int8)
    Quantization scale shape: [...] (one scale per token)
    """

    pid = tl.program_id(axis=0)
    grid_size = tl.num_programs(axis=0)

    num_tasks = (total_tokens + BLOCK_SIZE_M - 1) // BLOCK_SIZE_M

    for task_id in range(pid, num_tasks, grid_size):
        block_start = task_id * BLOCK_SIZE_M
        element_off = block_start + tl.arange(0, BLOCK_SIZE_M)

        element_mask = element_off < total_tokens
        max_abs_accumulator = tl.zeros((BLOCK_SIZE_M,), dtype=tl.float32)

        for col_block_offset in range(0, align_dims, BLOCK_SIZE_N):
            dims_off = col_block_offset + tl.arange(0, BLOCK_SIZE_N)
            dims_mask = dims_off < dims

            # Memory layout: [total_tokens, dims]
            input_offset = element_off[:, None] * dims + dims_off[None, :]

            input_ptr = input + input_offset
            block_mask = element_mask[:, None] & dims_mask[None, :]

            # Load instruction reordering: first load `scale` (no dependencies, can be issued early), then load `input`.
            if scale is not None:
                scale_ptr = scale + dims_off
                scale_vals = tl.load(scale_ptr, mask=dims_mask, other=1.0).to(tl.float32)

            input_vals = tl.load(input_ptr, mask=block_mask, other=0.0).to(tl.float32)

            if scale is not None:
                scaled_vals = input_vals * scale_vals
            else:
                scaled_vals = input_vals

            current_max = tl.max(tl.abs(scaled_vals), axis=1)

            max_abs_accumulator = tl.maximum(max_abs_accumulator, current_max)

        final_max_abs = max_abs_accumulator
        current_quant_scale = final_max_abs / 127.0
        current_quant_scale = tl.where(current_quant_scale < 1e-6, 1.0, current_quant_scale)

        quant_scale_ptr = quant_scale + element_off
        tl.store(quant_scale_ptr, current_quant_scale, mask=element_mask)

        for col_block_offset in range(0, align_dims, BLOCK_SIZE_N):
            dims_off = col_block_offset + tl.arange(0, BLOCK_SIZE_N)
            dims_mask = dims_off < dims

            # Calculate input and output pointer offsets
            input_offset = element_off[:, None] * dims + dims_off[None, :]

            input_ptr = input + input_offset
            output_ptr = output + input_offset

            block_mask = element_mask[:, None] & dims_mask[None, :]

            # Load instruction reordering: first load `scale` (no dependencies, can be issued early), then load `input`.
            if scale is not None:
                scale_ptr = scale + dims_off
                scale_vals = tl.load(scale_ptr, mask=dims_mask, other=1.0).to(tl.float32)

            input_vals = tl.load(input_ptr, mask=block_mask, other=0.0).to(tl.float32)

            # Apply scaling and quantization
            if scale is not None:
                scaled_vals = input_vals * scale_vals
            else:
                scaled_vals = input_vals
            quant_vals = scaled_vals / current_quant_scale[:, None]
            # Round-half-to-even (banker's rounding) to match torch.round.
            quant_vals = tl.extra.cann.libdevice.rint(quant_vals)
            quant_vals_int8 = tl.cast(quant_vals, dtype=tl.int8)

            tl.store(output_ptr, quant_vals_int8, mask=block_mask)


# rmsnorm.py sha256=af7689ece72dec4dae0089253d82ff951abc1a1324d9a14eb2465a2c6624bcb7
def _rmsnorm_infer_kernel(
    X_ptr,
    Y_ptr,
    W_ptr,
    stride_x_row,
    stride_y_row,
    n_rows,
    n_cols,
    eps,
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
):
    pid = tl.program_id(axis=0)
    grid_size = tl.num_programs(axis=0)

    num_row_tasks = (n_rows + BLOCK_SIZE_M - 1) // BLOCK_SIZE_M

    for row_task_id in range(pid, num_row_tasks, grid_size):
        block_start_row = row_task_id * BLOCK_SIZE_M

        current_row_offsets = block_start_row + tl.arange(0, BLOCK_SIZE_M)
        row_mask = current_row_offsets < n_rows

        ss_acc = tl.zeros((BLOCK_SIZE_M,), dtype=tl.float32)

        for col_offset in range(0, n_cols, BLOCK_SIZE_N):
            col_offsets = col_offset + tl.arange(0, BLOCK_SIZE_N)
            col_mask = col_offsets < n_cols

            x_ptrs = X_ptr + (current_row_offsets[:, None] * stride_x_row + col_offsets[None, :])

            x = tl.load(x_ptrs, mask=row_mask[:, None] & col_mask[None, :], other=0.0).to(tl.float32)

            ss_acc += tl.sum(x * x, axis=1)

        ss_acc = tl.where(row_mask, ss_acc, 0)

        mean_square = ss_acc / n_cols
        rrms = tl.rsqrt(mean_square + eps)

        rrms = tl.where(row_mask, rrms, 0.0)

        for col_offset in range(0, n_cols, BLOCK_SIZE_N):
            col_offsets = col_offset + tl.arange(0, BLOCK_SIZE_N)
            col_mask = col_offsets < n_cols

            x_ptrs = X_ptr + (current_row_offsets[:, None] * stride_x_row + col_offsets[None, :])
            w_ptrs = W_ptr + col_offsets
            y_ptrs = Y_ptr + (current_row_offsets[:, None] * stride_y_row + col_offsets[None, :])

            x = tl.load(x_ptrs, mask=row_mask[:, None] & col_mask[None, :], other=0.0)
            w = tl.load(w_ptrs, mask=col_mask, other=0.0)

            x_f32 = x.to(tl.float32)
            w_f32 = w.to(tl.float32)

            x_normalized = x_f32 * rrms[:, None]

            y = x_normalized * w_f32[None, :]

            tl.store(
                y_ptrs,
                y.to(Y_ptr.dtype.element_ty),
                mask=row_mask[:, None] & col_mask[None, :],
            )


# rmsnorm.py sha256=af7689ece72dec4dae0089253d82ff951abc1a1324d9a14eb2465a2c6624bcb7
def _rmsnorm_infer_kernel_single(
    X_ptr,
    Y_ptr,
    W_ptr,
    stride_x_row,
    stride_y_row,
    n_rows,
    n_cols,
    eps,
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
):
    pid = tl.program_id(axis=0)
    grid_size = tl.num_programs(axis=0)

    num_row_tasks = (n_rows + BLOCK_SIZE_M - 1) // BLOCK_SIZE_M

    col_offsets = tl.arange(0, BLOCK_SIZE_N)
    col_mask = col_offsets < n_cols

    w_ptrs = W_ptr + col_offsets
    w = tl.load(w_ptrs, mask=col_mask, other=0.0)
    w_f32 = w.to(tl.float32)


    for row_task_id in range(pid, num_row_tasks, grid_size):
        block_start_row = row_task_id * BLOCK_SIZE_M

        current_row_offsets = block_start_row + tl.arange(0, BLOCK_SIZE_M)
        row_mask = current_row_offsets < n_rows

        x_ptrs = X_ptr + (current_row_offsets[:, None] * stride_x_row + col_offsets[None, :])

        x = tl.load(x_ptrs, mask=row_mask[:, None] & col_mask[None, :], other=0.0).to(tl.float32)

        ss_acc = tl.sum(x * x, axis=1)

        ss_acc = tl.where(row_mask, ss_acc, 0)

        mean_square = ss_acc / n_cols
        rrms = tl.rsqrt(mean_square + eps)

        rrms = tl.where(row_mask, rrms, 0.0)

        y_ptrs = Y_ptr + (current_row_offsets[:, None] * stride_y_row + col_offsets[None, :])

        x_normalized = x * rrms[:, None]

        y = x_normalized * w_f32[None, :]

        tl.store(
            y_ptrs,
            y.to(Y_ptr.dtype.element_ty),
            mask=row_mask[:, None] & col_mask[None, :],
        )

# quant.py sha256=7f03a6838f3a991b6e40f1305268b36c32ce941f739db04459e6e32ca60a2a80
def dequant_kernel(
    input,
    scale,
    output,
    total_tokens: tl.constexpr,
    dims: tl.constexpr,
    align_dims: tl.constexpr,
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
    multibuffer: tl.constexpr,
):
    pid = tl.program_id(axis=0)
    grid_size = tl.num_programs(axis=0)

    num_tasks = (total_tokens + BLOCK_SIZE_M - 1) // BLOCK_SIZE_M

    for task_id in range(pid, num_tasks, grid_size):
        block_start = task_id * BLOCK_SIZE_M
        element_off = block_start + tl.arange(0, BLOCK_SIZE_M)
        element_mask = element_off < total_tokens

        for col_block_offset in range(0, align_dims, BLOCK_SIZE_N):
            dims_off = col_block_offset + tl.arange(0, BLOCK_SIZE_N)
            dims_mask = dims_off < dims

            input_offset = element_off[:, None] * dims + dims_off[None, :]
            block_mask = element_mask[:, None] & dims_mask[None, :]

            scale_vals = tl.load(scale + dims_off, mask=dims_mask, other=1.0).to(tl.float32)
            input_vals = tl.load(input + input_offset, mask=block_mask, other=0).to(tl.float32)
            output_vals = input_vals * scale_vals[None, :]

            tl.store(output + input_offset, output_vals, mask=block_mask)

# quant.py sha256=7f03a6838f3a991b6e40f1305268b36c32ce941f739db04459e6e32ca60a2a80
def static_quant_kernel(
    input,
    scale,
    output,
    total_tokens: tl.constexpr,
    dims: tl.constexpr,
    align_dims: tl.constexpr,
    q_min: tl.constexpr,
    q_max: tl.constexpr,
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
):
    pid = tl.program_id(axis=0)
    grid_size = tl.num_programs(axis=0)

    num_tasks = (total_tokens + BLOCK_SIZE_M - 1) // BLOCK_SIZE_M

    for task_id in range(pid, num_tasks, grid_size):
        block_start = task_id * BLOCK_SIZE_M
        element_off = block_start + tl.arange(0, BLOCK_SIZE_M)
        element_mask = element_off < total_tokens

        for col_block_offset in range(0, align_dims, BLOCK_SIZE_N):
            dims_off = col_block_offset + tl.arange(0, BLOCK_SIZE_N)
            dims_mask = dims_off < dims

            input_offset = element_off[:, None] * dims + dims_off[None, :]
            input_ptr = input + input_offset
            output_ptr = output + input_offset

            block_mask = element_mask[:, None] & dims_mask[None, :]

            input_vals = tl.load(input_ptr, mask=block_mask, other=0.0).to(tl.float32)
            scale_ptr = scale + dims_off
            scale_vals = tl.load(scale_ptr, mask=dims_mask, other=1.0).to(tl.float32)

            val = input_vals / scale_vals[None, :]
            val = tl.where(val < 0, val - 0.5, val + 0.5)
            val = tl.maximum(tl.minimum(val, float(q_max)), float(q_min))
            result = val.to(tl.int8)

            tl.store(output_ptr, result, mask=block_mask)
