import ast
from pathlib import Path

import pytest
import torch
from triton import Config
from triton.backends.ascend.runtime.fast_tuning import describe_call, match, MatchPolicy
from triton.backends.ascend.runtime.fast_tuning.runtime import validate_candidates


HERE = Path(__file__).parent / "fixtures"
DSL = (HERE / "reuse_pointwise.py").read_text() + "\n" + (HERE / "reuse_rows.py").read_text()
ENV = ("950PR", "56", "test")


def make(kind, m=64, n=32768, *, scale=True, text=DSL):
    x = torch.empty((m, n), dtype=torch.bfloat16)
    y = torch.empty_like(x)
    w = torch.empty(n, dtype=torch.bfloat16)
    if kind in {"silu", "gelu"}:
        name = "_silu_fwd_nomask_kernel" if kind == "silu" else "_gelu_fwd_2d_kernel"
        bound = dict(x=x, y=y, stride_row=n, n_rows=m, n_cols=n, BLOCK_SIZE_N=2048 if kind == "silu" else 1024)
        if kind == "gelu":
            bound["COL_ALIGNED"] = True
        configs = [Config({"BLOCK_SIZE_M": 1}), Config({"BLOCK_SIZE_M": 8})]
    elif kind in {"sq", "deq", "dq"}:
        name = {"sq": "static_quant_kernel", "deq": "dequant_kernel", "dq": "scale_dynamic_quant_kernel"}[kind]
        if kind == "deq":
            x = torch.empty((m, n), dtype=torch.int8)
        else:
            y = torch.empty((m, n), dtype=torch.int8)
        bound = dict(input=x, output=y, scale=torch.empty(n, dtype=torch.float32) if scale else None,
                     total_tokens=m, dims=n, align_dims=((n + 255) // 256) * 256)
        configs = [Config({"BLOCK_SIZE_M": 8, "multibuffer": v}) for v in (False, True)]
        if kind == "sq":
            bound.update(q_min=-128, q_max=127, BLOCK_SIZE_N=256)
        elif kind == "deq":
            bound["BLOCK_SIZE_N"] = 256
        else:
            bound["quant_scale"] = torch.empty(m, dtype=torch.float32)
            configs = [Config({"BLOCK_SIZE_M": 2, "BLOCK_SIZE_N": bn, "multibuffer": False}) for bn in (4096, 8192)]
    else:
        name = "_rmsnorm_infer_kernel" if kind == "rms" else "_rmsnorm_infer_kernel_single"
        bound = dict(X_ptr=x, Y_ptr=y, W_ptr=w, stride_x_row=n, stride_y_row=n, n_rows=m, n_cols=n, eps=1e-6)
        if kind == "rms":
            bound["BLOCK_SIZE_M"] = 1
            configs = [Config({"BLOCK_SIZE_N": bn}) for bn in (2048, 4096, 8192)]
        else:
            bound["BLOCK_SIZE_N"] = 2 ** (n - 1).bit_length()
            configs = [Config({"BLOCK_SIZE_M": bm}) for bm in (1, 2, 4)]
    result = describe_call(ast.parse(text), name, bound, configs, environment=ENV)
    return result, bound, configs


def ok(kind, **kwargs):
    result, bound, configs = make(kind, **kwargs)
    assert result.descriptor is not None, (kind, result.diagnostics)
    return result.descriptor, bound, configs


def test_real_two_dimensional_activations():
    source, _, _ = ok("silu")
    target, _, _ = ok("gelu")
    result = match(source, target)
    assert result.parameter_map == (("BLOCK_SIZE_M", "BLOCK_SIZE_M"),)
    assert result.axis_map == ((0, 0), (1, 1))
    assert result.scores == (1, 1, 1, 1, 0, 1)
    assert source.features.domain_rank == 2
    assert source.features.dependency == "pointwise"


@pytest.mark.parametrize("m,n", [(64, 4096), (65, 4097), (128, 8192)])
def test_quant_dequant_dtype_relaxation(m, n):
    source, _, _ = ok("sq", m=m, n=n)
    target, _, _ = ok("deq", m=m, n=n)
    assert not match(source, target).matched
    result = match(source, target, MatchPolicy.DTYPE_RELAXED)
    assert result.parameter_map == (("BLOCK_SIZE_M", "BLOCK_SIZE_M"),)
    assert target.compute_dtype == source.compute_dtype == "float32"


@pytest.mark.parametrize("scale", [True, False])
def test_complete_reduction_and_partial_parameter_transfer(scale):
    source, _, _ = ok("dq", scale=scale)
    target, _, _ = ok("rms")
    assert source.features.dependency == target.features.dependency == "reduction"
    assert source.reduction_ops == frozenset({"max"})
    assert target.reduction_ops == frozenset({"sum"})
    assert source.reduction_results == target.reduction_results == (((64,), 1),)
    assert not match(source, target).matched
    result = match(source, target, MatchPolicy.DTYPE_RELAXED)
    assert result.parameter_map == (("BLOCK_SIZE_N", "BLOCK_SIZE_N"),)


def test_single_pass_reduction_and_fixed_axis():
    desc, _, _ = ok("rms_single", m=32, n=1024)
    assert desc.reduction_results == (((32,), 1),)
    assert {p.name for p in desc.parameters if p.state == "tunable"} == {"BLOCK_SIZE_M"}
    assert ("BLOCK_SIZE_N", "covers", 1024) in desc.constraints


def test_unmasked_targets_require_divisibility_before_execution():
    desc, bound, _ = ok("silu")
    configs = [Config({"BLOCK_SIZE_M": n}) for n in (1, 8, 20, 128)]
    valid = validate_candidates(desc, configs, bound)
    assert [c.kwargs["BLOCK_SIZE_M"] for c in valid] == [1, 8]


def test_unknown_branch_does_not_become_an_active_path():
    result, bound, configs = make("gelu")
    del bound["COL_ALIGNED"]
    assert describe_call(ast.parse(DSL), "_gelu_fwd_2d_kernel", bound, configs, environment=ENV).descriptor is None


def test_accumulator_reset_is_not_mistaken_for_full_reduction():
    text = DSL.replace("ss_acc += tl.sum(x * x, axis=1)", "ss_acc = tl.sum(x * x, axis=1)")
    assert make("rms", text=text)[0].descriptor is None


def test_nonadditive_recurrence_is_not_mistaken_for_reduction():
    text = DSL.replace("ss_acc += tl.sum(x * x, axis=1)", "ss_acc = ss_acc * tl.sum(x * x, axis=1)")
    assert make("rms", text=text)[0].descriptor is None


def test_mask_domain_mismatch_does_not_produce_bounds_proof():
    text = DSL.replace("dims_mask = dims_off < dims", "dims_mask = dims_off < (dims + 1)")
    assert make("sq", text=text)[0].descriptor is None


ROW_BLOCK_DSL = """
def entry(x, y, T, D: tl.constexpr, BR: tl.constexpr, BC: tl.constexpr, FLAG: tl.constexpr):
    row = tl.program_id(0) * BR
    x_ptr = tl.make_block_ptr(x, (T, D), (D, 1), (row, 0), (BR, BC), (1, 0))
    y_ptr = tl.make_block_ptr(base=y, shape=(T, D), strides=(D, 1), offsets=(row, 0),
                              block_shape=(BR, BC), order=(1, 0))
    v = tl.load(pointer=x_ptr, boundary_check=(0, 1)).to(tl.float32)
    a = tl.sum(v, axis=1)
    result = v * a[:, None] if FLAG else unsupported(v)
    tl.store(pointer=y_ptr, value=result.to(y_ptr.dtype.element_ty), boundary_check=(0, 1))
"""


def row_block(text=ROW_BLOCK_DSL, *, flag=True, fixed_col=True):
    x = torch.empty((65, 257), dtype=torch.float32)
    bound = dict(x=x, y=torch.empty_like(x), T=65, D=257, FLAG=flag,
                 grid=lambda meta: ((meta["T"] + meta["BR"] - 1) // meta["BR"],))
    sizes = {"BR": 16}
    if fixed_col:
        bound["BC"] = 512
    else:
        sizes["BC"] = 512
    configs = [Config(sizes)]
    return describe_call(ast.parse(text), "entry", bound, configs, environment=ENV), bound, configs


def test_row_block_pointer_uses_actual_bounds_grid_and_complete_reduction():
    res, bound, configs = row_block()
    desc = res.descriptor
    assert desc is not None, res.diagnostics
    assert desc.domain == (65, 257) and desc.reduction_results == (((65,), 1),)
    assert {(a.direction, a.tensor, a.element_steps) for a in desc.accesses} == {
        ("read", "x", (257, 1)), ("write", "y", (257, 1))}
    assert [(p.name, p.state) for p in desc.parameters] == [("BC", "fixed"), ("BR", "tunable")]
    assert validate_candidates(desc, configs, bound) == configs
    for invalid_grid in ((4,), (6,), (5, 2), (), None):
        assert validate_candidates(desc, configs, dict(bound, grid=invalid_grid)) == []
    unguarded, _, _ = row_block(ROW_BLOCK_DSL.replace("boundary_check=(0, 1)", "boundary_check=(1,)"))
    assert ("BR", "divides", 65) in unguarded.descriptor.constraints
    assert validate_candidates(unguarded.descriptor, configs, bound) == []
    change_col, cb, cc = row_block(fixed_col=False)
    assert validate_candidates(change_col.descriptor, cc, cb) == []


@pytest.mark.parametrize("old,new", [
    ("(row, 0)", "(row + 1, 0)"),
    ("(D, 1)", "(1, T)"),
    ("(T, D)", "(T, D + 1)"),
    ("(1, 0)", "(0, 1)"),
    ("boundary_check=(0, 1)", "boundary_check=(0, 2)"),
    ("tl.make_block_ptr(x,", "tl.make_block_ptr(x + D,"),
    ("pointer=x_ptr", "pointer=tl.advance(x_ptr, (0, 1))"),
    ("    a = tl.sum", "    row = 0\n    a = tl.sum"),
    ("FLAG: tl.constexpr", "FLAG"),
    ("if FLAG else", "if tl.load(x) else"),
])
def test_unproven_block_coordinates_and_runtime_branches_fall_back(old, new):
    res, _, _ = row_block(ROW_BLOCK_DSL.replace(old, new))
    assert res.descriptor is None


def test_only_reachable_conditional_arms_participate_in_analysis():
    nested = ROW_BLOCK_DSL.replace("else unsupported(v)", "else (unsupported(v) if tl.load(x) else v)")
    assert row_block(nested)[0].descriptor is not None
    assert row_block(nested, flag=False)[0].descriptor is None
