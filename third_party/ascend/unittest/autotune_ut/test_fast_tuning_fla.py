import ast
from pathlib import Path
from types import SimpleNamespace

import torch
import pytest
import triton
import triton.language as tl
from triton import Config
from triton.backends.ascend.runtime.fast_tuning import describe_call, match
from triton.backends.ascend.runtime.fast_tuning.runtime import analyze_tuner, validate_candidates
from triton.backends.ascend.runtime.fast_tuning.store import descriptor_from_dict, fingerprint, plain

DSL = (Path(__file__).parent / "fixtures/reuse_fla.py").read_text()


def describe(name, *, padded=False):
    x = torch.empty((7, 257 + (13 if padded else 0)), dtype=torch.float32)[:, :257]
    y = torch.empty((7, 257), dtype=torch.float32)
    bound = dict(x=x, y=y, T=x.numel(), D=257, stride_x_row=x.stride(0), stride_y_row=y.stride(0))
    if name.startswith("log"):
        bound["temperature"] = 0.5
    result = describe_call(ast.parse(DSL), name, bound, [Config({"B": b}) for b in (512, 1024, 2048)], environment=("test",))
    return result, bound


def test_fla_direct_program_block_and_contiguous_unflattening():
    source, _ = describe("sigmoid_fwd_kernel")
    target, _ = describe("logsigmoid_fwd_kernel")
    assert source.descriptor is not None, source.diagnostics
    assert target.descriptor is not None, target.diagnostics
    assert source.descriptor.domain == (1799,)
    assert source.descriptor.accesses[0].tensor_spec.shape == (7, 257)
    assert source.features.domain_rank == 1  # Logical domain, not tensor ndim.
    result = match(source.descriptor, target.descriptor)
    assert result.parameter_map == (("B", "B"),)


def test_direct_launch_grid_must_cover_the_domain_for_transferred_values():
    source, bound = describe("sigmoid_fwd_kernel")
    assert source.descriptor is not None
    bound["grid"] = (2,)
    configs = [Config({"B": b}) for b in (256, 512, 1024, 2048)]
    assert [c.kwargs["B"] for c in validate_candidates(source.descriptor, configs, bound)] == [1024, 2048]
    bound["grid"] = lambda meta: ((meta["T"] + meta["B"] - 1) // meta["B"],)
    assert len(validate_candidates(source.descriptor, configs, bound)) == 4


def test_padding_is_not_mistaken_for_contiguous_linear_access():
    source, _ = describe("sigmoid_fwd_kernel", padded=True)
    target, _ = describe("logsigmoid_fwd_kernel", padded=True)
    dense, _ = describe("logsigmoid_fwd_kernel")
    assert source.descriptor is not None and target.descriptor is not None
    accesses = {a.tensor: a for a in source.descriptor.accesses}
    assert accesses["x"].coordinate_map == "unflatten_2d" and accesses["x"].element_steps == ()
    assert accesses["y"].coordinate_map is None and accesses["y"].element_steps == (1,)
    assert match(source.descriptor, target.descriptor).parameter_map == (("B", "B"),)
    assert not match(source.descriptor, dense.descriptor).matched
    for desc in (source.descriptor, dense.descriptor):
        saved = plain(desc)
        assert descriptor_from_dict(saved) == desc
        assert fingerprint(desc) == fingerprint(saved)
    assert all("coordinate_map" not in a for a in plain(dense.descriptor)["accesses"])


SCALE = """
def scale_values(src, dst, size, width: tl.constexpr, src_pitch, dst_pitch, TILE: tl.constexpr):
    pos = tl.program_id(0) * TILE + tl.arange(0, TILE)
    r = pos // width
    c = pos % width
    value = tl.load(src + c + src_pitch * r, mask=pos < size, other=0.)
    tl.store(dst + (dst_pitch * r + c), value * 2., mask=pos < size)
"""


def scale_call(rows, cols, read_pad, write_pad, *, text=SCALE, **changes):
    src = torch.empty(rows, cols + read_pad)[:, :cols]
    dst = torch.empty(rows, cols + write_pad)[:, :cols]
    bound = dict(src=src, dst=dst, size=rows * cols, width=cols, src_pitch=src.stride(0), dst_pitch=dst.stride(0))
    bound.update(changes)
    return describe_call(ast.parse(text), "scale_values", bound, [Config({"TILE": 64}), Config({"TILE": 128})],
                         environment=("test",))


@pytest.mark.parametrize("rows,cols,read_pad,write_pad", [(5, 129, 7, 13), (9, 31, 1, 5), (7, 257, 0, 0)])
def test_row_major_mapping_is_independent_of_operator_names_and_expression_order(rows, cols, read_pad, write_pad):
    result = scale_call(rows, cols, read_pad, write_pad)
    inline = SCALE.replace("c + src_pitch * r", "((pos // width) * src_pitch + pos % width)")
    other = scale_call(rows, cols, read_pad, write_pad, text=inline)
    assert result.descriptor is not None, result.diagnostics
    assert result.descriptor == other.descriptor
    assert result.descriptor.domain == (rows * cols,)
    assert all(a.coordinate_map == ("unflatten_2d" if read_pad else None) for a in result.descriptor.accesses)
    different = scale_call(rows, cols, read_pad + 1, write_pad)
    assert different.descriptor and not match(result.descriptor, different.descriptor).matched


def test_row_major_parameter_can_transfer_to_a_different_operator_and_parameter_name():
    source, _ = describe("sigmoid_fwd_kernel", padded=True)
    target = scale_call(7, 257, 13, 0)
    assert match(source.descriptor, target.descriptor).parameter_map == (("B", "TILE"),)


@pytest.mark.parametrize("changes", [
    {"src_pitch": 31}, {"width": 32}, {"size": 278}, {"text": SCALE.replace("src + c + src_pitch * r", "src + pos")},
    {"text": SCALE.replace("src + c + src_pitch * r", "src + c + src_pitch * r + 1")},
    {"text": SCALE.replace("c = pos % width", "c = pos % (width + 1)")},
    {"text": SCALE.replace("pos < size", "(r * src_pitch + c) < size")},
    {"src": torch.empty(9, 64)[:, :62:2]},
])
def test_row_major_proof_requires_matching_view_coordinate_and_logical_mask(changes):
    assert scale_call(9, 31, 1, 5, **changes).descriptor is None


def test_nested_jit_helpers_use_the_callers_bindings():
    @triton.jit
    def exp_leaf(value):
        return tl.exp(value.to(tl.float32))

    @triton.jit
    def log_leaf(value):
        return tl.log(value.to(tl.float32))

    def wrapper(operation):
        @triton.jit
        def apply(value):
            return operation(value)
        return apply

    def kernel(first, second):
        @triton.jit
        def entry(x, y, N: tl.constexpr, B: tl.constexpr):
            offsets = tl.program_id(0) * B + tl.arange(0, B)
            value = tl.load(x + offsets, mask=offsets < N, other=0.)
            tl.store(y + offsets, first(value) + second(value), mask=offsets < N)
        return entry

    def analyze(jit):
        bound = dict(x=torch.empty(511), y=torch.empty(511), N=511)
        return analyze_tuner(SimpleNamespace(fn=jit, base_fn=jit.fn), bound, [Config({"B": 128})], ("cpu",))

    shared = wrapper(exp_leaf)
    result = analyze(kernel(shared, shared))
    assert result.descriptor is not None, result.diagnostics
    assert result.descriptor.operations == {"exp", "add"}
    conflict = analyze(kernel(shared, wrapper(log_leaf)))
    assert conflict.descriptor is None
    assert conflict.diagnostics == ("ambiguous_helper_binding:operation",)


@pytest.mark.parametrize("mode, predicate, conditional, expected", [
    ("scale", 'mode == "scale" or mode == "double"', False, "value * 2."),
    ("shift", '"double" != mode and mode == "shift"', False, "value * 2."),
    (None, 'mode == "scale"', False, "value + 2."),
    ("", 'not ("" != mode)', True, "value * 2."),
    ("other", '"scale" == mode', True, "value + 2."),
])
def test_immutable_string_constexpr_selects_the_active_arithmetic(mode, predicate, conditional, expected):
    text = SCALE.replace("TILE: tl.constexpr):", "TILE: tl.constexpr, mode: tl.constexpr):")
    if conditional:
        text = text.replace("value * 2.", f"(value * 2. if {predicate} else value + 2.)")
    else:
        original_store = next(line for line in text.splitlines() if line.startswith("    tl.store"))
        alternate_store = original_store.replace("value * 2.", "value + 2.")
        text = text.replace(original_store, f"    if {predicate}:\n    {original_store}\n    else:\n    {alternate_store}")
    got = scale_call(5, 17, 0, 0, text=text, mode=mode)
    reference = scale_call(5, 17, 0, 0, text=SCALE.replace("value * 2.", expected))
    assert reference.descriptor is not None
    assert got.descriptor is not None, got.diagnostics
    assert got.descriptor.operations == reference.descriptor.operations
    assert got.descriptor.accesses == reference.descriptor.accesses
    assert got.descriptor.parameters == reference.descriptor.parameters


@pytest.mark.parametrize("declaration, body, mode", [
    ("mode", 'value if mode == "keep" else value + 2.', "keep"),
    ("mode: tl.constexpr", 'value if mode < "keep" else value + 2.', "keep"),
    ("mode: tl.constexpr", 'value if mode.lower() == "keep" else value + 2.', "keep"),
    ("mode: tl.constexpr", "value * mode", "keep"),
    ("mode: tl.constexpr", 'value if mode == "keep" else value + 2.', object()),
])
def test_unsupported_string_uses_fall_back(declaration, body, mode):
    text = SCALE.replace("TILE: tl.constexpr):", f"TILE: tl.constexpr, {declaration}):")
    got = scale_call(5, 17, 0, 0, text=text.replace("value * 2.", body), mode=mode)
    assert got.descriptor is None and got.diagnostics


def test_string_constexpr_reassignment_invalidates_the_original_value():
    text = SCALE.replace("TILE: tl.constexpr):", "TILE: tl.constexpr, mode: tl.constexpr):")
    text = text.replace("    tl.store", '    mode = "other"\n    tl.store')
    text = text.replace("value * 2.", '(value * 2. if mode == "keep" else value)')
    assert scale_call(5, 17, 0, 0, text=text, mode="keep").descriptor is None
