"""CPU regressions for the first automatic cross-kernel reuse components."""
import ast
from dataclasses import replace
from pathlib import Path
import re

import pytest
import torch
from triton import Config
from triton.backends.ascend.runtime.fast_tuning import (
    CoarseFeatures, TensorSpec, describe_pointwise, describe_call, MatchPolicy, match, project_config,
    expand_candidates, coarse_priority,
)


DSL = (Path(__file__).parent / "fixtures" / "reuse_pointwise.py").read_text()
SILU = "_silu_fwd_flatten_kernel"
GELU = "_gelu_fwd_kernel"
ENV = ("Ascend950PR", "56-vector-cores", "9e6fdfc", "fixed-test-toolchain")


def describe(entry=SILU, *, text=DSL, n=16384, dtype="bfloat16", scalars=None, tensors=None,
             parameter="BLOCK_SIZE", environment=ENV):
    scalars = {"n_elements": n} if scalars is None else scalars
    tensors = {"x": TensorSpec((n,), dtype, (1,)), "y": TensorSpec((n,), dtype, (1,))} if tensors is None else tensors
    return describe_pointwise(ast.parse(text), entry, scalars=scalars, tensors=tensors,
                              tunable=[parameter], environment=environment)


def successful(entry=SILU, **kwargs):
    result = describe(entry, **kwargs)
    assert result.descriptor is not None, result.diagnostics
    return result.descriptor


def test_real_silu_and_gelu_independent_descriptions():
    source, target = successful(), successful(GELU)
    assert source.domain == target.domain == (16384,)
    assert source.features == target.features == CoarseFeatures("pointwise", "regular", 1)
    assert source.compute_dtype == target.compute_dtype == "float32"
    assert [(a.direction, a.tensor, a.screening) for a in source.accesses] == [("read", "x", True), ("write", "y", True)]
    result = match(source, target)
    assert result.matched
    assert result.axis_map == ((0, 0),)
    assert result.parameter_map == (("BLOCK_SIZE", "BLOCK_SIZE"),)
    assert result.scores == (1, 1, 1, 1, 0, 1)
    assert result.score == 2.5


def test_names_do_not_establish_parameter_correspondence():
    source_text = re.sub(r"\bBLOCK_SIZE\b", "TILE_A", DSL).replace(SILU, "unrelated_source")
    target_text = re.sub(r"\bBLOCK_SIZE\b", "CHUNK_B", DSL).replace(GELU, "unrelated_target")
    source = successful("unrelated_source", text=source_text, parameter="TILE_A")
    target = successful("unrelated_target", text=target_text, parameter="CHUNK_B")
    result = match(source, target)
    assert result.parameter_map == (("TILE_A", "CHUNK_B"),)
    assert project_config({"TILE_A": 8192, "num_stages": 3}, result) == {"CHUNK_B": 8192}
    assert project_config({"TILE_A": 0}, result) is None
    assert project_config({}, result) is None


def test_where_tracks_predicate_reads_and_data_dtype():
    text = DSL.replace(f"{SILU}(\n", f"{SILU}(\n        predicate,\n")
    text = text.replace("y_fp32 = silu_activation(x_fp32)",
                        "p = tl.load(predicate + offsets, mask=mask, other=0.0)\n"
                        "        y_fp32 = tl.where(p >= 0, x_fp32, 0.01 * x_fp32)")
    tensors = {name: TensorSpec((16384,), "float32", (1,)) for name in ("x", "predicate", "y")}
    descriptor = successful(text=text, tensors=tensors)
    assert descriptor.compute_dtype == "float32"
    assert descriptor.operations == {"gte", "where", "mul"}
    assert {a.tensor for a in descriptor.accesses if a.screening} == set(tensors)
    for condition in ("p >= BLOCK_SIZE", "0 < p < 1", "p is x_fp32", "p"):
        assert describe(text=text.replace("p >= 0", condition), tensors=tensors).descriptor is None


def test_dtype_relaxation_changes_comparison_only():
    source, target = successful(), successful(GELU, dtype="float16")
    assert match(source, target).reason == "tensor_attributes"
    assert match(source, target, MatchPolicy.DTYPE_RELAXED).matched
    assert source.accesses[0].tensor_spec.dtype == "bfloat16"
    assert target.accesses[0].tensor_spec.dtype == "float16"
    assert match(source, target, MatchPolicy.DTYPE_RELAXED).scores[-1] == 1


def test_shape_and_environment_remain_exact():
    source = successful()
    assert match(source, successful(GELU, n=8192)).reason == "logical_domain"
    assert match(source, successful(GELU, environment=("other",))).reason == "environment"
    assert match(source, successful(GELU, environment=())).reason == "environment"
    with pytest.raises(ValueError):
        match(source, source, "typo")


@pytest.mark.parametrize("dtype,stride", [(None, (1,)), ("unknown", (1,)), ("bfloat16", (2,))])
def test_unknown_dtype_or_noncontiguous_layout_is_not_supported(dtype, stride):
    tensors = {"x": TensorSpec((16384,), dtype, stride), "y": TensorSpec((16384,), "bfloat16", (1,))}
    assert describe(tensors=tensors).descriptor is None


@pytest.mark.parametrize("old,new", [
    ("tl.exp(-x)", "tl.sum(x, axis=0)"),
    ("silu_activation(x_fp32)", "missing_helper(x_fp32)"),
    ("silu_activation(x_fp32)", "silu_activation(x_fp32) * BLOCK_SIZE"),
    ("tl.load(x + offsets,", "tl.load(x + offsets + 1,"),
    ("mask=mask", "mask=None"),
    ("range(block_start, block_end)", "range(block_start, block_end + 1)"),
    ("x_fp32 = x_chunk.to(tl.float32)", "x_fp32 = unknown_conversion(x_chunk)"),
    ("tl.exp(-x)", "tl.unknown_namespace.exp(-x)"),
])
def test_unsupported_relationships_are_not_guessed(old, new):
    result = describe(text=DSL.replace(old, new))
    assert result.descriptor is None
    assert result.diagnostics
    assert result.features.dependency is None


def test_unknown_branch_and_second_loop_are_not_flattened_away():
    for insertion in ("if CONDITION:\n            pass", "for extra in range(3):\n            pass"):
        text = DSL.replace("x_chunk = tl.load(x + offsets, mask=mask, other=0.0)",
                           insertion + "\n        x_chunk = tl.load(x + offsets, mask=mask, other=0.0)")
        assert describe(text=text).descriptor is None


def test_fixed_and_unknown_lengths_do_not_become_tunable_facts():
    assert describe(scalars={"n_elements": 16384, "BLOCK_SIZE": 4096}).descriptor is None
    assert describe(scalars={}).descriptor is None


def test_source_ast_is_not_mutated_and_description_is_partner_independent():
    tree = ast.parse(DSL)
    before = ast.dump(tree, include_attributes=True)
    source = describe_pointwise(tree, SILU, scalars={"n_elements": 16384},
                                tensors={"x": TensorSpec((16384,), "bfloat16", (1,)),
                                         "y": TensorSpec((16384,), "bfloat16", (1,))},
                                tunable=["BLOCK_SIZE"], environment=ENV).descriptor
    assert source is not None
    match(source, successful(GELU))
    match(source, successful(GELU, dtype="float16"), MatchPolicy.DTYPE_RELAXED)
    assert source == successful()
    assert ast.dump(tree, include_attributes=True) == before


def test_ambiguous_or_unknown_parameter_competitors_do_not_create_unique_match():
    source, target = successful(), successful(GELU)
    extra = replace(target.parameters[0], name="OTHER_BLOCK")
    assert not match(source, replace(target, parameters=target.parameters + (extra,))).matched
    unknown = replace(extra, complete=False)
    assert not match(source, replace(target, parameters=target.parameters + (unknown,))).matched
    action = replace(next(iter(source.parameters[0].actions)), relation="scaled")
    parameter = replace(source.parameters[0], actions=frozenset({action}))
    assert not match(replace(source, parameters=(parameter,)), target).matched


def test_auxiliary_load_counts_for_score_but_not_kernel_attribute_filter():
    text = DSL.replace("x_chunk = tl.load(x + offsets, mask=mask, other=0.0)",
                       "unused = tl.load(z + offsets, mask=mask, other=0.0)\n        x_chunk = tl.load(x + offsets, mask=mask, other=0.0)")
    text = text.replace("    x,\n    y,", "    x,\n    z,\n    y,")
    tensors = {"x": TensorSpec((16384,), "bfloat16", (1,)), "y": TensorSpec((16384,), "bfloat16", (1,)),
               "z": TensorSpec((16384,), "float16", (1,))}
    target = successful(GELU, text=text, tensors=tensors)
    assert any(a.tensor == "z" and not a.screening for a in target.accesses)
    result = match(successful(), target)
    assert result.matched
    assert result.scores[:2] == (1, 0)


def test_target_completion_preserves_remaining_joint_combinations_and_list_out_values():
    hook = lambda args: None
    templates = [Config({"BLOCK_SIZE": b, "multibuffer": mb, "OTHER": other}, num_stages=stages, pre_hook=hook)
                 for b in (2048, 4096) for mb, other, stages in ((False, 3, 1), (True, 7, 2))]
    original = [dict(c.kwargs) for c in templates]
    recommendations = [{"BLOCK_SIZE": 1024}, {"BLOCK_SIZE": 8192}]
    configs = expand_candidates(recommendations, templates)
    assert len(configs) == 4  # K=2 before remaining-space expansion.
    assert {c.kwargs["BLOCK_SIZE"] for c in configs} == {1024, 8192}
    assert {(c.kwargs["multibuffer"], c.kwargs["OTHER"], c.num_stages) for c in configs} == {(False, 3, 1), (True, 7, 2)}
    assert all(c.pre_hook is hook for c in configs)
    assert [c.kwargs for c in templates] == original
    assert expand_candidates(recommendations, templates, fixed={"BLOCK_SIZE": 1024}) == []
    assert expand_candidates([{}], templates) == []


def test_completion_keeps_distinct_target_hooks():
    hook1, hook2 = lambda args: None, lambda args: None
    templates = [Config({"BLOCK_SIZE": 2048}, pre_hook=hook1), Config({"BLOCK_SIZE": 2048}, pre_hook=hook2)]
    configs = expand_candidates([{"BLOCK_SIZE": 4096}], templates)
    assert len(configs) == 2
    assert {c.pre_hook for c in configs} == {hook1, hook2}


def test_bound_call_uses_actual_tensor_metadata_and_config_names():
    # Metadata reads only: these are CPU tensors; no kernel is compiled or run.
    x, y = torch.empty(16384, dtype=torch.bfloat16), torch.empty(16384, dtype=torch.bfloat16)
    configs = [Config({"BLOCK_SIZE": 4096})]
    result = describe_call(ast.parse(DSL), SILU, {"x": x, "y": y, "n_elements": x.numel()},
                           configs, environment=ENV)
    assert result.descriptor == successful()
    assert configs[0].kwargs == {"BLOCK_SIZE": 4096}
    fixed = describe_call(ast.parse(DSL), SILU, {"x": x, "y": y, "n_elements": x.numel(), "BLOCK_SIZE": 4096},
                          configs, environment=ENV)
    assert fixed.descriptor is None


def test_coarse_labels_prioritize_but_do_not_prove_nontransferability():
    source, target = successful(), successful(GELU)
    unknown = replace(source, features=CoarseFeatures(None, "regular", 1))
    other = replace(source, features=CoarseFeatures("reduction", "regular", 1))
    assert coarse_priority(source, target) == 0
    assert coarse_priority(unknown, target) == 1
    assert coarse_priority(other, target) == 2
    # Labels alone do not bypass or impose a gate on the detailed fact checks.
    assert match(other, target).matched


def test_parameter_reassignment_must_not_use_stale_bound_values():
    text = DSL.replace("    pid = tl.program_id(axis=0)", "    n_elements = 32\n    pid = tl.program_id(axis=0)")
    assert describe(text=text).diagnostics == ("parameter_reassignment_not_supported",)


def test_candidate_dedup_is_independent_of_keyword_insertion_order():
    configs = [Config({"BLOCK_SIZE": 2048, "other": 7}), Config({"other": 7, "BLOCK_SIZE": 4096})]
    assert len(expand_candidates([{"BLOCK_SIZE": 8192}], configs)) == 1


def test_helper_reassignment_cannot_be_hidden_by_original_argument_binding():
    text = DSL.replace("return tl.fdiv(x,", "x = x.to(tl.float16)\n    return tl.fdiv(x,")
    assert describe(text=text).diagnostics == ("helper_parameter_reassignment_not_supported",)


def test_unavailable_source_is_explicit_unknown():
    assert describe_call(None, SILU, {}, [], environment=ENV).descriptor is None


def test_integer_division_does_not_guess_integer_compute_dtype():
    text = DSL.replace("x_chunk.to(tl.float32)", "x_chunk").replace("silu_activation(x_fp32)", "x_fp32 / 2")
    result = successful(text=text, dtype="int32")
    assert result.compute_dtype is None


def test_post_conversion_numeric_work_makes_compute_dtype_unknown():
    text = DSL.replace("y_chunk = y_fp32.to(x_chunk.dtype)", "y_chunk = y_fp32.to(x_chunk.dtype) * x_chunk")
    result = successful(text=text)
    assert result.compute_dtype is None
