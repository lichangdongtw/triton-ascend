"""Adapt already-bound autotune arguments and its existing source AST.

The autotuner owns dispatch, environment identity and source/helper resolution.
This adapter does not execute a kernel or start another source-discovery pass.
"""
import ast

from ..dsl_analysis.signature_analyzer import extract_signature_info
from .pointwise import describe_pointwise
from .rows import describe_rows
from .branches import specialize
from ..dsl_analysis import load_semantics
from .schema import AnalysisResult, CoarseFeatures, TensorSpec


def describe_call(module_ast, entry_name, bound_args, configs, *, environment, kernel_ref=None):
    if not isinstance(module_ast, ast.Module):
        return AnalysisResult(None, CoarseFeatures(), ("source_ast_unavailable",))
    entries = [n for n in module_ast.body if isinstance(n, ast.FunctionDef) and n.name == entry_name]
    if len(entries) != 1:
        return AnalysisResult(None, CoarseFeatures(), ("entry_not_unique",))
    signature = extract_signature_info(entries[0])
    names = set(signature.parameter_names())
    # A parameter with a single candidate is still tunable if the caller did
    # not bind it; candidate count alone does not establish a fixed argument.
    constexpr = set(signature.constexpr_names())
    configured = set().union(*(set(c.kwargs) for c in configs))
    tunable = (configured & constexpr) - bound_args.keys()
    tensors, scalars, string_args = {}, {}, {}
    for name, value in bound_args.items():
        if name not in names:
            continue  # Compiler options do not become DSL arguments.
        if type(value) in (bool, int, float) or value is None:
            scalars[name] = value
        elif type(value) is str and name in constexpr:
            string_args[name] = value
        elif hasattr(value, "shape") and hasattr(value, "dtype") and callable(getattr(value, "stride", None)):
            try:
                dtype = str(value.dtype).removeprefix("torch.")
                dtype = "int1" if dtype == "bool" else dtype
                tensors[name] = TensorSpec(tuple(int(n) for n in value.shape), dtype,
                                           tuple(int(n) for n in value.stride()))
            except (TypeError, ValueError, RuntimeError):
                return AnalysisResult(None, CoarseFeatures(), ("unknown_tensor_metadata",))
        else:
            return AnalysisResult(None, CoarseFeatures(), (f"unsupported_bound_argument:{name}",))
    bound_scalars = {**scalars, **string_args} if string_args else scalars
    active, branch_report = specialize(module_ast, entry_name, bound_scalars, set(tensors), load_semantics,
                                       constexpr_names=constexpr)
    if not branch_report["complete"]:
        return AnalysisResult(None, CoarseFeatures(), ("unresolved_active_branch",))
    if string_args:
        # String arguments are supported as branch selectors. A live use in an
        # address, computation or helper call is outside that contract.
        entry = next(node for node in active.body if isinstance(node, ast.FunctionDef) and node.name == entry_name)
        for statement in entry.body:
            for node in ast.walk(statement):
                if isinstance(node, ast.Name) and node.id in string_args:
                    return AnalysisResult(None, CoarseFeatures(), (f"unsupported_bound_argument:{node.id}",))
    result = describe_pointwise(active, entry_name, scalars=scalars, tensors=tensors,
                                tunable=tunable, environment=environment, kernel_ref=kernel_ref)
    if result.descriptor is not None:
        return result
    return describe_rows(active, entry_name, scalars=scalars, tensors=tensors,
                         tunable=tunable, environment=environment, kernel_ref=kernel_ref)
