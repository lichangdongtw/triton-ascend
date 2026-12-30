"""Bounded automatic description of real masked flat DSL entries.

Uses the existing assignment/signature analysis. No operator-name rules, DSL
execution, imports of the supplied source, compilation, or candidate sampling.
Unsupported syntax is explicit rather than guessed into a complete descriptor.
"""
from __future__ import annotations

import ast
from dataclasses import dataclass
import math
from typing import FrozenSet, Optional

from ..dsl_analysis.load_semantics import build_assignment_expr_map, ast_to_text
from ..dsl_analysis.signature_analyzer import extract_signature_info
from .schema import (Access, AnalysisResult, CoarseFeatures, KernelDescriptor,
                     Parameter, ParameterAction, TensorSpec)


class Unsupported(ValueError):
    pass


_BINOPS = {ast.Add: "add", ast.Sub: "sub", ast.Mult: "mul", ast.Div: "div",
           ast.FloorDiv: "floordiv", ast.Mod: "mod", ast.Pow: "pow"}
_POINTWISE = {"exp", "exp2", "log", "log2", "sqrt", "rsqrt", "sigmoid", "tanh",
              "abs", "fdiv", "div_rn", "minimum", "maximum"}
_CONTROL = {"tl.load", "tl.store", "tl.arange", "tl.program_id", "tl.num_programs",
            "tl.cdiv", "triton.cdiv", "range", "min", "max"}
_DTYPES = {"float16", "bfloat16", "float32", "float64", "int8", "int16", "int32",
           "int64", "uint8", "uint16", "uint32", "uint64", "int1"}


def _intrinsic(node):
    name = ast_to_text(node.func)
    parts = name.split(".")
    if parts[:-1] in (["tl"], ["tl", "math"]):
        return parts[-1]
    return None


class _Expressions:
    def __init__(self, assignments, scalars, tensors, tunable):
        self.assignments = assignments
        self.scalars = scalars
        self.tensors = tensors
        self.tunable = tunable

    def assignment(self, name):
        values = {ast.dump(v, include_attributes=False): v for v in self.assignments.get(name, ())}
        if len(values) != 1:
            raise Unsupported(f"unresolved_or_multiple_assignment:{name}")
        return next(iter(values.values()))

    def norm(self, node, seen=frozenset()):
        if isinstance(node, ast.Constant) and type(node.value) in (int, float, bool):
            return ("const", node.value)
        if isinstance(node, ast.Name):
            if node.id in self.tensors:
                return ("ptr", node.id)
            if node.id in self.tunable:
                return ("parameter", node.id)
            if node.id in self.scalars and type(self.scalars[node.id]) in (int, float, bool):
                return ("const", self.scalars[node.id])
            if node.id in self.assignments:
                if node.id in seen:
                    raise Unsupported("cyclic_assignment")
                return self.norm(self.assignment(node.id), seen | {node.id})
            return ("symbol", node.id)
        if isinstance(node, ast.BinOp) and type(node.op) in _BINOPS:
            left, right = self.norm(node.left, seen), self.norm(node.right, seen)
            # Contiguous row/column unflattening: (i // D) * D + i % D.
            # This is an index identity, not a shape/parameter conversion.
            if isinstance(node.op, ast.Add):
                for product, remainder in ((left, right), (right, left)):
                    if product[0] == "mul" and remainder[0] == "mod":
                        for quotient, stride in ((product[1], product[2]), (product[2], product[1])):
                            if (quotient[0] == "floordiv" and quotient[1:] == remainder[1:]
                                    and stride == quotient[2] and stride[0] == "const"
                                    and type(stride[1]) is int and stride[1] > 0):
                                return quotient[1]
            if (isinstance(node.op, ast.FloorDiv) and left[0] == "sub" and left[2] == ("const", 1)
                    and left[1][0] == "add" and left[1][2] == right):
                return ("cdiv", left[1][1], right)
            return (_BINOPS[type(node.op)], left, right)
        if isinstance(node, ast.Compare) and len(node.ops) == 1 and isinstance(node.ops[0], ast.Lt):
            return ("lt", self.norm(node.left, seen), self.norm(node.comparators[0], seen))
        if isinstance(node, ast.Call):
            name = ast_to_text(node.func)
            if name in ("tl.program_id", "tl.num_programs"):
                axis = node.args[0] if node.args else next((k.value for k in node.keywords if k.arg == "axis"), None)
                if axis is None or self.norm(axis, seen) != ("const", 0):
                    raise Unsupported("only_program_axis_zero_supported")
                return ("pid" if name == "tl.program_id" else "grid",)
            if node.keywords:
                raise Unsupported("unsupported_index_call_keywords")
            args = tuple(self.norm(a, seen) for a in node.args)
            if name in ("tl.cdiv", "triton.cdiv") and len(args) == 2:
                return ("cdiv", *args)
            if name in ("tl.arange", "range", "min", "max"):
                return (name, *args)
        raise Unsupported(f"unsupported_index_expression:{type(node).__name__}")


def _offset(norm):
    if norm[0] != "add":
        raise Unsupported("not_a_tiled_coordinate")
    for origin, lane in ((norm[1], norm[2]), (norm[2], norm[1])):
        if len(lane) != 3 or lane[:2] != ("tl.arange", ("const", 0)):
            continue
        param = lane[2]
        if param[0] != "parameter" or origin[0] != "mul":
            continue
        for counter, size in ((origin[1], origin[2]), (origin[2], origin[1])):
            if counter[0] in {"symbol", "pid"} and size == param:
                return counter[1] if counter[0] == "symbol" else "@program", param[1]
    raise Unsupported("unsupported_tile_origin_or_length")


def _address_form(expr):
    """Compare resolved addresses modulo grouping and order of integer sums and products."""
    op, *args = expr
    if op == "const":
        return op, type(args[0]).__name__, args[0]
    parts = tuple(_address_form(arg) if isinstance(arg, tuple) else arg for arg in args)
    if op in {"add", "mul"}:
        terms = [term for part in parts for term in (part[1:] if part[0] == op else (part,))]
        return (op, *sorted(terms))
    return (op, *parts)


def _access_mapping(pointer, index, extent, tensors):
    """Prove the physical address from the masked logical coordinate and the actual view."""
    address = _address_form(pointer)
    if address[0] != "add":
        raise Unsupported("unsupported_pointer")
    bases = [term for term in address[1:] if term[0] == "ptr"]
    if len(bases) != 1:
        raise Unsupported("pointer_not_bound_tensor")
    base = bases[0]
    spec = tensors[base[1]]
    if not isinstance(spec, TensorSpec) or math.prod(spec.shape) != extent or spec.dtype not in _DTYPES:
        raise Unsupported("unknown_tensor_layout_or_extent")
    contiguous = tuple(math.prod(spec.shape[i + 1:]) for i in range(len(spec.shape)))
    if spec.stride == contiguous and address == _address_form(("add", base, index)):
        return base[1], None
    if len(spec.shape) == len(spec.stride) == 2:
        rows, cols = spec.shape
        pitch, inner = spec.stride
        if rows > 0 and 0 < cols <= pitch and inner == 1:
            width = ("const", cols)
            row = ("floordiv", index, width)
            col = ("mod", index, width)
            offset = ("add", ("mul", row, ("const", pitch)), col)
            if address == _address_form(("add", base, offset)):
                return base[1], "unflatten_2d" if pitch > cols else None
    raise Unsupported("unproven_pointwise_address")


def _argument(call, index, name):
    if len(call.args) > index:
        return call.args[index]
    return next((item.value for item in call.keywords if item.arg == name), None)


@dataclass(frozen=True)
class _Value:
    dtype: Optional[str] = None
    vector: bool = False
    reads: FrozenSet[int] = frozenset()


class _Values:
    def __init__(self, functions, tensors, load_nodes):
        self.functions = functions
        self.tensors = tensors
        self.load_nodes = load_nodes
        self.operations = set()
        self.compute_types = set()
        self.validated_helpers = set()

    def validate_helper(self, name, stack=()):
        if name in self.validated_helpers:
            return
        if name in stack or name not in self.functions or len(stack) > 16:
            raise Unsupported(f"unknown_or_recursive_helper:{name}")
        fn = self.functions[name]
        formal_names = {a.arg for a in fn.args.posonlyargs + fn.args.args + fn.args.kwonlyargs}
        assigned_names = {n.id for n in ast.walk(fn) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)}
        if assigned_names & (formal_names | {"tl", "triton"}):
            raise Unsupported("helper_parameter_reassignment_not_supported")
        if (fn.args.defaults or fn.args.kwonlyargs or fn.args.vararg or fn.args.kwarg
                or len([n for n in fn.body if isinstance(n, ast.Return)]) != 1
                or not isinstance(fn.body[-1], ast.Return)):
            raise Unsupported("unsupported_helper_signature_or_return")
        if any(not isinstance(n, (ast.Assign, ast.AnnAssign, ast.Return, ast.Expr)) for n in fn.body):
            raise Unsupported("helper_control_flow_not_supported")
        for stmt in fn.body:
            if isinstance(stmt, ast.Expr) and not (isinstance(stmt.value, ast.Constant) and isinstance(stmt.value.value, str)):
                raise Unsupported("helper_expression_statement")
        for call in (n for n in ast.walk(fn) if isinstance(n, ast.Call)):
            # Decorators are not executed by this analyzer.
            if any(call is item for dec in fn.decorator_list for item in ast.walk(dec)):
                continue
            if _intrinsic(call) in _POINTWISE or ast_to_text(call.func) == "tl.where":
                continue
            if isinstance(call.func, ast.Attribute) and call.func.attr == "to":
                continue
            if isinstance(call.func, ast.Name):
                self.validate_helper(call.func.id, stack + (name,))
                continue
            raise Unsupported("helper_has_non_pointwise_or_unknown_call")
        self.validated_helpers.add(name)

    def dtype(self, node, expressions, local, seen, stack):
        if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) and node.value.id == "tl":
            if node.attr in _DTYPES:
                return node.attr
        if isinstance(node, ast.Attribute) and node.attr == "dtype":
            return self.value(node.value, expressions, local, seen, stack).dtype
        if (isinstance(node, ast.Attribute) and node.attr == "element_ty"
                and isinstance(node.value, ast.Attribute) and node.value.attr == "dtype"
                and isinstance(node.value.value, ast.Name) and node.value.value.id in self.tensors):
            return self.tensors[node.value.value.id].dtype
        raise Unsupported("unknown_conversion_dtype")

    def operation(self, kind, values):
        reads = frozenset().union(*(v.reads for v in values))
        vectors = [v for v in values if v.vector]
        if not vectors:
            return _Value(reads=reads)
        types = {v.dtype for v in vectors}
        dtype = next(iter(types)) if len(types) == 1 else None
        # This first path certifies FP32 arithmetic only; other promotions are
        # unknown, including integer true division and mixed low-precision work.
        if dtype != "float32":
            dtype = None
        self.operations.add(kind)
        self.compute_types.add(dtype)
        return _Value(dtype, True, reads)

    def value(self, node, expressions, local=None, seen=frozenset(), stack=()):
        local = local or {}
        if isinstance(node, ast.Constant) and type(node.value) in (int, float, bool):
            return _Value("int1" if type(node.value) is bool else None)
        if isinstance(node, ast.Name):
            if node.id in local:
                return local[node.id]
            if node.id in expressions.scalars and type(expressions.scalars[node.id]) in (int, float, bool):
                return _Value("int1" if type(expressions.scalars[node.id]) is bool else None)
            if node.id in seen or node.id in expressions.tunable:
                raise Unsupported("numeric_value_depends_on_tiling_or_cycle")
            return self.value(expressions.assignment(node.id), expressions, local, seen | {node.id}, stack)
        if isinstance(node, ast.BinOp) and type(node.op) in _BINOPS:
            return self.operation(_BINOPS[type(node.op)], [self.value(n, expressions, local, seen, stack)
                                                         for n in (node.left, node.right)])
        if (isinstance(node, ast.Compare) and len(node.ops) == 1
                and isinstance(node.ops[0], (ast.Lt, ast.LtE, ast.Gt, ast.GtE, ast.Eq, ast.NotEq))):
            operands = [self.value(n, expressions, local, seen, stack) for n in (node.left, node.comparators[0])]
            compared = self.operation(type(node.ops[0]).__name__.lower(), operands)
            return _Value("int1", compared.vector, compared.reads)
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
            return self.operation("neg" if isinstance(node.op, ast.USub) else "pos",
                                  [self.value(node.operand, expressions, local, seen, stack)])
        if isinstance(node, ast.Call):
            name = ast_to_text(node.func)
            if name == "tl.load" and id(node) in self.load_nodes:
                return _Value(self.tensors[self.load_nodes[id(node)]].dtype, True, frozenset({id(node)}))
            if name == "tl.where" and len(node.args) == 3 and not node.keywords:
                condition, left, right = [self.value(n, expressions, local, seen, stack) for n in node.args]
                if condition.dtype != "int1":
                    raise Unsupported("unknown_where_condition")
                selected = self.operation("where", [left, right])
                if condition.vector and not selected.vector:
                    # Broadcasting two scalar arms does not establish their promoted dtype.
                    self.operations.add("where")
                    self.compute_types.add(None)
                return _Value(selected.dtype, condition.vector or selected.vector, condition.reads | selected.reads)
            if isinstance(node.func, ast.Attribute) and node.func.attr == "to":
                if len(node.args) != 1 or node.keywords:
                    raise Unsupported("unsupported_conversion")
                v = self.value(node.func.value, expressions, local, seen, stack)
                dtype = self.dtype(node.args[0], expressions, local, seen, stack)
                return _Value(dtype, v.vector, v.reads)
            op = _intrinsic(node)
            if op in _POINTWISE and not node.keywords:
                values = [self.value(n, expressions, local, seen, stack) for n in node.args]
                return self.operation("div" if op in {"fdiv", "div_rn"} else op, values)
            if isinstance(node.func, ast.Name) and not node.keywords:
                self.validate_helper(name)
                if name in stack or len(stack) > 16:
                    raise Unsupported("recursive_helper")
                fn = self.functions[name]
                args = fn.args.posonlyargs + fn.args.args
                if len(args) != len(node.args):
                    raise Unsupported("helper_argument_count")
                bindings = {arg.arg: self.value(v, expressions, local, seen, stack) for arg, v in zip(args, node.args)}
                helper_expr = _Expressions(build_assignment_expr_map(fn), {}, {}, set())
                return self.value(fn.body[-1].value, helper_expr, bindings, stack=stack + (name,))
        raise Unsupported(f"unsupported_numeric_expression:{type(node).__name__}")


def _schedule(loop, expressions, extent, parameter):
    count = ("cdiv", ("const", extent), ("parameter", parameter))
    schedule = expressions.norm(loop.iter)
    if schedule == ("range", ("pid",), count, ("grid",)):
        return
    per_program = ("cdiv", count, ("grid",))
    start = ("mul", ("pid",), per_program)
    end = ("min", ("add", start, per_program), count)
    if schedule == ("range", start, end):
        return
    raise Unsupported("unsupported_task_schedule")


def describe_pointwise(module_ast, entry_name, *, scalars, tensors, tunable, environment, kernel_ref=None):
    """Describe a masked flat pointwise entry, or return explicit unsupported.

    TensorSpec values come from the actual bound call, not from operand names.
    `tunable` is supplied by autotune config metadata; no parameter is recognized
    by spelling. This first path handles one tiling parameter and one task loop.
    """
    features = CoarseFeatures()
    try:
        if not isinstance(module_ast, ast.Module):
            raise Unsupported("source_ast_unavailable")
        if len([n for n in module_ast.body if isinstance(n, ast.FunctionDef) and n.name == entry_name]) != 1:
            raise Unsupported("entry_not_unique")
        functions = {n.name: n for n in module_ast.body if isinstance(n, ast.FunctionDef)}
        if entry_name not in functions:
            raise Unsupported("entry_not_found")
        fn = functions[entry_name]
        signature = extract_signature_info(fn)
        parameters = set(signature.parameter_names())
        tunable = set(tunable)
        if len(tunable) != 1 or not tunable <= set(signature.constexpr_names()):
            raise Unsupported("requires_one_declared_constexpr_tiling_parameter")
        if tunable & (set(scalars) | set(tensors)):
            raise Unsupported("fixed_parameter_cannot_be_tunable")
        if not (set(tensors) | set(scalars) | tunable) <= parameters:
            raise Unsupported("bindings_outside_signature")
        body = ast.Module(body=fn.body, type_ignores=[])
        nodes = list(ast.walk(body))
        written = {n.id for n in nodes if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)}
        if written & parameters:
            raise Unsupported("parameter_reassignment_not_supported")
        if (written | parameters) & {"tl", "triton", "range", "min", "max"}:
            raise Unsupported("shadowed_dsl_or_control_name")
        # Do not silently merge branches or ignore loop-carried/side-effect code.
        allowed_statements = (ast.Assign, ast.AnnAssign, ast.For, ast.Expr)
        if any(isinstance(n, ast.stmt) and not isinstance(n, allowed_statements) for n in nodes):
            raise Unsupported("unsupported_control_flow")
        loops = [n for n in nodes if isinstance(n, ast.For)]
        if len(loops) > 1 or (loops and (not isinstance(loops[0].target, ast.Name) or loops[0].orelse)):
            raise Unsupported("requires_zero_or_one_simple_task_loop")
        loop = loops[0] if loops else None
        expr = _Expressions(build_assignment_expr_map(fn, provided_args=dict(scalars)),
                            dict(scalars), tensors, tunable)
        calls = [n for n in nodes if isinstance(n, ast.Call)]
        memory = [n for n in calls if ast_to_text(n.func) in {"tl.load", "tl.store"}]
        if not memory or (loop is not None and any(not any(n is child for child in ast.walk(loop)) for n in memory)):
            raise Unsupported("access_outside_task_loop")
        access_facts = []
        extent = None
        block_parameter = None
        load_nodes = {}
        for call in memory:
            if not call.args:
                raise Unsupported("missing_pointer")
            direction = "read" if ast_to_text(call.func) == "tl.load" else "write"
            mask = _argument(call, 1 if direction == "read" else 2, "mask")
            normalized_mask = expr.norm(mask) if mask is not None else None
            if normalized_mask is None or normalized_mask[0] != "lt" or normalized_mask[2][0] != "const":
                raise Unsupported("requires_exact_domain_tail_mask")
            index = normalized_mask[1]
            counter, block = _offset(index)
            if counter != (loop.target.id if loop is not None else "@program"):
                raise Unsupported("coordinate_not_driven_by_task_loop")
            n = normalized_mask[2][1]
            if type(n) is not int or n <= 0:
                raise Unsupported("unknown_or_nonpositive_domain")
            if extent is not None and (extent != n or block_parameter != block):
                raise Unsupported("non_pointwise_or_multiple_domain_access")
            extent, block_parameter = n, block
            tensor, mapping = _access_mapping(expr.norm(call.args[0]), index, extent, tensors)
            access_facts.append((call, direction, tensor, mapping))
            if direction == "read":
                load_nodes[id(call)] = tensor
        constraints = ()
        if loop is not None:
            _schedule(loop, expr, extent, block_parameter)
        else:
            constraints = ((block_parameter, "grid_covers", extent),)
        values = _Values(functions, tensors, load_nodes)
        for call in calls:
            name = ast_to_text(call.func)
            if name in _CONTROL or name == "tl.where" or _intrinsic(call) in _POINTWISE:
                continue
            if isinstance(call.func, ast.Attribute) and call.func.attr == "to":
                continue
            if isinstance(call.func, ast.Name):
                values.validate_helper(name)
                continue
            raise Unsupported(f"unknown_call:{name}")
        for stmt in (n for n in nodes if isinstance(n, ast.Expr)):
            if isinstance(stmt.value, ast.Constant) and isinstance(stmt.value.value, str):
                continue
            if not (isinstance(stmt.value, ast.Call) and ast_to_text(stmt.value.func) == "tl.store"):
                raise Unsupported("unsupported_expression_statement")
        consumers = set()
        writes = 0
        for call, direction, _, _ in access_facts:
            if direction == "write":
                v = values.value(_argument(call, 1, "value"), expr)
                if not v.vector or not v.reads:
                    raise Unsupported("output_not_derived_from_tensor_values")
                consumers.update(v.reads)
                writes += 1
        if writes == 0:
            raise Unsupported("no_output")
        features = CoarseFeatures("pointwise", "regular", 1)
        accesses = tuple(Access(direction, tensor, tensors[tensor], (extent,), (0,), () if mapping else (1,),
                                direction == "write" or id(call) in consumers, mapping)
                         for call, direction, tensor, mapping in access_facts)
        action = ParameterAction("output", (extent,), 0, frozenset({"block_length", "block_start_spacing"}))
        compute_dtype = next(iter(values.compute_types)) if len(values.compute_types) == 1 else None
        descriptor = KernelDescriptor(kernel_ref or entry_name, tuple(environment), (extent,), accesses,
                                      (Parameter(block_parameter, "tunable", frozenset({action})),),
                                      features, frozenset(values.operations), compute_dtype, constraints=constraints)
        return AnalysisResult(descriptor, features)
    except Unsupported as exc:
        return AnalysisResult(None, features, (str(exc),))
