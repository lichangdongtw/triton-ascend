"""Bounded row/column DSL analysis, including complete row reductions.

Coordinates come from actual index/broadcast expressions and output metadata.
Numerical dependencies are transient: only accesses, complete tiling actions,
summary facts and target bounds survive in the descriptor. No operator names.
"""
from __future__ import annotations

import ast
from collections import Counter, defaultdict
from dataclasses import dataclass, replace
import math

from ..dsl_analysis.load_semantics import build_assignment_expr_map, ast_to_text
from ..dsl_analysis.signature_analyzer import extract_signature_info
from .pointwise import Unsupported, _Expressions, _offset, _argument, _schedule, _POINTWISE, _intrinsic, _Values, _DTYPES
from .block_pointer import RowBlock
from .schema import (Access, AnalysisResult, CoarseFeatures, KernelDescriptor, Parameter,
                     ParameterAction)


class _RowExpressions(_Expressions):
    def norm(self, node, seen=frozenset()):
        if isinstance(node, ast.Subscript) and isinstance(node.slice, ast.Tuple):
            dims = node.slice.elts
            if len(dims) != 2:
                raise Unsupported("unsupported_broadcast_rank")
            slots = [i for i, n in enumerate(dims) if isinstance(n, ast.Slice)
                     and n.lower is n.upper is n.step is None]
            if len(slots) != 1 or not all(isinstance(n, ast.Slice) or
                                          (isinstance(n, ast.Constant) and n.value is None) for n in dims):
                raise Unsupported("unsupported_subscript")
            return ("broadcast", super().norm(node.value, seen), slots[0])
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.BitAnd):
            return ("and", self.norm(node.left, seen), self.norm(node.right, seen))
        return super().norm(node, seen)


@dataclass(frozen=True)
class _Data:
    axes: frozenset = frozenset()
    dtype: object = None
    reads: frozenset = frozenset()
    reductions: frozenset = frozenset()
    carries: frozenset = frozenset()
    parameters: frozenset = frozenset()
    mask: bool = False


class _Rows:
    def __init__(self, module, fn, scalars, tensors, tunable):
        self.module, self.fn, self.scalars, self.tensors = module, fn, scalars, tensors
        self.tunable = set(tunable)
        self.functions = {n.name: n for n in module.body if isinstance(n, ast.FunctionDef)}
        self.nodes = list(ast.walk(ast.Module(body=fn.body, type_ignores=[])))
        self.tiles = set()
        self.blocks = {}
        signature = extract_signature_info(fn)
        constexpr = set(signature.constexpr_names())
        for node in self.nodes:
            if isinstance(node, ast.Call) and ast_to_text(node.func) == "tl.arange":
                if len(node.args) != 2 or not isinstance(node.args[1], ast.Name):
                    raise Unsupported("non_direct_tile_extent")
                self.tiles.add(node.args[1].id)
            elif isinstance(node, ast.Call) and ast_to_text(node.func) == "tl.make_block_ptr":
                block = RowBlock.parse(node, tensors)
                self.blocks[id(node)] = block
                self.tiles.update(block.tiles)
        if len(self.tiles) != 2 or not self.tiles <= constexpr:
            raise Unsupported("requires_two_direct_tile_axes")
        assignments = build_assignment_expr_map(fn, provided_args=dict(scalars))
        if self.blocks:
            # The existing assignment map stores the last binding. A pointer
            # or coordinate reused for multiple views needs site-local analysis.
            writes = Counter(n.id for n in self.nodes if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store))
            pointers = [_argument(n, 0, "pointer") for n in self.nodes if isinstance(n, ast.Call)
                        and ast_to_text(n.func) in {"tl.load", "tl.store"}]
            roots = [p for p in pointers if p is not None]
            seen = set()
            while roots:
                expr = roots.pop()
                for n in ast.walk(expr):
                    if isinstance(n, ast.Name) and n.id not in seen:
                        seen.add(n.id)
                        if writes[n.id] > 1:
                            raise Unsupported("reassigned_block_pointer_or_coordinate")
                        roots.extend(assignments.get(n.id, ()))
        self.expr = _RowExpressions(assignments, scalars, tensors, self.tiles)
        self.axis, self.origins = {}, defaultdict(set)
        self.sites, self.site_by_id = [], {}
        self.constraints = set()
        self.reductions = {}
        self.operations, self.compute_types = set(), set()
        self.output_values = []
        self.column_loop = None
        self.helper_validator = _Values(self.functions, tensors, {})
        self.geometry()

    def block_pointer(self, node):
        if not self.blocks:
            return None
        if isinstance(node, ast.Name) and node.id in self.expr.assignments:
            node = self.expr.assignment(node.id)
        return self.blocks.get(id(node))

    def coordinate(self, norm, hint=None):
        if norm[0] == "broadcast":
            return self.coordinate(norm[1], norm[2])
        if len(norm) == 3 and norm[:2] == ("tl.arange", ("const", 0)) and norm[2][0] == "parameter":
            tile, origin = norm[2][1], ("single", "")
        else:
            try:
                counter, tile = _offset(norm)
                origin = ("task", counter)
            except Unsupported:
                if norm[0] != "add":
                    raise
                found = None
                for base, lane in ((norm[1], norm[2]), (norm[2], norm[1])):
                    if (base[0] == "symbol" and len(lane) == 3 and lane[:2] == ("tl.arange", ("const", 0))
                            and lane[2][0] == "parameter"):
                        found = lane[2][1], ("offset", base[1])
                if found is None:
                    raise Unsupported("unsupported_row_coordinate")
                tile, origin = found
        if hint is not None:
            if tile in self.axis and self.axis[tile] != hint:
                raise Unsupported("one_parameter_controls_multiple_axes")
            self.axis[tile] = hint
        self.origins[tile].add(origin)
        return tile

    def linear(self, norm):
        if norm[0] == "ptr":
            return norm[1], {}
        # All lanes select group zero when the actual group count is one.
        value = norm[1] if norm[0] == "broadcast" else norm
        if value[0] == "mod" and value[2] == ("const", 1):
            self.coordinate(value[1], norm[2] if norm[0] == "broadcast" else None)
            return None, {}
        try:
            tile = self.coordinate(norm)
            return None, {tile: 1}
        except Unsupported:
            if norm[0] == "broadcast":
                raise
        if norm[0] == "add":
            p, a = self.linear(norm[1])
            q, b = self.linear(norm[2])
            if p is not None and q is not None:
                raise Unsupported("multiple_pointer_bases")
            result = dict(a)
            for key, value in b.items():
                result[key] = result.get(key, 0) + value
            return p or q, result
        if norm[0] == "mul":
            for scalar, other in ((norm[1], norm[2]), (norm[2], norm[1])):
                if scalar[0] == "const" and type(scalar[1]) is int:
                    pointer, terms = self.linear(other)
                    if pointer is not None:
                        raise Unsupported("scaled_pointer")
                    return None, {key: scalar[1] * v for key, v in terms.items()}
        raise Unsupported("non_affine_or_shifted_access")

    def bounds(self, norm):
        if norm[0] == "broadcast":
            return self.bounds(norm[1])
        if norm[0] == "and":
            a, b = self.bounds(norm[1]), self.bounds(norm[2])
            for key in a.keys() & b.keys():
                if a[key] != b[key]:
                    raise Unsupported("conflicting_masks")
            return {**a, **b}
        if norm[0] == "lt" and norm[2][0] == "const" and type(norm[2][1]) is int:
            return {self.coordinate(norm[1]): norm[2][1]}
        raise Unsupported("unsupported_mask")

    def geometry(self):
        # Scope is one row task loop, zero or more column sweeps, and no hidden
        # control flow. Helpers are checked separately as pure pointwise code.
        allowed = (ast.Assign, ast.AnnAssign, ast.AugAssign, ast.For, ast.Expr)
        if any(isinstance(n, ast.stmt) and not isinstance(n, allowed) for n in self.nodes):
            raise Unsupported("unresolved_or_unsupported_control_flow")
        names = set(extract_signature_info(self.fn).parameter_names())
        written = {n.id for n in self.nodes if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)}
        if written & names:
            raise Unsupported("parameter_reassignment_not_supported")
        if (written | names) & {"tl", "triton", "range", "min", "max"}:
            raise Unsupported("shadowed_dsl_or_control_name")
        used_blocks = set()
        for call in (n for n in self.nodes if isinstance(n, ast.Call) and ast_to_text(n.func) in {"tl.load", "tl.store"}):
            pointer = _argument(call, 0, "pointer")
            if pointer is None:
                raise Unsupported("missing_pointer")
            direction = "read" if ast_to_text(call.func) == "tl.load" else "write"
            block = self.block_pointer(pointer)
            if block is not None:
                used_blocks.add(block)
                tensor, terms, bounds = block.access(call, direction == "read", self)
            else:
                tensor, terms = self.linear(self.expr.norm(pointer))
                mask = _argument(call, 1 if direction == "read" else 2, "mask")
                bounds = {} if mask is None else self.bounds(self.expr.norm(mask))
            if tensor not in self.tensors or not terms:
                raise Unsupported("unknown_or_scalar_access")
            site = {"node": call, "tensor": tensor, "terms": terms, "direction": direction, "bounds": bounds}
            self.sites.append(site)
            self.site_by_id[id(call)] = site
        if len(used_blocks) != len(self.blocks):
            raise Unsupported("block_pointer_use_not_explained")
        if set(self.axis.values()) != {0, 1} or set(self.axis) != self.tiles:
            raise Unsupported("axis_order_not_established_from_broadcasts")
        self.row = next(k for k, v in self.axis.items() if v == 0)
        self.column = next(k for k, v in self.axis.items() if v == 1)
        full_outputs = [s for s in self.sites if s["direction"] == "write" and set(s["terms"]) == self.tiles]
        if not full_outputs:
            raise Unsupported("output_missing_full_axes")
        domains = set()
        for site in full_outputs:
            spec = self.tensors[site["tensor"]]
            if len(spec.shape) != 2 or tuple(site["terms"][k] for k in (self.row, self.column)) != spec.stride:
                raise Unsupported("output_axes_not_tensor_dimension_order")
            domains.add(spec.shape)
        if len(domains) != 1:
            raise Unsupported("multiple_output_domains")
        self.domain = next(iter(domains))
        if any(type(n) is not int or n <= 0 for n in self.domain):
            raise Unsupported("unknown_domain")
        top_loops = [n for n in self.fn.body if isinstance(n, ast.For)]
        self.outer = None
        self.inner = []
        if not top_loops and self.blocks and self.origins[self.row] == {("task", "@program")}:
            self.constraints.add((self.row, "grid_exact", self.domain[0]))
        elif len(top_loops) == 1 and isinstance(top_loops[0].target, ast.Name):
            self.outer = top_loops[0]
            if self.origins[self.row] != {("task", self.outer.target.id)}:
                raise Unsupported("row_coordinate_not_task_partition")
            _schedule(self.outer, self.expr, self.domain[0], self.row)
            self.inner = [n for n in ast.walk(self.outer) if isinstance(n, ast.For) and n is not self.outer]
        else:
            raise Unsupported("requires_single_outer_row_loop")
        for loop in self.inner:
            if not isinstance(loop.target, ast.Name) or loop.orelse:
                raise Unsupported("unsupported_column_loop")
            bounds = self.expr.norm(loop.iter)
            if (len(bounds) != 4 or bounds[:2] != ("range", ("const", 0))
                    or bounds[3] != ("parameter", self.column)
                    or bounds[2][0] != "const" or bounds[2][1] < self.domain[1]):
                raise Unsupported("unsupported_column_traversal")
            if any(isinstance(child, ast.For) for stmt in loop.body for child in ast.walk(stmt)):
                raise Unsupported("nested_column_traversal")
            if ("offset", loop.target.id) not in self.origins[self.column]:
                raise Unsupported("column_coordinate_not_loop_offset")
        if self.inner:
            if self.origins[self.column] != {("offset", l.target.id) for l in self.inner}:
                raise Unsupported("inconsistent_column_origins")
        elif self.origins[self.column] != {("single", "")}:
            raise Unsupported("unknown_single_block_columns")
        if self.outer is not None and self.outer.orelse:
            raise Unsupported("loop_else")
        if not self.inner:
            self.constraints.add((self.column, "covers", self.domain[1]))
        for site in self.sites:
            spec = self.tensors[site["tensor"]]
            axes = tuple(sorted(site["terms"], key=self.axis.get))
            site["axes"] = axes
            shape = tuple(self.domain[self.axis[k]] for k in axes)
            steps = tuple(site["terms"][k] for k in axes)
            if spec.dtype not in _DTYPES:
                raise Unsupported("unknown_tensor_dtype")
            if spec.shape == shape and spec.stride == steps:
                pass
            elif (len(axes) == 2 and math.prod(spec.shape) == math.prod(self.domain)
                  and steps == (self.domain[1], 1)
                  and spec.stride == tuple(math.prod(spec.shape[i + 1:]) for i in range(len(spec.shape)))):
                pass  # A contiguous original input may keep its outer dimensions.
            else:
                raise Unsupported("tensor_view_not_explained_by_coordinates")
            for tile in axes:
                extent = self.domain[self.axis[tile]]
                bound = site["bounds"].get(tile)
                if bound is not None and bound != extent:
                    raise Unsupported("mask_does_not_match_actual_domain")
                if bound is None:
                    if tile == self.column and not self.inner:
                        self.constraints.add((tile, "equals", extent))
                    else:
                        self.constraints.add((tile, "divides", extent))
                        if tile == self.column and any(self.expr.norm(l.iter)[2] != ("const", extent) for l in self.inner):
                            raise Unsupported("unmasked_padded_traversal")

    def dtype(self, node, env):
        if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) and node.value.id == "tl":
            return node.attr
        if isinstance(node, ast.Attribute) and node.attr == "element_ty":
            if (isinstance(node.value, ast.Attribute) and node.value.attr == "dtype"
                    and isinstance(node.value.value, ast.Name)):
                ptr = node.value.value
                block = self.block_pointer(ptr)
                base = block.base if block is not None else ptr.id
                if base in self.tensors:
                    return self.tensors[base].dtype
        if isinstance(node, ast.Attribute) and node.attr == "dtype":
            return self.value(node.value, env).dtype
        raise Unsupported("unknown_conversion_type")

    def combine(self, op, values, *, result_mask=False, numeric=True):
        axes = frozenset().union(*(v.axes for v in values))
        reads = frozenset().union(*(v.reads for v in values))
        reductions = frozenset().union(*(v.reductions for v in values))
        carries = frozenset().union(*(v.carries for v in values))
        parameters = frozenset().union(*(v.parameters for v in values))
        types = {v.dtype for v in values if v.axes and not v.mask}
        dtype = next(iter(types)) if len(types) == 1 else None
        aggregate = False
        if carries and reductions and self.column_loop is not None:
            required = {"add": "sum", "maximum": "max", "minimum": "min"}.get(op)
            new = [self.reductions[r] for r in reductions if not self.reductions[r]["complete"]]
            if required and new and all(r["op"] == required for r in new):
                aggregate = True
        if numeric and axes and not aggregate:
            self.operations.add(op)
            self.compute_types.add("float32" if dtype == "float32" else None)
        return _Data(axes, "int1" if result_mask else dtype, reads, reductions, carries, parameters, result_mask)

    def has_data(self, node, env):
        for n in ast.walk(node):
            if isinstance(n, ast.Name) and n.id in env:
                return True
            if isinstance(n, ast.Call) and ast_to_text(n.func) in {"tl.load", "tl.zeros", "tl.full"}:
                return True
        return False

    def value(self, node, env, stack=()):
        if isinstance(node, ast.Name):
            if node.id in env:
                return env[node.id]
            if node.id in self.tiles:
                return _Data(parameters=frozenset({node.id}))
            if node.id in self.scalars and type(self.scalars[node.id]) in (bool, int, float):
                return _Data()
            try:
                expression = self.expr.norm(node)
                if expression[0] == "const" and type(expression[1]) in (bool, int, float):
                    return _Data()
                bounds = self.bounds(expression)
                return _Data(frozenset(bounds), "int1", mask=True)
            except Unsupported:
                raise Unsupported(f"unknown_numeric_value:{node.id}")
        if isinstance(node, ast.Constant) and type(node.value) in (bool, int, float):
            return _Data()
        if isinstance(node, ast.Subscript):
            if (isinstance(node.slice, ast.Tuple) and len(node.slice.elts) == 2
                    and sum(isinstance(n, ast.Slice) and n.lower is n.upper is n.step is None for n in node.slice.elts) == 1
                    and all(isinstance(n, ast.Slice) or (isinstance(n, ast.Constant) and n.value is None)
                            for n in node.slice.elts)):
                return self.value(node.value, env, stack)
            raise Unsupported("numeric_gather_or_slice")
        if isinstance(node, ast.BinOp):
            op = {ast.Add: "add", ast.Sub: "sub", ast.Mult: "mul", ast.Div: "div", ast.Pow: "pow"}.get(type(node.op))
            if op:
                return self.combine(op, [self.value(node.left, env, stack), self.value(node.right, env, stack)])
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
            return self.combine("neg" if isinstance(node.op, ast.USub) else "pos", [self.value(node.operand, env, stack)])
        if isinstance(node, ast.Compare) and len(node.ops) == 1:
            return self.combine(type(node.ops[0]).__name__.lower(),
                                [self.value(node.left, env, stack), self.value(node.comparators[0], env, stack)], result_mask=True)
        if isinstance(node, ast.Call):
            name = ast_to_text(node.func)
            if name == "tl.load" and id(node) in self.site_by_id:
                site = self.site_by_id[id(node)]
                return _Data(frozenset(site["axes"]), self.tensors[site["tensor"]].dtype, frozenset({id(node)}))
            if name in {"tl.zeros", "tl.full"}:
                shape = node.args[0] if node.args else None
                if not isinstance(shape, ast.Tuple) or any(not isinstance(n, ast.Name) or n.id not in self.tiles for n in shape.elts):
                    raise Unsupported("unexplained_state_shape")
                dtype = next((k.value for k in node.keywords if k.arg == "dtype"), None)
                if dtype is None:
                    raise Unsupported("unknown_state_dtype")
                initial = self.value(node.args[1], env, stack) if name == "tl.full" else _Data()
                return replace(initial, axes=frozenset(n.id for n in shape.elts), dtype=self.dtype(dtype, env))
            if isinstance(node.func, ast.Attribute) and node.func.attr == "to":
                if len(node.args) != 1 or node.keywords:
                    raise Unsupported("unsupported_conversion")
                return replace(self.value(node.func.value, env, stack), dtype=self.dtype(node.args[0], env))
            if name == "tl.cast":
                dtype = _argument(node, 1, "dtype")
                return replace(self.value(node.args[0], env, stack), dtype=self.dtype(dtype, env))
            if name in {"tl.sum", "tl.max", "tl.min"}:
                axis = _argument(node, 1, "axis")
                if not isinstance(axis, ast.Constant) or axis.value != 1:
                    raise Unsupported("only_complete_column_reductions_supported")
                v = self.value(node.args[0], env, stack)
                if v.axes != self.tiles or v.carries or v.parameters:
                    raise Unsupported("unexplained_reduction_input")
                rid = id(node)
                self.reductions[rid] = {"op": name.split(".")[-1], "reads": v.reads,
                                        "complete": self.column_loop is None, "loop": self.column_loop}
                self.compute_types.add("float32" if v.dtype == "float32" else None)
                return replace(v, axes=frozenset({self.row}), reductions=v.reductions | {rid})
            if name == "tl.where":
                condition = self.value(node.args[0], env, stack)
                v = self.combine("where", [self.value(n, env, stack) for n in node.args[1:]])
                return replace(v, axes=v.axes | condition.axes, reads=v.reads | condition.reads,
                               reductions=v.reductions | condition.reductions, carries=v.carries | condition.carries,
                               parameters=v.parameters | condition.parameters)
            op = _intrinsic(node)
            if op in _POINTWISE or name == "tl.extra.cann.libdevice.rint":
                return self.combine("div" if op in {"fdiv", "div_rn"} else (op or "rint"),
                                    [self.value(n, env, stack) for n in node.args])
            if name in {"float", "int"} and len(node.args) == 1:
                v = self.value(node.args[0], env, stack)
                if v.axes:
                    raise Unsupported("host_conversion_of_tensor")
                return v
            if isinstance(node.func, ast.Name) and name in self.functions:
                self.helper_validator.validate_helper(name)
                if name in stack or node.keywords:
                    raise Unsupported("recursive_or_keyword_helper")
                fn = self.functions[name]
                formals = fn.args.posonlyargs + fn.args.args
                if len(formals) != len(node.args):
                    raise Unsupported("helper_argument_count")
                local = {a.arg: self.value(v, env, stack) for a, v in zip(formals, node.args)}
                for stmt in fn.body:
                    if isinstance(stmt, ast.Return):
                        return self.value(stmt.value, local, stack + (name,))
                    if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1 and isinstance(stmt.targets[0], ast.Name):
                        local[stmt.targets[0].id] = self.value(stmt.value, local, stack + (name,))
                    elif not (isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Constant)):
                        raise Unsupported("unsupported_helper_statement")
        raise Unsupported(f"unsupported_numeric_expression:{ast_to_text(node)[:100]}")

    def visit(self, statements, env):
        for stmt in statements:
            if isinstance(stmt, ast.For):
                if stmt is self.outer:
                    self.visit(stmt.body, env)
                    continue
                if stmt not in self.inner or self.column_loop is not None:
                    raise Unsupported("unsupported_loop_nesting")
                assigned = {n.id for n in ast.walk(stmt) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)}
                carried = assigned & env.keys()
                old = {n: env[n] for n in carried}
                for n in carried:
                    env[n] = replace(env[n], carries=env[n].carries | {n})
                self.column_loop = id(stmt)
                self.visit(stmt.body, env)
                for name in carried:
                    v = env.get(name, _Data())
                    if name not in v.carries:
                        continue
                    pending = [self.reductions[r] for r in v.reductions if not self.reductions[r]["complete"]]
                    if (not pending or v.axes != frozenset({self.row}) or old[name].reductions
                            or any(r["loop"] != id(stmt) for r in pending)):
                        raise Unsupported("unrecognized_loop_carried_dependency")
                    # Accept only additive/min/max accumulation, not arbitrary
                    # recurrence that happens to contain a reduction somewhere.
                    updates = [n for n in ast.walk(stmt) if isinstance(n, (ast.Assign, ast.AugAssign))
                               and ((isinstance(n, ast.AugAssign) and isinstance(n.target, ast.Name) and n.target.id == name)
                                    or (isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id == name for t in n.targets)))]
                    if len(updates) != 1:
                        raise Unsupported("multiple_accumulator_updates")
                    update = updates[0]
                    if isinstance(update, ast.AugAssign):
                        op = "sum" if isinstance(update.op, ast.Add) else None
                    elif isinstance(update.value, ast.Call):
                        op = {"tl.maximum": "max", "tl.minimum": "min"}.get(ast_to_text(update.value.func))
                    elif isinstance(update.value, ast.BinOp) and isinstance(update.value.op, ast.Add):
                        op = "sum"
                    else:
                        op = None
                    if op is None or any(r["op"] != op for r in pending):
                        raise Unsupported("unrecognized_accumulator_operator")
                    for r in pending:
                        r["complete"] = True
                    env[name] = replace(v, carries=v.carries - {name})
                self.column_loop = None
                continue
            if isinstance(stmt, (ast.Assign, ast.AnnAssign)):
                targets = stmt.targets if isinstance(stmt, ast.Assign) else [stmt.target]
                if len(targets) != 1 or not isinstance(targets[0], ast.Name):
                    raise Unsupported("unsupported_assignment")
                name = targets[0].id
                if self.has_data(stmt.value, env):
                    env[name] = self.value(stmt.value, env)
                else:
                    # Reject unknown helper/side effects even if their result is
                    # unused; ordinary scalar/index expressions remain geometric.
                    for call in (n for n in ast.walk(stmt.value) if isinstance(n, ast.Call)):
                        callee = ast_to_text(call.func)
                        if id(call) in self.blocks:
                            continue
                        if callee not in {"tl.program_id", "tl.num_programs", "tl.arange", "tl.cdiv", "triton.cdiv", "min", "max", "range"}:
                            raise Unsupported("unknown_control_call")
                    env.pop(name, None)
                continue
            if isinstance(stmt, ast.AugAssign) and isinstance(stmt.target, ast.Name):
                if not isinstance(stmt.op, ast.Add) or stmt.target.id not in env:
                    raise Unsupported("unsupported_augmented_assignment")
                env[stmt.target.id] = self.combine("add", [env[stmt.target.id], self.value(stmt.value, env)])
                continue
            if isinstance(stmt, ast.Expr):
                if isinstance(stmt.value, ast.Constant) and isinstance(stmt.value.value, str):
                    continue
                call = stmt.value
                if not isinstance(call, ast.Call) or ast_to_text(call.func) != "tl.store":
                    raise Unsupported("unsupported_side_effect")
                v = self.value(_argument(call, 1, "value"), env)
                if v.parameters & self.tunable or v.carries:
                    raise Unsupported("unexplained_tunable_or_loop_state_in_output")
                self.output_values.append((self.site_by_id[id(call)], v))
                continue
            raise Unsupported("unsupported_statement")

    def descriptor(self, kernel_ref, environment):
        self.visit(self.fn.body, {})
        used_reads = frozenset().union(*(v.reads for _, v in self.output_values))
        used_reductions = frozenset().union(*(v.reductions for _, v in self.output_values))
        if not used_reads or any(not self.reductions[r]["complete"] for r in used_reductions):
            raise Unsupported("partial_or_unused_reduction")
        actions = defaultdict(set)
        def add(tile, position, axes):
            ordered = tuple(sorted(axes, key=self.axis.get))
            domain = tuple(self.domain[self.axis[k]] for k in ordered)
            props = {"block_length"}
            if self.origins[tile] != {("single", "")}:
                props.add("block_start_spacing")
            actions[tile].add(ParameterAction(position, domain, self.axis[tile], frozenset(props)))
        for site, _ in self.output_values:
            for tile in site["axes"]:
                add(tile, "output", site["axes"])
        for r in used_reductions:
            for tile in self.tiles:
                add(tile, "reduction_input", self.tiles)
        accesses = []
        for site in self.sites:
            coords = tuple(self.axis[k] for k in site["axes"])
            domain = tuple(self.domain[i] for i in coords)
            screening = set(site["axes"]) == self.tiles and (site["direction"] == "write" or id(site["node"]) in used_reads)
            accesses.append(Access(site["direction"], site["tensor"], self.tensors[site["tensor"]], domain, coords,
                                   tuple(site["terms"][k] for k in site["axes"]), screening))
        parameters = tuple(Parameter(tile, "tunable" if tile in self.tunable else "fixed", frozenset(actions[tile]))
                           for tile in sorted(self.tiles))
        dtype = next(iter(self.compute_types)) if len(self.compute_types) == 1 else None
        results = (((self.domain[0],), len(used_reductions)),) if used_reductions else ()
        features = CoarseFeatures("reduction" if used_reductions else "pointwise", "regular", 2)
        return KernelDescriptor(kernel_ref, tuple(environment), self.domain, tuple(accesses), parameters, features,
                                frozenset(self.operations), dtype,
                                frozenset(self.reductions[r]["op"] for r in used_reductions), results,
                                tuple(sorted(self.constraints)))


def describe_rows(module_ast, entry_name, *, scalars, tensors, tunable, environment, kernel_ref=None):
    try:
        fn = next(n for n in module_ast.body if isinstance(n, ast.FunctionDef) and n.name == entry_name)
        analysis = _Rows(module_ast, fn, scalars, tensors, tunable)
        result = analysis.descriptor(kernel_ref or entry_name, environment)
        return AnalysisResult(result, result.features)
    except (Unsupported, StopIteration) as exc:
        return AnalysisResult(None, CoarseFeatures(), (str(exc) or "entry_not_found",))
