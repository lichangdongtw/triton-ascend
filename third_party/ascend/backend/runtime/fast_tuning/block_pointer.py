"""Regular row-major block pointer arguments and boundary-checked memory accesses."""
import ast
from dataclasses import dataclass

from .pointwise import Unsupported


def _sequence(node):
    if not isinstance(node, (ast.Tuple, ast.List)):
        raise Unsupported("block_pointer_requires_explicit_dimensions")
    return node.elts


def _indices(node, rank):
    values = _sequence(node)
    if any(not isinstance(v, ast.Constant) or type(v.value) is not int
           or not 0 <= v.value < rank for v in values):
        raise Unsupported("invalid_block_pointer_axes")
    indices = tuple(v.value for v in values)
    if len(set(indices)) != len(indices):
        raise Unsupported("duplicate_block_pointer_axis")
    return indices


@dataclass(frozen=True)
class RowBlock:
    base: str
    shape: tuple
    strides: tuple
    offsets: tuple
    tiles: tuple

    @classmethod
    def parse(cls, call, tensors):
        fields = ("base", "shape", "strides", "offsets", "block_shape", "order")
        args = dict(zip(fields, call.args))
        for kw in call.keywords:
            if kw.arg not in fields or kw.arg in args:
                raise Unsupported("invalid_block_pointer_arguments")
            args[kw.arg] = kw.value
        if len(call.args) > len(fields) or len(args) != len(fields):
            raise Unsupported("invalid_block_pointer_arguments")
        base = args["base"]
        if not isinstance(base, ast.Name) or base.id not in tensors:
            raise Unsupported("block_pointer_requires_tensor_base")
        shape, strides, offsets, tiles = (tuple(_sequence(args[k])) for k in fields[1:5])
        rank = len(tiles)
        if (rank not in (1, 2) or any(len(x) != rank for x in (shape, strides, offsets))
                or not all(isinstance(n, ast.Name) for n in tiles)):
            raise Unsupported("unsupported_block_pointer_dimensions")
        if _indices(args["order"], rank) != tuple(reversed(range(rank))):
            raise Unsupported("unsupported_block_pointer_order")
        names = tuple(t.id for t in tiles)
        if len(set(names)) != rank:
            raise Unsupported("one_parameter_controls_multiple_axes")
        return cls(base.id, shape, strides, offsets, names)

    def access(self, call, read, row_analysis):
        params = ("pointer", "mask", "other", "boundary_check", "padding_option") if read else (
            "pointer", "value", "mask", "boundary_check")
        args = dict(zip(params, call.args))
        for kw in call.keywords:
            if kw.arg not in params or kw.arg in args:
                raise Unsupported("unsupported_block_memory_arguments")
            args[kw.arg] = kw.value
        if len(call.args) > len(params) or any(k in args and not (
                isinstance(args[k], ast.Constant) and args[k].value is None) for k in ("mask", "other")):
            raise Unsupported("unsupported_block_memory_arguments")
        padding = args.get("padding_option")
        if padding is not None and not (isinstance(padding, ast.Constant) and padding.value in ("", "zero")):
            raise Unsupported("unsupported_block_padding")
        rank = len(self.tiles)
        checked = _indices(args["boundary_check"], rank) if "boundary_check" in args else ()
        spec = row_analysis.tensors[self.base]
        norm = row_analysis.expr.norm

        def dimensions(nodes):
            values = [norm(n) for n in nodes]
            if any(v[0] != "const" or type(v[1]) is not int or v[1] <= 0 for v in values):
                raise Unsupported("unknown_block_shape_or_stride")
            return tuple(v[1] for v in values)

        shape, strides = dimensions(self.shape), dimensions(self.strides)
        if shape != spec.shape or strides != spec.stride:
            raise Unsupported("block_pointer_view_differs_from_tensor")
        bounds = {}
        for axis, tile in enumerate(self.tiles):
            lane = ("tl.arange", ("const", 0), ("parameter", tile))
            offset = norm(self.offsets[axis])
            coord = lane if offset == ("const", 0) else ("add", offset, lane)
            row_analysis.coordinate(coord, axis if rank == 2 else None)
            if axis in checked:
                bounds[tile] = shape[axis]
            # Undefined padding can enter a reduction. A fixed column tile
            # preserves native padding; transferred column tiles must fit exactly.
            if rank == 2 and axis == 1 and read and tile in row_analysis.tunable:
                row_analysis.constraints.add((tile, "equals", shape[axis]))
        return self.base, dict(zip(self.tiles, strides)), bounds
