"""Small immutable facts shared by extraction and comparison.

The first extractor supports masked, one-dimensional pointwise kernels. Unknown
or unsupported input produces an AnalysisResult without a transferable descriptor.
"""
from dataclasses import dataclass
from typing import Optional, Tuple, FrozenSet, Literal


@dataclass(frozen=True)
class TensorSpec:
    shape: Tuple[int, ...]
    dtype: Optional[str]
    stride: Tuple[int, ...]


@dataclass(frozen=True)
class CoarseFeatures:
    # None means unknown, not absent. These are retrieval hints, not equivalence.
    dependency: Optional[Literal["pointwise", "reduction", "scan", "neighborhood", "mixed"]] = None
    addressing: Optional[Literal["regular", "indirect"]] = None
    domain_rank: Optional[int] = None


@dataclass(frozen=True)
class Access:
    direction: str
    tensor: str
    tensor_spec: TensorSpec
    domain: Tuple[int, ...]
    coordinates: Tuple[int, ...]
    element_steps: Tuple[int, ...]
    screening: bool
    # A coordinate map replaces constant steps along the logical axes. Its
    # extents and physical strides come from the tensor, independently for each access.
    coordinate_map: Optional[Literal["unflatten_2d"]] = None

    def kind(self):
        return self.direction, self.domain, self.coordinates

    def pattern(self):
        if self.coordinate_map is not None:
            return self.kind(), (self.coordinate_map, self.tensor_spec.shape, self.tensor_spec.stride)
        return self.kind(), self.element_steps


@dataclass(frozen=True)
class ParameterAction:
    position: str
    domain: Tuple[int, ...]
    axis: int
    properties: FrozenSet[str]
    relation: str = "identity"


@dataclass(frozen=True)
class Parameter:
    name: str
    state: str
    actions: FrozenSet[ParameterAction]
    complete: bool = True


@dataclass(frozen=True)
class KernelDescriptor:
    kernel_ref: str
    environment: Tuple[str, ...]
    domain: Tuple[int, ...]
    accesses: Tuple[Access, ...]
    parameters: Tuple[Parameter, ...]
    features: CoarseFeatures
    operations: FrozenSet[str]
    compute_dtype: Optional[str]
    # Empty is proven absence for the currently supported pointwise path.
    reduction_ops: FrozenSet[str] = frozenset()
    reduction_results: Tuple = ()
    # Target-side bounds predicates, not cross-kernel equality criteria.
    constraints: Tuple = ()


@dataclass(frozen=True)
class AnalysisResult:
    descriptor: Optional[KernelDescriptor]
    features: CoarseFeatures
    diagnostics: Tuple[str, ...] = ()


@dataclass(frozen=True)
class MatchResult:
    parameter_map: Tuple[Tuple[str, str], ...] = ()
    axis_map: Tuple[Tuple[int, int], ...] = ()
    scores: Tuple[int, ...] = ()
    reason: Optional[str] = None

    @property
    def score(self):
        return sum(self.scores) / 2

    @property
    def matched(self):
        return bool(self.parameter_map) and self.reason is None
