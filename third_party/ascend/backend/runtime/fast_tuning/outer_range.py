"""Optional bounded outer-extent comparison; actual descriptions stay intact."""
from dataclasses import replace
import math

from .matching import match
from .schema import MatchResult


def _positive_shape(shape):
    return all(type(n) is int and n > 0 for n in shape)


def _strides(shape):
    values, step = [], 1
    for n in reversed(shape):
        values.append(step)
        step *= n
    return tuple(reversed(values))


def _comparison_view(desc):
    # Only the outer length changes. Keep the actual inner extent and axis
    # identities; never persist this view or use it for candidate validation.
    domain = (1, *desc.domain[1:])
    accesses = []
    for access in desc.accesses:
        axes = access.coordinates
        if (any(type(a) is not int or a < 0 or a >= len(domain) for a in axes)
                or axes != tuple(sorted(set(axes)))):
            raise ValueError("unknown_access_axes")
        actual = tuple(desc.domain[a] for a in axes)
        spec = access.tensor_spec
        if access.domain != actual or not _positive_shape(spec.shape):
            raise ValueError("unknown_access_domain")
        flat = len(domain) == 1 and axes == (0,) and math.prod(spec.shape) == desc.domain[0]
        if (access.coordinate_map is not None or (not flat and spec.shape != actual) or spec.stride != _strides(spec.shape)
                or access.element_steps != _strides(actual)):
            raise ValueError("noncanonical_layout")
        normalized = tuple(domain[a] for a in axes)
        accesses.append(replace(access, domain=normalized, element_steps=_strides(normalized),
                                tensor_spec=replace(spec, shape=normalized, stride=_strides(normalized))))
    parameters = []
    for parameter in desc.parameters:
        actions = []
        for action in parameter.actions:
            if type(action.axis) is not int or not 0 <= action.axis < len(domain):
                raise ValueError("unknown_parameter_axis")
            if action.domain == desc.domain:
                normalized = domain
            elif action.domain == (desc.domain[action.axis],):
                normalized = (domain[action.axis],)
            else:
                raise ValueError("unknown_parameter_domain")
            actions.append(replace(action, domain=normalized))
        parameters.append(replace(parameter, actions=frozenset(actions)))
    reductions = []
    for result_domain, count in desc.reduction_results:
        if len(domain) != 2 or result_domain != desc.domain[:1]:
            raise ValueError("unknown_reduction_result_domain")
        reductions.append((domain[:1], count))
    return replace(desc, domain=domain, accesses=tuple(accesses), parameters=tuple(parameters),
                   reduction_results=tuple(reductions))


def match_outer_range(source, target, policy, max_ratio):
    """Match 1D pointwise lengths or 2D row counts within a bounded ratio.

    The caller tries exact matching first. Inner lengths, complete parameter
    actions, environment, known dtypes and layout checks remain in force.
    """
    if source is None or target is None:
        return MatchResult(reason="unknown_description")
    if source.domain == target.domain:
        return match(source, target, policy)
    if not source.environment or source.environment != target.environment:
        return MatchResult(reason="environment")
    rank = len(source.domain)
    if rank not in (1, 2) or len(target.domain) != rank:
        return MatchResult(reason="unsupported_axis_correspondence")
    if not _positive_shape(source.domain) or not _positive_shape(target.domain):
        return MatchResult(reason="unknown_logical_domain")
    if source.features.addressing != "regular" or target.features.addressing != "regular":
        return MatchResult(reason="outer_range_addressing")
    dependency = source.features.dependency
    if dependency not in {"pointwise", "reduction"} or dependency != target.features.dependency:
        return MatchResult(reason="outer_range_dependency")
    if rank == 1 and dependency != "pointwise":
        return MatchResult(reason="outer_range_dependency")
    if rank == 2 and source.domain[1] != target.domain[1]:
        return MatchResult(reason="inner_extent")
    ratio = max(source.domain[0], target.domain[0]) / min(source.domain[0], target.domain[0])
    if ratio > max_ratio:
        return MatchResult(reason="outer_extent_ratio")
    try:
        left, right = _comparison_view(source), _comparison_view(target)
    except ValueError as error:
        return MatchResult(reason=str(error))
    return match(left, right, policy)
