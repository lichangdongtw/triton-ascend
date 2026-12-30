"""Pure descriptor comparison and target-owned candidate completion.

No DSL parsing, benchmark calls, source timing comparison or result-cache writes.
"""
from collections import Counter, defaultdict
from copy import copy
from enum import Enum

from .schema import MatchResult


class MatchPolicy(Enum):
    STRICT = "strict"
    DTYPE_RELAXED = "dtype_relaxed"


def coarse_priority(source, target):
    """Known equal dependency/address labels first, unknown second, other last.

    No category mismatch is a correctness rejection. Rank remains an exact
    domain constraint in match(), independently of this retrieval priority.
    """
    pairs = ((source.features.dependency, target.features.dependency),
             (source.features.addressing, target.features.addressing))
    if any(a is not None and b is not None and a != b for a, b in pairs):
        return 2
    if any(a is None or b is None for a, b in pairs):
        return 1
    return 0


def _attributes(descriptor, policy):
    groups = defaultdict(set)
    for access in descriptor.accesses:
        if not access.screening:
            continue
        spec = access.tensor_spec
        if spec.dtype is None:
            return None
        attrs = (spec.shape, spec.stride, access.element_steps, access.coordinate_map)
        if policy is MatchPolicy.STRICT:
            attrs += (spec.dtype,)
        groups[access.kind()].add(attrs)
    return dict(groups)


def _reliable_parameters(source, target):
    # The first extractor only supplies complete, direct actions. Partial facts
    # must not create unique correspondences by silently deleting alternatives.
    if any(not p.complete for d in (source, target) for p in d.parameters):
        return ()
    candidates = [(s.name, t.name) for s in source.parameters for t in target.parameters
                  if s.state == t.state == "tunable" and s.actions and s.actions == t.actions
                  and all(a.relation == "identity" for a in s.actions)]
    left = Counter(s for s, _ in candidates)
    right = Counter(t for _, t in candidates)
    return tuple(sorted((s, t) for s, t in candidates if left[s] == right[t] == 1))


def match(source, target, policy=MatchPolicy.STRICT):
    if not isinstance(policy, MatchPolicy):
        raise ValueError("policy must be a MatchPolicy")
    if source is None or target is None:
        return MatchResult(reason="unknown_description")
    if not source.environment or source.environment != target.environment:
        return MatchResult(reason="environment")
    # Supported extractors establish axis order from the actual full output;
    # no axis permutations, flattening or splitting are guessed here.
    if len(source.domain) not in (1, 2) or len(target.domain) != len(source.domain):
        return MatchResult(reason="unsupported_axis_correspondence")
    if source.domain != target.domain:
        return MatchResult(reason="logical_domain")
    src, dst = _attributes(source, policy), _attributes(target, policy)
    if src is None or dst is None:
        return MatchResult(reason="unknown_tensor_dtype")
    if src.keys() != dst.keys():
        return MatchResult(reason="access_types")
    if src != dst:
        return MatchResult(reason="tensor_attributes")
    mapping = _reliable_parameters(source, target)
    if not mapping:
        return MatchResult(reason="no_reliable_parameter_correspondence")
    a = Counter(x.pattern() for x in source.accesses)
    b = Counter(x.pattern() for x in target.accesses)
    scores = (int(a.keys() == b.keys()), int(a == b),
              int(source.reduction_ops == target.reduction_ops),
              int(source.reduction_results == target.reduction_results),
              int(source.operations == target.operations),
              int(source.compute_dtype is not None and source.compute_dtype == target.compute_dtype))
    return MatchResult(mapping, tuple((i, i) for i in range(len(target.domain))), scores)


def project_config(source_kwargs, result):
    """Project a single source record jointly, never splice different records."""
    if not result.matched or any(s not in source_kwargs for s, _ in result.parameter_map):
        return None
    if any(type(source_kwargs[s]) is not int or source_kwargs[s] <= 0 for s, _ in result.parameter_map):
        return None
    return {t: source_kwargs[s] for s, t in result.parameter_map}


def expand_candidates(recommendations, target_configs, *, fixed=None):
    """Expand target remaining combinations; returned Configs still need checks.

    K is applied to recommendations by the caller, before this expansion. No
    native-list membership filter: target validators/compiler own legality.
    """
    fixed = fixed or {}
    candidates = []
    seen = set()
    for bindings in recommendations:
        if not bindings or any(k in fixed for k in bindings):
            continue
        if any(type(v) is not int or v <= 0 for v in bindings.values()):
            continue
        for template in target_configs:
            if any(k in template.kwargs and template.kwargs[k] != v for k, v in fixed.items()):
                continue
            config = copy(template)
            config.kwargs = {**template.kwargs, **bindings}
            # Normalize kwargs order, retaining every target option and hook.
            # Native Config equality itself is sensitive to kwargs insertion order.
            key = (tuple(sorted(config.all_kwargs().items())), id(config.pre_hook))
            if key not in seen:
                seen.add(key)
                candidates.append(config)
    return candidates
