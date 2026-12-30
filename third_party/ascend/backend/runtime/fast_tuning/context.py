"""Explicit opt-in: the default path remains native autotuning."""
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
import math
from typing import Callable, Optional, Tuple

from .matching import MatchPolicy


_REQUEST = ContextVar("ascend_fast_tuning_request", default=None)
RESULT_VERSION = "ascend-experience-v1"


@dataclass
class TuningRequest:
    store: object
    mode: str = "fast"
    policy: MatchPolicy = MatchPolicy.STRICT
    sources: int = 2
    recommendations: int = 2
    keep: int = 2
    search_limit: int = 256
    environment: Optional[Tuple[str, ...]] = None
    observer: Optional[Callable] = None
    operator_name: Optional[str] = None
    source_scope: str = "any"
    max_outer_ratio: Optional[float] = None

    def __post_init__(self):
        if self.mode not in {"fast", "collect"}:
            raise ValueError("mode must be fast or collect")
        if not isinstance(self.policy, MatchPolicy):
            raise ValueError("policy must be a MatchPolicy")
        if self.source_scope not in {"any", "other_operators"}:
            raise ValueError("source_scope must be any or other_operators")
        if self.source_scope == "other_operators" and not self.operator_name:
            raise ValueError("operator_name is required for other_operators scope")
        for name in ("sources", "recommendations", "keep", "search_limit"):
            if type(getattr(self, name)) is not int or getattr(self, name) <= 0:
                raise ValueError(f"{name} must be a positive integer")
        if self.max_outer_ratio is not None:
            if (type(self.max_outer_ratio) not in (int, float) or not math.isfinite(self.max_outer_ratio)
                    or self.max_outer_ratio < 1):
                raise ValueError("max_outer_ratio must be a finite number >= 1, or None")
            self.max_outer_ratio = float(self.max_outer_ratio)


def current_request():
    return _REQUEST.get()


def result_namespace(request, launch_kwargs):
    if request is None or request.mode != "fast":
        return None
    fixed_options = tuple((key, launch_kwargs[key]) for key in
                          ("compile_mode", "enable_graph_optimize", "enable_fp_fusion") if key in launch_kwargs)
    base = (RESULT_VERSION, request.policy.value, request.sources, request.recommendations,
            request.search_limit, fixed_options, request.source_scope, request.operator_name)
    if request.max_outer_ratio is None:
        return base
    return (*base, ("outer-range-v1", request.max_outer_ratio))


@contextmanager
def tuning_session(store, **options):
    """Use mode='collect' for independent full-search seeds; 'fast' for reuse."""
    request = TuningRequest(store, **options)
    token = _REQUEST.set(request)
    try:
        yield request
    finally:
        _REQUEST.reset(token)
