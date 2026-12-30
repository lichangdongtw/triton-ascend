"""Host-side building blocks for optional cross-kernel candidate reuse.

This package does not enable a tuning mode or alter native result caches.
"""

from .schema import CoarseFeatures, KernelDescriptor, TensorSpec
from .pointwise import describe_pointwise
from .call_adapter import describe_call
from .matching import MatchPolicy, match, project_config, expand_candidates, coarse_priority
from .context import tuning_session
from .store import ExperienceStore

__all__ = [
    "CoarseFeatures", "KernelDescriptor", "TensorSpec", "describe_pointwise",
    "describe_call", "MatchPolicy", "match", "project_config", "expand_candidates", "coarse_priority",
    "tuning_session", "ExperienceStore",
]
