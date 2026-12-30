"""Autotuner integration: exact result namespaces, native execution and fallback."""
from __future__ import annotations

import ast
import inspect
import json
import textwrap
import time

from .call_adapter import describe_call
from .matching import expand_candidates
from .recommendation import recommend
from .schema import AnalysisResult, CoarseFeatures
from .context import result_namespace
from .pointwise import Unsupported


class _DiskMiss(Exception):
    pass


def _disk_hit(tuner, key, configs):
    def miss():
        raise _DiskMiss
    if not tuner.cache_results or len(configs) <= 1:
        return False
    try:
        return tuner.check_disk_cache(key, configs, miss)
    except _DiskMiss:
        return False


def environment_identity():
    from triton.runtime.driver import driver
    from triton.runtime.cache import triton_key
    from triton.compiler.compiler import make_backend
    from triton._C.libtriton import get_cache_invalidating_env_vars
    target = driver.active.get_current_target()
    properties = driver.active.utils.get_device_properties(driver.active.get_current_device())
    return (target.backend, str(target.arch), str(target.warp_size), make_backend(target).hash(),
            triton_key(), json.dumps(properties, sort_keys=True),
            json.dumps(get_cache_invalidating_env_vars(), sort_keys=True))


class _TrackedArgs(dict):
    def __init__(self, values, variable):
        super().__init__(values)
        self.variable = set(variable)
        self.depends = False

    def __getitem__(self, key):
        self.depends |= key in self.variable
        return super().__getitem__(key)

    def get(self, key, default=None):
        self.depends |= key in self.variable
        return super().get(key, default)

    def __contains__(self, key):
        self.depends |= key in self.variable
        return super().__contains__(key)

    def keys(self):
        self.depends = bool(self.variable)
        return super().keys()

    def items(self):
        self.depends = bool(self.variable)
        return super().items()

    def values(self):
        self.depends = bool(self.variable)
        return super().values()

    def __iter__(self):
        self.depends = bool(self.variable)
        return super().__iter__()

    def copy(self):
        self.depends = bool(self.variable)
        return super().copy()


def _jit_module(entry, parsed):
    """Collect reachable helpers under the names bound in each caller's own scope."""
    from triton.runtime.jit import JITFunction
    module = ast.Module(body=list(parsed.body), type_ignores=[])
    bindings = {module.body[0].name: entry}
    pending = [(entry, module.body[0], 0)]
    while pending:
        owner, definition, depth = pending.pop()
        fn = owner.fn if isinstance(owner, JITFunction) else owner
        names = {call.func.id for stmt in definition.body for call in ast.walk(stmt)
                 if isinstance(call, ast.Call) and isinstance(call.func, ast.Name)}
        scope = fn.__globals__
        if fn.__closure__:
            scope = scope | inspect.getclosurevars(fn).nonlocals
        for name in sorted(names):
            callee = scope.get(name) if name not in fn.__code__.co_varnames else None
            if name in bindings:
                if bindings[name] is not callee:
                    # Descriptors index functions by name, so conflicting scopes cannot be flattened.
                    raise Unsupported(f"ambiguous_helper_binding:{name}")
                continue
            bindings[name] = callee
            if isinstance(callee, JITFunction):
                helper = callee.parse().body[0]
            elif inspect.isfunction(callee):
                try:
                    helper = ast.parse(textwrap.dedent(inspect.getsource(callee))).body[0]
                except (OSError, TypeError, SyntaxError):
                    raise Unsupported(f"helper_source_unavailable:{name}") from None
                if not isinstance(helper, ast.FunctionDef):
                    raise Unsupported(f"helper_source_unavailable:{name}")
            else:
                continue
            if depth >= 16:
                raise Unsupported(f"helper_depth_exceeded:{name}")
            helper.name = name
            module.body.append(helper)
            pending.append((callee, helper, depth + 1))
    return module


def analyze_tuner(tuner, all_args, configs, environment):
    """Resolve callable bindings and evaluate only config-independent heuristics."""
    from triton.runtime.autotuner import Heuristics
    from triton.runtime.jit import JITFunction
    fn, bound = tuner.fn, dict(all_args)
    variable = set().union(*(set(c.kwargs) for c in configs)) - bound.keys()
    while not hasattr(fn, "parse"):
        if isinstance(fn, Heuristics):
            for key, heuristic in fn.values.items():
                probe = _TrackedArgs(bound, variable)
                try:
                    value = heuristic(probe)
                except (KeyError, TypeError, ValueError, AttributeError):
                    return AnalysisResult(None, CoarseFeatures(), ("heuristic_not_statically_bound",))
                if probe.depends:
                    return AnalysisResult(None, CoarseFeatures(), ("config_dependent_heuristic",))
                bound[key] = value
        if not hasattr(fn, "fn"):
            return AnalysisResult(None, CoarseFeatures(), ("unknown_kernel_wrapper",))
        fn = fn.fn
    parsed = fn.parse()
    name = tuner.base_fn.__name__
    if isinstance(fn, JITFunction):
        try:
            module = _jit_module(fn, parsed)
        except Unsupported as exc:
            return AnalysisResult(None, CoarseFeatures(), (str(exc),))
    else:
        _, module, name, _ = tuner._build_cv_parse_ast_context(parsed, name)
        if module is None and isinstance(parsed, ast.Module):
            module = parsed
    kernel_ref = f"{tuner.base_fn.__module__}.{name}:{fn.cache_key}"
    return describe_call(module, name, bound, configs, environment=environment, kernel_ref=kernel_ref)


def validate_candidates(descriptor, configs, bound):
    """Proven target bounds; resource validity remains a native compile check."""
    result = []
    for config in configs:
        values = {**config.kwargs, **bound}
        valid = True
        for parameter, kind, value in descriptor.constraints:
            tile = values.get(parameter)
            if type(tile) is not int or tile <= 0:
                valid = False
            elif kind == "divides" and value % tile:
                valid = False
            elif kind == "covers" and tile < value:
                valid = False
            elif kind == "equals" and tile != value:
                valid = False
            elif kind in {"grid_covers", "grid_exact"}:
                grid = bound.get("grid")
                try:
                    if callable(grid):
                        grid = grid({**config.all_kwargs(), **bound})
                    valid &= (isinstance(grid, (tuple, list)) and bool(grid)
                              and type(grid[0]) is int and grid[0] * tile >= value
                              and all(v == 1 for v in grid[1:]))
                    if valid and kind == "grid_exact":
                        valid = (len(grid) <= 3 and grid[0] == (value + tile - 1) // tile
                                 and all(type(v) is int for v in grid[1:]))
                except (KeyError, TypeError, ValueError):
                    valid = False
            elif kind not in {"divides", "covers", "equals", "grid_covers", "grid_exact"}:
                valid = False
        if valid:
            result.append(config)
    return result


def _recoverable(tuner, exc, configs):
    from triton.compiler.errors import CompileTimeAssertionFailure, MLIRCompilationError
    from triton.runtime.errors import OutOfResources
    if isinstance(exc, (CompileTimeAssertionFailure, MLIRCompilationError, OutOfResources)):
        return True
    if not isinstance(exc, RuntimeError):
        return False
    if not str(exc).startswith(("No valid triton configs.", "All triton configs are cached compile failures.")):
        return False
    failed = list(getattr(tuner, "_compile_failed_configs", ())) + list(getattr(tuner, "_cached_compile_failed_configs", ()))
    return bool(configs) and all(c in failed for c in configs)


def execute(tuner, args, kwargs, request):
    start = time.perf_counter()
    event = {"kernel": tuner.base_fn.__name__, "mode": request.mode, "policy": request.policy.value,
             "cache": None, "fallback": None, "reused": False, "record": None,
             "analysis_ms": 0.0, "recommendation_ms": 0.0, "attempted": 0}
    descriptor = None
    parents = ()
    actual_search = "full"
    try:
        key = tuner.generate_key_and_configs(*args, **kwargs)
        all_args = {**tuner.nargs, **kwargs}
        fast_key = (result_namespace(request, kwargs), key)
        if key in tuner.cache:
            event["cache"] = "full_memory"
            return tuner._run_autotune_native(*args, _reuse_prepared={"key": key, "configs": ()}, **kwargs)
        if request.mode == "fast" and fast_key in tuner.cache:
            event["cache"] = "fast_memory"
            return tuner._run_autotune_native(*args, _reuse_prepared={"key": fast_key, "configs": ()}, **kwargs)
        original_configs = tuner.configs
        native = tuner.prune_configs(kwargs)
        event["native_candidates"] = len(native)
        if _disk_hit(tuner, key, native):
            event["cache"] = "full_disk"
            return tuner._run_autotune_native(*args, _reuse_prepared={"key": key, "configs": native}, **kwargs)
        if request.mode == "fast" and _disk_hit(tuner, fast_key, native):
            event["cache"] = "fast_disk"
            return tuner._run_autotune_native(*args, _reuse_prepared={"key": fast_key, "configs": native}, **kwargs)
        event["cache"] = "miss"
        if len(native) == 1:
            event["fallback"] = "native_single_candidate"
            return tuner._run_autotune_native(*args, _reuse_prepared={"key": key, "configs": native}, **kwargs)
        t = time.perf_counter()
        environment = request.environment if request.environment is not None else environment_identity()
        fixed_options = {name: kwargs[name] for name in ("compile_mode", "enable_graph_optimize", "enable_fp_fusion")
                         if name in kwargs}
        environment = tuple(environment) + (json.dumps(fixed_options, sort_keys=True),)
        if tuner.enable_ubtuner or any(c.ir_override for c in native):
            event["diagnostics"] = ["unsupported_ubtuner_or_ir_override"]
        else:
            analysis = analyze_tuner(tuner, all_args, native, environment)
            descriptor = analysis.descriptor
            event["diagnostics"] = analysis.diagnostics
            event["features"] = vars(analysis.features)
        event["analysis_ms"] = (time.perf_counter() - t) * 1000
        chosen, selected_key = native, key
        if request.mode == "fast":
            event["fallback"] = "unsupported_description" if descriptor is None else "no_history"
            if descriptor is not None:
                t = time.perf_counter()
                proposals, stats = recommend(descriptor, request.store.snapshot(), request)
                event.update(stats)
                event["proposals"] = proposals
                if proposals:
                    candidates = expand_candidates([p["bindings"] for p in proposals], native,
                                                   fixed={k: v for k, v in all_args.items() if k in tuner.arg_names})
                    candidates = validate_candidates(descriptor, candidates, all_args)
                    # Target pruning may inspect combinations; preserve its semantics.
                    try:
                        tuner.configs = candidates
                        if candidates:
                            from triton.runtime.errors import AutotunerError
                            try:
                                candidates = tuner.prune_configs(kwargs)
                            except AutotunerError as exc:
                                if "No valid autotuner configs after pruning" not in str(exc):
                                    raise
                                candidates = []
                    finally:
                        tuner.configs = original_configs
                    if candidates:
                        # This mode is for reducing search work. Larger/equal
                        # sets fall back regardless of native-list membership.
                        if len(candidates) >= len(native):
                            event["fallback"] = "no_candidate_reduction"
                        else:
                            chosen, selected_key = candidates, fast_key
                            parents = tuple(p["record"] for p in proposals)
                            actual_search = "fast"
                            event["fallback"] = None
                    else:
                        event["fallback"] = "no_legal_candidate"
                event["recommendation_ms"] = (time.perf_counter() - t) * 1000
        event["selected_candidates"] = [dict(c.kwargs) for c in chosen]
        event["attempted"] = len(chosen)
        try:
            result = tuner._run_autotune_native(*args, _reuse_prepared={
                "key": selected_key, "configs": chosen, "cache_configs": native}, **kwargs)
        except Exception as exc:
            if actual_search != "fast" or not _recoverable(tuner, exc, chosen):
                raise
            event["fallback"] = "all_recommended_compile_failed"
            event["recommendation_error"] = str(exc)[:1000]
            event["attempted"] += len(native)
            actual_search, parents = "full", ()
            result = tuner._run_autotune_native(*args, _reuse_prepared={"key": key, "configs": native}, **kwargs)
        info = tuner._reuse_search_info
        event["reused"] = actual_search == "fast"
        event["search"] = actual_search
        event["winner"] = dict(tuner.best_config.kwargs)
        event["benchmarked"] = info["did_benchmark"]
        if descriptor is not None and info["did_benchmark"]:
            timings = tuner.configs_timings
            if actual_search == "full" and any(kind == "grid_exact" for _, kind, _ in descriptor.constraints):
                # Native search may also benchmark configs that cover only part
                # of the modeled tensor. Never export those timings as experience.
                timings = {cfg: timings[cfg] for cfg in validate_candidates(descriptor, timings, all_args)}
            event["record"] = request.store.record(descriptor, timings, search=actual_search,
                                                   attempted=info["attempted"], parents=parents, keep=request.keep,
                                                   operator_name=request.operator_name)
        return result
    except Exception as exc:
        event["error"] = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        tuner.nargs = None
        event["total_ms"] = (time.perf_counter() - start) * 1000
        if hasattr(tuner, "best_config") and "error" not in event:
            event.setdefault("winner", dict(tuner.best_config.kwargs))
        tuner.last_reuse_event = event
        if request.observer is not None:
            request.observer(event)
