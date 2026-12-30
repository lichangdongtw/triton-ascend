"""Native search lifecycle with deterministic CPU benchmark/launch doubles."""
import ast
import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import triton
import triton.language as tl
from triton import Config
from triton.backends.ascend.runtime.autotuner import AutoTilingTuner
from triton.backends.ascend.runtime.fast_tuning import ExperienceStore, tuning_session
from triton.backends.ascend.runtime.fast_tuning.store import descriptor_from_dict, fingerprint


DSL = (Path(__file__).parent / "fixtures" / "reuse_pointwise.py").read_text()
ENV = ("950PR", "56", "test-compiler")


class FakeTuner:
    _run_autotune = AutoTilingTuner._run_autotune
    _run_autotune_native = AutoTilingTuner._run_autotune_native
    _inject_grid_num_tiles = staticmethod(AutoTilingTuner._inject_grid_num_tiles)

    def __init__(self, name, *, configs=(1024, 2048, 4096, 8192), winner=4096, disk=None, fail=()):
        self.base_fn = SimpleNamespace(__name__=name, __module__="fixture")
        self.fn = SimpleNamespace(parse=lambda: ast.parse(DSL), cache_key=name,
                                  run=lambda *a, **kw: kw["BLOCK_SIZE"])
        self.arg_names = ["x", "y", "n_elements", "BLOCK_SIZE"]
        self.keys = ["n_elements"]
        self.configs = [Config({"BLOCK_SIZE": n}) for n in configs]
        self.cache = {}
        self.cache_results = disk is not None
        self.disk = {} if disk is None else disk
        self._user_config_diagnostics = None
        self.enable_ubtuner = False
        self.auto_profile_dir = None
        self.user_specified_multibuffer_mode = None
        self.pre_hook = lambda args, reset_only=False: None
        self._record_user_timings = lambda timings: None
        self._record_user_config = lambda *a, **k: None
        self.winner = winner
        self.bench_calls = []
        self.fail = set(fail)
        self.configs_timings = {}

    def generate_key_and_configs(self, *args, **kwargs):
        self.nargs = dict(zip(self.arg_names, args))
        return (self.nargs["n_elements"], str(self.nargs["x"].dtype), ("compile_mode", "auto"))

    def prune_configs(self, kwargs):
        return list(self.configs)

    def _build_cv_parse_ast_context(self, parsed, name):
        return None, parsed, name, "fixture"

    def _batch_bench(self, *args, configs, **kwargs):
        self.bench_calls.append([c.kwargs["BLOCK_SIZE"] for c in configs])
        self._compile_failed_configs = [c for c in configs if c.kwargs["BLOCK_SIZE"] in self.fail]
        good = [c for c in configs if c not in self._compile_failed_configs]
        if not good:
            raise RuntimeError("No valid triton configs. fixture compile failures")
        return {c: [1.0 + abs(c.kwargs["BLOCK_SIZE"] - self.winner) / 10000] * 3 for c in good}

    def check_disk_cache(self, key, configs, benchmark):
        storage_key = self.base_fn.__name__, key, tuple(c.kwargs["BLOCK_SIZE"] for c in configs)
        if storage_key in self.disk:
            self.configs_timings = self.disk[storage_key]
            self.cache[key] = min(self.configs_timings, key=self.configs_timings.get)
            return True
        benchmark()
        self.disk[storage_key] = self.configs_timings
        return False


def args():
    return torch.empty(16384, dtype=torch.bfloat16), torch.empty(16384, dtype=torch.bfloat16), 16384


def seed(store, **kwargs):
    source = FakeTuner("_silu_fwd_flatten_kernel", **kwargs)
    with tuning_session(store, mode="collect", environment=ENV):
        source._run_autotune(*args())
    return source


def test_full_collection_persists_and_recommends_to_other_kernel(tmp_path):
    path = tmp_path / "experience.json"
    store = ExperienceStore(path)
    seed(store)
    restored = ExperienceStore(path)
    assert len(restored.records) == 1
    r = restored.records[0]
    assert r["search"] == {"mode": "full", "attempted": 4, "successful": 4}
    assert r["description_id"] == fingerprint(descriptor_from_dict(r["description"]))
    target = FakeTuner("_gelu_fwd_kernel")
    with tuning_session(restored, environment=ENV):
        assert target._run_autotune(*args()) == 4096
    assert len(target.bench_calls[0]) == 2
    assert target.last_reuse_event["reused"]
    assert restored.records[-1]["search"]["mode"] == "fast"
    assert restored.records[-1]["parents"] == [r["id"]]


@pytest.mark.parametrize("grid,valid", [((4,), [4096]), ((3,), [])])
def test_collection_filters_source_configs_by_launch_coverage(monkeypatch, grid, valid):
    from triton.backends.ascend.runtime.fast_tuning import runtime

    original = runtime.analyze_tuner

    def with_direct_row_grid(*args):
        analysis = original(*args)
        desc = replace(analysis.descriptor, constraints=(("BLOCK_SIZE", "grid_exact", 16384),))
        return replace(analysis, descriptor=desc)

    monkeypatch.setattr(runtime, "analyze_tuner", with_direct_row_grid)
    store = ExperienceStore()
    source = FakeTuner("_silu_fwd_flatten_kernel")
    with tuning_session(store, mode="collect", environment=ENV):
        source._run_autotune(*args(), grid=grid)
    assert len(source.bench_calls[0]) == 4
    assert [c["kwargs"]["BLOCK_SIZE"] for rec in store.snapshot() for c in rec["configs"]] == valid


def test_empty_library_falls_back_and_accumulates():
    store = ExperienceStore()
    target = FakeTuner("_gelu_fwd_kernel")
    with tuning_session(store, environment=ENV):
        target._run_autotune(*args())
    assert target.last_reuse_event["fallback"] == "no_history"
    assert len(target.bench_calls[0]) == 4
    assert store.records[0]["search"]["mode"] == "full"


def test_row_major_accesses_survive_collection_reload_and_target_selection(tmp_path):
    def tuner(name):
        obj = FakeTuner(name, configs=(64, 128, 256, 512), winner=128)
        obj.fn.parse = lambda: ast.parse(f"""
def {name}(x, y, n_elements, width: tl.constexpr, xs, ys, BLOCK_SIZE: tl.constexpr):
    i = tl.program_id(0) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    row = i // width
    col = i % width
    v = tl.load(x + row * xs + col, mask=i < n_elements, other=0.)
    tl.store(y + col + row * ys, v * 2., mask=i < n_elements)
""")
        return obj

    x = torch.empty(5, 136)[:, :129]
    y = torch.empty(5, 142)[:, :129]
    launch = dict(width=129, xs=136, ys=142, grid=lambda m: (triton.cdiv(m["n_elements"], m["BLOCK_SIZE"]),))
    path = tmp_path / "history.json"
    source = tuner("first")
    with tuning_session(ExperienceStore(path), mode="collect", environment=ENV, operator_name="first"):
        source._run_autotune(x, y, 645, **launch)
    target = tuner("second")
    with tuning_session(ExperienceStore(path), environment=ENV, operator_name="second", source_scope="other_operators"):
        assert target._run_autotune(x, y, 645, **launch) == 128
    assert target.last_reuse_event["reused"] and len(target.bench_calls[0]) == 2
    assert target.last_reuse_event["sources"][0]["operators"] == ["first"]
    mismatch = tuner("third")
    with tuning_session(ExperienceStore(path), environment=ENV, operator_name="third", source_scope="other_operators"):
        mismatch._run_autotune(torch.empty(5, 140)[:, :129], y, 645, **dict(launch, xs=140))
    assert not mismatch.last_reuse_event["reused"] and len(mismatch.bench_calls[0]) == 4


def test_other_operator_scope_and_shared_kernel_are_distinct_from_kernel_identity():
    store = ExperienceStore()
    source = FakeTuner("_silu_fwd_flatten_kernel")
    with tuning_session(store, mode="collect", environment=ENV, operator_name="op_a"):
        source._run_autotune(*args())
    same = FakeTuner("_gelu_fwd_kernel")
    with tuning_session(store, environment=ENV, operator_name="op_a", source_scope="other_operators"):
        same._run_autotune(*args())
    assert not same.last_reuse_event["reused"]
    shared = FakeTuner("_silu_fwd_flatten_kernel")
    with tuning_session(store, environment=ENV, operator_name="op_b", source_scope="other_operators"):
        shared._run_autotune(*args())
    assert shared.last_reuse_event["reused"]
    assert shared.last_reuse_event["sources"][0]["operators"] == ["op_a"]


def test_invalid_file_shape_and_failed_persistence_stay_bounded(tmp_path):
    path = tmp_path / "history.json"
    path.write_text("[]")
    with pytest.warns(UserWarning, match="Invalid"):
        assert ExperienceStore(path).snapshot() == []
    directory = tmp_path / "cannot_replace_directory"
    directory.mkdir()
    with pytest.warns(UserWarning):
        store = ExperienceStore(directory, max_bytes=100)
        seed(store)
    assert store.records == []


def test_fast_result_cannot_replace_native_full_result():
    store = ExperienceStore()
    seed(store, winner=1024)
    target = FakeTuner("_gelu_fwd_kernel")
    with tuning_session(store, environment=ENV):
        assert target._run_autotune(*args()) == 2048
    assert len(target.bench_calls) == 1
    assert target._run_autotune(*args()) == 4096
    assert len(target.bench_calls) == 2


def test_full_memory_and_disk_results_serve_fast_requests_without_new_history():
    store, disk = ExperienceStore(), {}
    first = FakeTuner("_gelu_fwd_kernel", disk=disk)
    first._run_autotune(*args())
    with tuning_session(store, environment=ENV):
        first._run_autotune(*args())
    assert first.last_reuse_event["cache"] == "full_memory"
    other = FakeTuner("_gelu_fwd_kernel", disk=disk)
    with tuning_session(store, environment=ENV):
        other._run_autotune(*args())
    assert other.last_reuse_event["cache"] == "full_disk"
    assert not other.bench_calls
    assert not store.records


def test_fast_disk_namespace_is_separate_and_does_not_require_live_source_records():
    store, disk = ExperienceStore(), {}
    seed(store, winner=1024)
    target = FakeTuner("_gelu_fwd_kernel", disk=disk)
    with tuning_session(store, environment=ENV):
        assert target._run_autotune(*args()) == 2048
    other = FakeTuner("_gelu_fwd_kernel", disk=disk)
    with tuning_session(ExperienceStore(), environment=ENV):
        assert other._run_autotune(*args()) == 2048
    assert other.last_reuse_event["cache"] == "fast_disk"
    assert not other.bench_calls
    assert other._run_autotune(*args()) == 4096
    assert len(other.bench_calls) == 1


def test_all_recommendations_failed_returns_to_native_search():
    store = ExperienceStore()
    seed(store, configs=(16384, 32768), winner=16384)
    target = FakeTuner("_gelu_fwd_kernel", fail=(16384, 32768))
    with tuning_session(store, environment=ENV):
        assert target._run_autotune(*args()) == 4096
    assert target.bench_calls == [[16384, 32768], [1024, 2048, 4096, 8192]]
    assert target.last_reuse_event["fallback"] == "all_recommended_compile_failed"
    assert not target.last_reuse_event["reused"]
    assert store.records[-1]["search"]["mode"] == "full"


def test_non_compile_failure_is_not_hidden_as_fallback():
    store = ExperienceStore()
    seed(store)
    target = FakeTuner("_gelu_fwd_kernel")
    def fail(*a, **k):
        raise RuntimeError("device execution failed")
    target._batch_bench = fail
    with tuning_session(store, environment=ENV), pytest.raises(RuntimeError, match="device execution failed"):
        target._run_autotune(*args())
    assert len(store.records) == 1


def test_single_direct_and_result_cache_hits_do_not_become_measurements():
    store = ExperienceStore()
    target = FakeTuner("_gelu_fwd_kernel", configs=(1024,))
    with tuning_session(store, mode="collect", environment=ENV):
        assert target._run_autotune(*args()) == 1024
        target._run_autotune(*args())
    assert not target.bench_calls
    assert not store.records


def test_store_bound_and_corrupt_file(tmp_path):
    path = tmp_path / "library.json"
    store = ExperienceStore(path, max_records=1)
    seed(store)
    seed(store)
    assert len(store.records) == len(json.loads(path.read_text())["records"]) == 1
    path.write_text("not json")
    with pytest.warns(UserWarning):
        assert ExperienceStore(path).records == []


def test_context_is_opt_in_and_restored_after_exception():
    from triton.backends.ascend.runtime.fast_tuning.context import current_request
    assert current_request() is None
    with pytest.raises(ValueError), tuning_session(ExperienceStore()):
        assert current_request() is not None
        raise ValueError("test")
    assert current_request() is None


@triton.jit
def _cache_fixture(x, B: tl.constexpr):
    offsets = tl.arange(0, B)
    value = tl.load(x + offsets)
    tl.store(x + offsets, value)


def test_outer_libentry_separates_fast_and_full_namespaces():
    from triton.runtime.libentry import LibEntry
    entry = LibEntry.__new__(LibEntry)
    entry.fn = SimpleNamespace(fn=_cache_fixture, _tuning_cache_namespace=AutoTilingTuner._tuning_cache_namespace)
    base = ("same-call",)
    assert entry._execution_cache_key(base, {}) == base
    with tuning_session(ExperienceStore(), mode="collect"):
        assert entry._execution_cache_key(base, {}) == base
    with tuning_session(ExperienceStore()):
        fast = entry._execution_cache_key(base, {})
        assert fast != base
        assert entry._execution_cache_key(base, {}, {fast: "older-fast"}) == fast
        assert entry._execution_cache_key(base, {}, {base: "full", fast: "older-fast"}) == base
        assert entry._execution_cache_key(base, {"enable_graph_optimize": False}) != fast
    with tuning_session(ExperienceStore(), recommendations=1):
        assert entry._execution_cache_key(base, {}) != fast
    assert entry._execution_cache_key(base, {}) == base


def test_single_native_candidate_is_not_expanded_by_fast_mode():
    store = ExperienceStore()
    seed(store)
    target = FakeTuner("_gelu_fwd_kernel", configs=(1024,))
    with tuning_session(store, environment=ENV):
        assert target._run_autotune(*args()) == 1024
    assert target.last_reuse_event["fallback"] == "native_single_candidate"
    assert not target.bench_calls
