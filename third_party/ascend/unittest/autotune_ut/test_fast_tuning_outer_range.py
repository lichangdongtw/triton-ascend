"""CPU coverage for optional outer-length reuse and native cache lifecycle."""
from dataclasses import replace

import pytest
import torch
import torch_npu
from triton import Config
from triton.backends.ascend.runtime.autotuner import AutoTilingTuner
from triton.backends.ascend.runtime.fast_tuning import ExperienceStore, MatchPolicy, tuning_session
from triton.backends.ascend.runtime.fast_tuning.context import TuningRequest, result_namespace
from triton.backends.ascend.runtime.fast_tuning.matching import match, expand_candidates
from triton.backends.ascend.runtime.fast_tuning.outer_range import match_outer_range
from triton.backends.ascend.runtime.fast_tuning.recommendation import recommend
from triton.backends.ascend.runtime.fast_tuning.runtime import validate_candidates
from triton.backends.ascend.runtime.fast_tuning.store import fingerprint

from test_fast_tuning_pointwise import successful, SILU, GELU
from test_fast_tuning_rows import ok
from test_fast_tuning_runtime import FakeTuner, ENV, _cache_fixture


@pytest.fixture(autouse=True)
def no_device():
    assert not torch.npu.is_initialized()
    yield
    assert not torch.npu.is_initialized()


@pytest.mark.parametrize("value", [True, False, 0, -1, .5, float("nan"), float("inf"), "2", ()])
def test_invalid_ratio_rejected(value):
    with pytest.raises(ValueError, match="max_outer_ratio"):
        TuningRequest(ExperienceStore(), max_outer_ratio=value)


def test_ratio_boundary_and_independent_descriptions():
    source, target = successful(SILU, n=16384), successful(GELU, n=8192)
    before = fingerprint(source), fingerprint(target)
    assert not match(source, target).matched
    assert not match_outer_range(source, target, MatchPolicy.STRICT, 1.99).matched
    result = match_outer_range(source, target, MatchPolicy.STRICT, 2)
    assert result.parameter_map == (("BLOCK_SIZE", "BLOCK_SIZE"),)
    assert match_outer_range(target, source, MatchPolicy.STRICT, 2).matched
    assert before == (fingerprint(source), fingerprint(target))


def test_dtype_and_environment_rules_still_apply():
    source, target = successful(SILU), successful(GELU, n=8192, dtype="float16")
    assert not match_outer_range(source, target, MatchPolicy.STRICT, 2).matched
    assert match_outer_range(source, target, MatchPolicy.DTYPE_RELAXED, 2).matched
    assert not match_outer_range(replace(source, environment=("other",)), target, MatchPolicy.DTYPE_RELAXED, 2).matched


def test_padding_unknown_and_ambiguous_actions_are_not_erased():
    source, target = successful(SILU), successful(GELU, n=8192)
    altered = replace(source.accesses[0], element_steps=(2,))
    assert not match_outer_range(replace(source, accesses=(altered, *source.accesses[1:])), target, MatchPolicy.STRICT, 2).matched
    parameter = source.parameters[0]
    unknown = replace(parameter, complete=False)
    assert not match_outer_range(replace(source, parameters=(unknown,)), target, MatchPolicy.STRICT, 2).matched
    duplicate = replace(parameter, name="ANOTHER_TILE")
    assert not match_outer_range(replace(source, parameters=(parameter, duplicate)), target, MatchPolicy.STRICT, 2).matched
    scaled = replace(next(iter(parameter.actions)), relation="scaled")
    assert not match_outer_range(replace(source, parameters=(replace(parameter, actions=frozenset({scaled})),)),
                                target, MatchPolicy.STRICT, 2).matched
    indirect = replace(source.features, addressing="indirect")
    assert not match_outer_range(replace(source, features=indirect), target, MatchPolicy.STRICT, 2).matched


def test_two_dimensional_rows_and_reduction_length():
    source, _, _ = ok("dq", m=64, n=4096)
    target, _, _ = ok("rms", m=32, n=4096)
    result = match_outer_range(source, target, MatchPolicy.DTYPE_RELAXED, 2)
    assert result.parameter_map == (("BLOCK_SIZE_N", "BLOCK_SIZE_N"),)
    changed_inner, _, _ = ok("rms", m=32, n=8192)
    assert match_outer_range(source, changed_inner, MatchPolicy.DTYPE_RELAXED, 2).reason == "inner_extent"
    different_dependency, _, _ = ok("gelu", m=32, n=4096)
    assert not match_outer_range(source, different_dependency, MatchPolicy.DTYPE_RELAXED, 2).matched


def test_candidate_validation_uses_real_target_extent():
    source, _, _ = ok("silu", m=64, n=4096)
    target, bound, templates = ok("gelu", m=32, n=4096)
    assert match_outer_range(source, target, MatchPolicy.STRICT, 2).matched
    # Use an unmasked SiLU target so the actual 32-row divisibility rule applies.
    target, bound, templates = ok("silu", m=32, n=4096)
    assert match_outer_range(source, target, MatchPolicy.STRICT, 2).matched
    candidates = expand_candidates([{"BLOCK_SIZE_M": 64}], templates)
    assert not validate_candidates(target, candidates, bound)
    assert target.domain == (32, 4096)


def add_record(store, descriptor, block, operator):
    return store.record(descriptor, {Config({"BLOCK_SIZE": block}): [1., 1., 1.]},
                        search="full", attempted=1, operator_name=operator)


def test_exact_source_wins_over_higher_scoring_range_source():
    store = ExperienceStore()
    exact = add_record(store, successful(SILU), 2048, "exact_source")
    add_record(store, successful(GELU, n=8192), 4096, "range_source")
    target = successful(GELU)
    request = TuningRequest(store, max_outer_ratio=2, operator_name="target", source_scope="other_operators")
    proposals, stats = recommend(target, store.snapshot(), request)
    assert [p['bindings'] for p in proposals] == [{"BLOCK_SIZE": 2048}]
    assert proposals[0]['record'] == exact
    assert stats['match_scope'] == 'exact'


def test_range_is_only_used_when_exact_recommendation_is_empty():
    store = ExperienceStore()
    add_record(store, successful(SILU), 2048, "source")
    target = successful(GELU, n=8192)
    assert not recommend(target, store.snapshot(), TuningRequest(store))[0]
    proposals, stats = recommend(target, store.snapshot(), TuningRequest(store, max_outer_ratio=2))
    assert [p['bindings'] for p in proposals] == [{"BLOCK_SIZE": 2048}]
    assert stats['match_scope'] == 'outer_range' and stats['exact_query']['eligible'] == 0


def call_args(n):
    return torch.empty(n, dtype=torch.bfloat16, device="cpu"), torch.empty(n, dtype=torch.bfloat16, device="cpu"), n


def seed_other_shape(store, *, configs=(1024, 2048, 4096, 8192), winner=1024):
    source = FakeTuner(SILU, configs=configs, winner=winner)
    with tuning_session(store, mode="collect", environment=ENV):
        source._run_autotune(*call_args(16384))
    return store.records[-1]['id']


def test_real_search_dispatch_and_true_shape_history():
    store = ExperienceStore()
    parent = seed_other_shape(store)
    target = FakeTuner(GELU)
    with tuning_session(store, environment=ENV, max_outer_ratio=2):
        assert target._run_autotune(*call_args(8192)) == 2048
    assert target.bench_calls == [[1024, 2048]]
    assert target.last_reuse_event['match_scope'] == 'outer_range'
    assert target.last_reuse_event['reused']
    assert store.records[-1]['description']['domain'] == [8192]
    assert store.records[-1]['parents'] == [parent]
    assert store.records[0]['description']['domain'] == [16384]
    with tuning_session(store, environment=ENV):
        assert target._run_autotune(*call_args(8192)) == 4096
    assert len(target.bench_calls) == 2


def test_range_disk_result_does_not_leak_to_exact_mode():
    store, disk = ExperienceStore(), {}
    seed_other_shape(store)
    first = FakeTuner(GELU, disk=disk)
    with tuning_session(store, environment=ENV, max_outer_ratio=2):
        first._run_autotune(*call_args(8192))
    cached = FakeTuner(GELU, disk=disk)
    with tuning_session(ExperienceStore(), environment=ENV, max_outer_ratio=2):
        assert cached._run_autotune(*call_args(8192)) == 2048
    assert cached.last_reuse_event['cache'] == 'fast_disk' and not cached.bench_calls
    exact = FakeTuner(GELU, disk=disk)
    with tuning_session(ExperienceStore(), environment=ENV):
        assert exact._run_autotune(*call_args(8192)) == 4096
    assert len(exact.bench_calls) == 1
    full = FakeTuner(GELU, disk=disk)
    with tuning_session(ExperienceStore(), environment=ENV, max_outer_ratio=2):
        assert full._run_autotune(*call_args(8192)) == 4096
    assert full.last_reuse_event['cache'] == 'full_disk' and not full.bench_calls


def test_range_compile_failures_keep_native_fallback():
    store = ExperienceStore()
    seed_other_shape(store, configs=(16384, 32768), winner=16384)
    target = FakeTuner(GELU, fail=(16384, 32768))
    with tuning_session(store, environment=ENV, max_outer_ratio=2):
        assert target._run_autotune(*call_args(8192)) == 4096
    assert target.bench_calls == [[16384, 32768], [1024, 2048, 4096, 8192]]
    assert target.last_reuse_event['fallback'] == 'all_recommended_compile_failed'
    assert not target.last_reuse_event['reused']
    assert store.records[-1]['search']['mode'] == 'full'


def test_namespace_and_outer_libentry_separate_range_settings():
    from types import SimpleNamespace
    from triton.runtime.libentry import LibEntry
    store = ExperienceStore()
    exact = result_namespace(TuningRequest(store), {})
    wide = result_namespace(TuningRequest(store, max_outer_ratio=2), {})
    wider = result_namespace(TuningRequest(store, max_outer_ratio=4), {})
    assert len({exact, wide, wider}) == 3
    assert wide == result_namespace(TuningRequest(store, max_outer_ratio=2.0), {})
    entry = LibEntry.__new__(LibEntry)
    entry.fn = SimpleNamespace(fn=_cache_fixture, _tuning_cache_namespace=AutoTilingTuner._tuning_cache_namespace)
    base = ('same-call',)
    with tuning_session(store):
        exact_key = entry._execution_cache_key(base, {})
    with tuning_session(store, max_outer_ratio=2):
        wide_key = entry._execution_cache_key(base, {})
        assert wide_key != exact_key
        assert entry._execution_cache_key(base, {}, {base: 'full', wide_key: 'wide'}) == base
