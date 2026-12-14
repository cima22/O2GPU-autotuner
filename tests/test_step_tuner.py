import math

import pytest
from conftest import FakeBackend
from optuna.distributions import CategoricalDistribution, IntDistribution
from optuna.trial import TrialState

from O2GPU_autotuner.step_tuner import (
    BASELINE_ATTR,
    MEASURED_ATTR,
    OWN_ATTR,
    REST_ATTR,
    TUNED_ATTR,
    StepTuner,
    closest_value,
    trial_config,
)

RANGE = {"block_size": {"type": "range", "min": 1, "max_value": "max_block_size", "step": 1}}


def tuner(tmp_path, space, vendor="nvidia", warp=32, startup=5, storage=None):
    # In-memory studies keep the suite fast; test_study_persists_and_resumes covers sqlite.
    return StepTuner("step", space, FakeBackend(vendor, warp), str(tmp_path), startup, storage=storage)


def sample(t):
    t.ask()
    t.sample_params()
    return t


@pytest.mark.parametrize("vendor, warp", [("nvidia", 32), ("amd", 64)])
def test_range_block_sizes_respect_warp_and_limits(tmp_path, vendor, warp):
    t = tuner(tmp_path, {"K": RANGE}, vendor, warp)
    lim = t.backend.limits
    for _ in range(40):
        sample(t)
        bs = t.params["K"]["block_size"]
        bpsm = t.params["K"]["blocks_per_sm"]
        assert bs % warp == 0 and warp <= bs <= lim["max_threads_per_block"]
        max_bpsm = min(lim["max_threads_per_sm"] // bs, lim["max_blocks_per_sm"])
        assert 0 <= bpsm <= max_bpsm
        assert t.trial.user_attrs == {"K_block_size": bs, "K_blocks_per_sm": bpsm}
        t.tell(1.0)


def test_range_with_numeric_max_and_step(tmp_path):
    t = tuner(tmp_path, {"K": {"block_size": {"type": "range", "min": 2, "max_value": 256, "step": 2}}})
    seen = set()
    for _ in range(40):
        seen.add(sample(t).params["K"]["block_size"])
        t.tell(1.0)
    assert seen <= {64, 128, 192, 256}


def test_values_drop_non_warp_multiples(tmp_path):
    t = tuner(tmp_path, {"K": {"block_size": {"type": "values", "values": [32, 64, 96, 128, 160, 192]}}}, "amd", 64)
    seen = set()
    for _ in range(30):
        seen.add(sample(t).params["K"]["block_size"])
        t.tell(1.0)
    assert seen <= {64, 128, 192} and len(seen) > 1


def test_single_uses_vendor_value_rounded_to_warp(tmp_path):
    space = {"K": {"block_size": {"type": "single", "values": {"nvidia": 100, "amd": 256}}}}
    assert sample(tuner(tmp_path, space)).params["K"]["block_size"] == 96
    assert sample(tuner(tmp_path, space, "amd", 64)).params["K"]["block_size"] == 256


def test_single_warp_follows_the_device(tmp_path):
    space = {"K": {"block_size": {"type": "single", "values": {"nvidia": "warp", "amd": "warp"}}}}
    for warp in (32, 64):
        assert sample(tuner(tmp_path, space, "amd", warp)).params["K"]["block_size"] == warp


def test_par_parameters(tmp_path):
    space = {
        "PAR_A": {"type": "range", "min": 2, "max": 5},
        "PAR_B": {"type": "values", "values": [0, 1]},
        "PAR_C": {"type": "block_size_range", "min": 2, "max_value": "max_block_size", "step": 2},
        "K": RANGE,
    }
    t = tuner(tmp_path, space)
    for _ in range(20):
        sample(t)
        p = t.par_params
        assert 2 <= p["PAR_A"] <= 5 and p["PAR_B"] in (0, 1)
        assert p["PAR_C"] % 64 == 0 and 64 <= p["PAR_C"] <= 1024
        assert set(t.get_flat_params()) == {"PAR_A", "PAR_B", "PAR_C", "K"}
        t.tell(1.0)
    assert t.kernels == {"krnl_GPUTPCK": "K"}   # PAR_* entries have no kernel of their own
    assert t.entry_of_kernel("krnl_GPUTPCK") == "K" and t.entry_of_kernel("krnl_GPUTPCOther") is None


def test_cache_limit_caps_block_size(tmp_path):
    t = tuner(tmp_path, {"K": RANGE})
    sample(t)
    t.params["K"]["block_size"] = 512
    t.update_cache_block_size_limit("K")
    t.tell(float("inf"))
    for _ in range(30):
        # Regression: the cap was inclusive, so a block size that had just failed to compile (TrackletSelector 704
        # on the MI50) was sampled again and failed again.
        assert sample(t).params["K"]["block_size"] < 512
        t.tell(1.0)


def test_cache_limit_keeps_minimum(tmp_path):
    t = tuner(tmp_path, {"K": RANGE})
    sample(t)
    for bs in (512, 256, 768):
        t.params["K"]["block_size"] = bs
        t.update_cache_block_size_limit("K")
    assert t.cache_block_size_limit["K"] == 256 - t.backend.warp_size


def test_cache_limit_ignores_kernel_without_block_size(tmp_path):
    t = tuner(tmp_path, {"K": RANGE})
    sample(t)
    t.update_cache_block_size_limit("not-sampled")
    assert "not-sampled" not in t.cache_block_size_limit


def test_exhausted_space_is_pruned_not_raised(tmp_path):
    t = tuner(tmp_path, {"K": {"block_size": {"type": "values", "values": [128, 256]}}, "L": RANGE})
    t.cache_block_size_limit["K"] = 64
    sample(t)
    assert t.pruned and t.bad_iteration
    assert t.params == {} and t.par_params == {}
    t.tell(123.0)
    assert t.study.trials[-1].state == TrialState.PRUNED


def test_pruned_flag_resets_on_next_ask(tmp_path):
    t = tuner(tmp_path, {"K": {"block_size": {"type": "values", "values": [128, 256]}}})
    t.cache_block_size_limit["K"] = 64
    sample(t)
    t.tell(0)
    del t.cache_block_size_limit["K"]
    sample(t)
    assert not t.pruned
    t.tell(2.0)
    assert t.study.trials[-1].state == TrialState.COMPLETE and t.study.trials[-1].value == 2.0


def test_study_persists_and_resumes(tmp_path):
    t = tuner(tmp_path, {"K": RANGE}, storage="sqlite")
    for block_size, v in ((64, 3.0), (128, 1.0), (192, 2.0)):   # distinct: a repeated one would be told a mean
        enqueue_and_tell(t, block_size, v)
    assert (tmp_path / "step.db").exists()
    resumed = tuner(tmp_path, {"K": RANGE}, storage="sqlite")
    assert len(resumed.study.trials) == 3 and resumed.study.best_trial.value == 1.0


# ---------------------------------------------------------------- baseline (trial 0: the default configuration)

MI50 = {"max_threads_per_sm": 2560, "max_threads_per_block": 1024, "max_blocks_per_sm": 24, "max_shared_per_block": 65536}
UNROLL = {"type": "values", "values": [2, 4, 8]}


def amd_tuner(tmp_path, space, **kw):
    t = tuner(tmp_path, space, "amd", 64, **kw)
    t.backend.limits = dict(MI50)
    return t


def bpsm_from_fraction(fraction, max_bpsm):
    """What _sample_kernel_bpsm makes of a fraction."""
    return min(max_bpsm, math.floor(fraction * (max_bpsm + 1)))


SHARED = {"type": "shared_memory_range", "min": 2, "max": 40, "kernel": "K", "bytes_per_thread": 12}


def test_shared_memory_par_fits_the_block_size_of_its_kernel(tmp_path):
    t = amd_tuner(tmp_path, {"PAR_S": SHARED, "K": RANGE})   # the PAR before its kernel
    seen = set()
    for _ in range(60):
        sample(t)
        bs, value = t.params["K"]["block_size"], t.par_params["PAR_S"]
        assert 2 <= value <= min(40, (65536 - 1024) // (12 * bs))
        assert trial_config(t.trial.params, t.trial.user_attrs)["PAR_S"] == value   # not the fraction
        seen.add(value)
        t.tell(1.0)
    assert max(seen) > 5   # small blocks reach values a block of 1024 cannot hold


def test_shared_memory_par_baseline_maps_back_to_its_default(tmp_path):
    t = amd_tuner(tmp_path, {"K": RANGE, "PAR_S": SHARED})
    t.set_baseline({"K": {"block_size": 960, "blocks_per_sm": 2}, "PAR_S": 4})
    t.record_baseline(1.0)
    fraction = t.study.trials[0].params["PAR_S_fraction"]
    assert 2 + math.floor(fraction * (5 - 2 + 1)) == 4   # 960 threads: at most 5


def test_baseline_is_trial_0_with_the_exact_defaults(tmp_path):
    t = amd_tuner(tmp_path, {"K": RANGE, "PAR_U": UNROLL})
    assert not t.has_baseline()
    t.set_baseline({"K": {"block_size": 448, "blocks_per_sm": 3}, "PAR_U": 2})
    assert t.get_flat_params() == {"K": {"block_size": 448, "blocks_per_sm": 3}, "PAR_U": 2}   # what gets compiled
    t.record_baseline(42.0)
    trial = t.study.trials[0]
    assert trial.number == 0 and trial.state == TrialState.COMPLETE and trial.value == 42.0
    assert trial.user_attrs == {BASELINE_ATTR: True, "K_block_size": 448, "K_blocks_per_sm": 3, "PAR_U": 2,
                                MEASURED_ATTR: 42.0}
    assert trial.params["K_block_size"] == 448 and trial.params["PAR_U"] == 2
    assert bpsm_from_fraction(trial.params["K_blocks_per_sm_fraction"], 5) == 3
    assert t.has_baseline()


@pytest.mark.parametrize("blocks", [0, 1, 4, 5])
def test_baseline_fraction_maps_back_to_its_blocks(tmp_path, blocks):
    t = amd_tuner(tmp_path, {"K": RANGE})
    t.set_baseline({"K": {"block_size": 448, "blocks_per_sm": blocks}})
    t.record_baseline(1.0)
    assert bpsm_from_fraction(t.study.trials[0].params["K_blocks_per_sm_fraction"], 5) == blocks


def test_baseline_outside_the_search_space(tmp_path):
    # O2's MI50 default 960, 8 asks for 8 blocks of 960 threads per CU (30 waves per EU), but only 2 fit (2560
    # threads, 10 waves per EU). hipcc ignores such a request, so for the sampler it is 0 (no minimum); analyze
    # gets the exact default.
    t = amd_tuner(tmp_path, {"K": RANGE, "V": {"block_size": {"type": "values", "values": [64, 128]}}, "PAR_U": UNROLL})
    t.set_baseline({"K": {"block_size": 960, "blocks_per_sm": 8}, "V": {"block_size": 256, "blocks_per_sm": 0}, "PAR_U": 3})
    t.record_baseline(1.0)
    trial = t.study.trials[0]
    assert bpsm_from_fraction(trial.params["K_blocks_per_sm_fraction"], 2) == 0
    assert (trial.user_attrs["K_block_size"], trial.user_attrs["K_blocks_per_sm"]) == (960, 8)
    assert trial.params["V_block_size"] == 128 and trial.user_attrs["V_block_size"] == 256
    assert trial.params["PAR_U"] == 2 and trial.user_attrs["PAR_U"] == 3


def test_baseline_with_single_block_size(tmp_path):
    t = amd_tuner(tmp_path, {"S": {"block_size": {"type": "single", "values": {"amd": 256, "nvidia": 128}}}})
    t.set_baseline({"S": {"block_size": 512, "blocks_per_sm": 1}})
    t.record_baseline(1.0)
    trial = t.study.trials[0]
    assert "S_block_size" not in trial.params and trial.user_attrs["S_block_size"] == 512


def test_sampling_after_baseline_uses_the_same_parameters(tmp_path):
    t = amd_tuner(tmp_path, {"K": RANGE, "J": RANGE, "PAR_U": UNROLL}, startup=2)
    t.set_baseline({"K": {"block_size": 960, "blocks_per_sm": 8}, "J": {"block_size": 64, "blocks_per_sm": 0}, "PAR_U": 2})
    t.record_baseline(10.0)
    for i in range(12):
        sample(t)
        assert set(t.trial.params) == set(t.study.trials[0].params)
        t.tell(20.0 + i)
    assert t.study.best_trial.number == 0 and t.study.best_trial.user_attrs[BASELINE_ATTR]


def test_baseline_survives_resume(tmp_path):
    t = amd_tuner(tmp_path, {"K": RANGE}, storage="sqlite")
    t.set_baseline({"K": {"block_size": 256, "blocks_per_sm": 1}})
    t.record_baseline(5.0)
    assert amd_tuner(tmp_path, {"K": RANGE}, storage="sqlite").has_baseline()


def test_closest_value():
    ints = IntDistribution(64, 1024, step=64)
    assert [closest_value(ints, v) for v in (960, 1000, 2000, 1, 100)] == [960, 1024, 1024, 64, 128]
    assert closest_value(CategoricalDistribution([2, 4, 8]), 4) == 4
    assert closest_value(CategoricalDistribution([2, 4, 8]), 7) == 8
    assert closest_value(CategoricalDistribution(["a", "b"]), "c") == "a"


def test_unknown_types_raise(tmp_path):
    t = tuner(tmp_path, {"K": {"block_size": {"type": "nope"}}})
    with pytest.raises(ValueError, match="Unknown block_size type 'nope' for K"):
        sample(t)
    t = tuner(tmp_path, {"PAR_X": {"type": "nope"}})
    with pytest.raises(ValueError, match="Unknown type 'nope' for PAR_X"):
        sample(t)


@pytest.mark.parametrize("vendor, blocks, expected", [
    ("amd", 30, 24),      # 64 x 30 = 1920 threads fit in a CU (8 waves per EU): only over the 24-blocks cap
    ("amd", 41, 0),       # 2624 threads > 2560: more waves per EU than the hardware has, ignored by hipcc
    ("nvidia", 41, 24),   # not checked on NVIDIA: the closest value
])
def test_baseline_blocks_over_the_cap(tmp_path, vendor, blocks, expected):
    t = tuner(tmp_path, {"K": RANGE}, vendor, 64)
    t.backend.limits = dict(MI50)
    t.set_baseline({"K": {"block_size": 64, "blocks_per_sm": blocks}})
    t.record_baseline(1.0)
    assert bpsm_from_fraction(t.study.trials[0].params["K_blocks_per_sm_fraction"], 24) == expected


# ---------------------------------------------------------------- timing

def test_measure_times_the_step_kernels_and_logs_the_configuration(tmp_path):
    t = tuner(tmp_path, {"TrackletConstructor": {"block_size": {"type": "values", "values": [64, 128]}}})
    t.backend.step_value, t.backend.dataset = 12.5, "ds"
    t.ask()
    t.sample_params()
    assert t.measure() == 12.5
    assert t.backend.calls[-1] == ("busy_times_ms", ["krnl_GPUTPCTrackletConstructor"])
    rows = (tmp_path / f"{t.name}_step_stats.csv").read_text().splitlines()
    assert rows[0] == "kernels_config,dataset,mean,std_dev" and rows[1].endswith(",ds,12.5,0.0")


# ---------------------------------------------------------------- repeated configurations, per-entry times

def test_trial_config_rejects_incomplete_kernel():
    with pytest.raises(RuntimeError, match="Incomplete kernel config"):
        trial_config({}, {"K_block_size": 128})


def enqueue_and_tell(t, block_size, value):
    t.study.enqueue_trial({"K_block_size": block_size, "K_blocks_per_sm_fraction": 0.0})
    sample(t)
    t.tell(value)
    return t.study.trials[-1]


def test_a_repeated_configuration_is_told_the_mean_of_its_runs(tmp_path):
    t = tuner(tmp_path, {"K": {"block_size": {"type": "values", "values": [64, 128]}}})
    first = enqueue_and_tell(t, 64, 90.0)
    enqueue_and_tell(t, 128, 95.0)
    second = enqueue_and_tell(t, 64, 110.0)
    assert (first.value, first.user_attrs[MEASURED_ATTR]) == (90.0, 90.0)
    assert (second.value, second.user_attrs[MEASURED_ATTR]) == (100.0, 110.0)
    enqueue_and_tell(t, 64, math.inf)          # a failed run is not a measurement of the configuration
    assert enqueue_and_tell(t, 64, 100.0).value == 100.0


def test_repeated_configurations_survive_a_resume(tmp_path):
    space = {"K": {"block_size": {"type": "values", "values": [64, 128]}}}
    storage = f"sqlite:///{tmp_path}/step.db"
    enqueue_and_tell(tuner(tmp_path, space, storage=storage), 64, 90.0)
    assert enqueue_and_tell(tuner(tmp_path, space, storage=storage), 64, 110.0).value == 100.0


def test_measure_records_the_run_and_the_time_of_each_entry(tmp_path):
    t = tuner(tmp_path, {"A": RANGE, "B": RANGE, "C": RANGE})
    busy = {("krnl_GPUTPCA",): 1.0, ("krnl_GPUTPCB",): 2.0, ("krnl_GPUTPCC",): float("nan"),
            ("krnl_GPUTPCB", "krnl_GPUTPCC"): 2.0, ("krnl_GPUTPCA", "krnl_GPUTPCC"): 1.0,
            ("krnl_GPUTPCA", "krnl_GPUTPCB"): 2.5, ("krnl_GPUTPCA", "krnl_GPUTPCB", "krnl_GPUTPCC"): 2.5}
    t.backend.busy = lambda dump, kernels: busy[tuple(kernels)]
    t.backend.last_run = {"run_start": 1.5, "gpu_sclk_mhz_mean": 1725.0}
    sample(t)
    assert t.measure() == 2.5
    t.tell(2.5)
    attrs = t.study.trials[-1].user_attrs
    assert attrs["run_start"] == 1.5 and attrs["gpu_sclk_mhz_mean"] == 1725.0
    assert {k: v for k, v in attrs.items() if k.startswith((OWN_ATTR, REST_ATTR))} == {
        OWN_ATTR + "A": 1.0, REST_ATTR + "A": 2.0, OWN_ATTR + "B": 2.0, REST_ATTR + "B": 1.0,
        REST_ATTR + "C": 2.5}                    # C did not run: no own time


def test_a_single_entry_step_has_no_per_entry_times(tmp_path):
    t = tuner(tmp_path, {"A": RANGE})
    sample(t)
    t.measure()
    assert not [k for k in t.measured_attrs if k.startswith((OWN_ATTR, REST_ATTR))]


# ---------------------------------------------------------------- unit dropout

VALUES = {"block_size": {"type": "values", "values": [64, 128, 256]}}
FOUR_AND_PAR = {"K0": VALUES, "K1": VALUES, "K2": VALUES, "K3": VALUES, "PAR_X": {"type": "values", "values": [1, 2, 4]}}


def entry_params(trial, entry):
    return {k: v for k, v in trial.params.items() if k == entry or k.startswith(f"{entry}_")}


def test_dropout_samples_some_entries_and_keeps_the_best_trial_for_the_others(tmp_path):
    t = StepTuner("step", FOUR_AND_PAR, FakeBackend(), str(tmp_path), startup=4, storage=None, dropout_units=2)
    for i in range(4):
        sample(t)
        assert TUNED_ATTR not in t.trial.user_attrs        # startup trials: all entries sampled
        t.tell(10.0 + i)
    for _ in range(10):
        best = t.study.best_trial
        sample(t)
        tuned = t.trial.user_attrs[TUNED_ATTR]
        assert len(tuned) == 2 and set(tuned) <= set(FOUR_AND_PAR)
        for entry in set(FOUR_AND_PAR) - set(tuned):
            assert entry_params(t.trial, entry) == entry_params(best, entry)
        t.tell(100.0)


@pytest.mark.parametrize("space, units", [(FOUR_AND_PAR, 0), (FOUR_AND_PAR, 5), ({"K0": VALUES, "K1": VALUES}, 2)])
def test_no_dropout_when_off_or_in_steps_of_few_entries(tmp_path, space, units):
    t = StepTuner("step", space, FakeBackend(), str(tmp_path), startup=2, storage=None, dropout_units=units)
    for _ in range(6):
        sample(t)
        assert TUNED_ATTR not in t.trial.user_attrs
        t.tell(1.0)


def test_dropout_samples_an_entry_whose_best_block_size_no_longer_compiles(tmp_path):
    space = {"K0": RANGE, "K1": RANGE, "K2": RANGE, "K3": RANGE}   # a cache limit narrows a range (values: not supported)
    t = StepTuner("step", space, FakeBackend(), str(tmp_path), startup=2, storage=None, dropout_units=1)
    t.study.enqueue_trial({f"K{i}_block_size": 256 for i in range(4)})
    sample(t)
    t.tell(1.0)                                            # the best trial
    sample(t)
    t.tell(5.0)
    t.cache_block_size_limit["K0"] = 128
    for _ in range(5):
        sample(t)
        assert "K0" in t.trial.user_attrs[TUNED_ATTR] and t.params["K0"]["block_size"] <= 128
        t.tell(9.0)
