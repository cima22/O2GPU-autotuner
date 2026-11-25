import pytest
from optuna.trial import TrialState

from O2GPU_autotuner.step_tuner import StepTuner
from conftest import FakeBackend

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
    lim = t.backend.GPUlimits
    for _ in range(40):
        sample(t)
        bs = t.params["K"]["block_size"]
        bpsm = t.params["K"]["blocks_per_sm"]
        assert bs % warp == 0 and warp <= bs <= lim["max_threads_per_block"]
        max_bpsm = min(lim["max_threads_per_sm"] // bs, lim["max_blocks_per_sm"])
        assert 0 <= bpsm <= max_bpsm
        assert t.trial.user_attrs == {"K_block_size": bs, "K_blocks_per_sm": bpsm, "K_max_bpsm": max_bpsm}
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
        assert t.get_kernel_names() == ["K"]
        assert set(t.get_flat_params()) == {"PAR_A", "PAR_B", "PAR_C", "K"}
        t.tell(1.0)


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
    assert t.cache_block_size_limit["K"] == 256 - t.backend.warpSize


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
    for v in (3.0, 1.0, 2.0):
        sample(t)
        t.tell(v)
    assert (tmp_path / "step.db").exists()
    resumed = tuner(tmp_path, {"K": RANGE}, storage="sqlite")
    assert len(resumed.study.trials) == 3 and resumed.best_trial.value == 1.0
