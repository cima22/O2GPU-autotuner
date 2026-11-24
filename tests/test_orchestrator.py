"""Failure paths of one tuning iteration. None of them may stop the tuning loop."""
import math

import pytest
from optuna.trial import TrialState

from O2GPU_autotuner.orchestrator import Orchestrator
from O2GPU_autotuner.step_tuner import StepTuner
from conftest import FakeBackend

SPACES = {
    "tracklet": {"TrackletConstructor": {"block_size": {"type": "range", "min": 1, "max_value": "max_block_size", "step": 1}},
                 "PAR_X": {"type": "values", "values": [2, 4]}},
    "merger": {"GMMergerCollect": {"block_size": {"type": "values", "values": [64, 128]}}},
}


@pytest.fixture
def setup(tmp_path):
    be = FakeBackend()
    tuners = {n: StepTuner(n, s, be, str(tmp_path), startup=1, storage=None) for n, s in SPACES.items()}
    return Orchestrator(str(tmp_path), tuners, be, "hdr.h"), tuners, be


def last(tuners, name):
    t = tuners[name].study.trials[-1]
    return t.state, t.value


def test_happy_path(setup):
    orch, tuners, be = setup
    orch.run_iteration()
    assert last(tuners, "tracklet") == (TrialState.COMPLETE, 1.0)
    assert last(tuners, "merger") == (TrialState.COMPLETE, 1.0)
    assert be.benchmarks == 1
    assert set(be.compiled_configs[-1]) == {"TrackletConstructor", "PAR_X", "GMMergerCollect"}


def test_partial_rtc_failure_retries_without_bad_step(setup):
    orch, tuners, be = setup
    be.rtc_plan = [RuntimeError("ptxas"), None]
    be.detect = {"TrackletConstructor"}
    orch.run_iteration()
    assert last(tuners, "tracklet")[1] == math.inf
    assert last(tuners, "merger") == (TrialState.COMPLETE, 1.0)
    assert be.benchmarks == 1
    assert set(be.compiled_configs[-1]) == {"GMMergerCollect"}
    assert "TrackletConstructor" in tuners["tracklet"].cache_block_size_limit


def test_unattributable_rtc_failure_skips_benchmark(setup):
    orch, tuners, be = setup
    be.rtc_plan = [RuntimeError("?")]
    orch.run_iteration()
    assert be.benchmarks == 0
    assert last(tuners, "tracklet")[1] == math.inf and last(tuners, "merger")[1] == math.inf


def test_rtc_retry_failure_skips_benchmark(setup):
    orch, tuners, be = setup
    be.rtc_plan = [RuntimeError("a"), RuntimeError("b")]
    be.detect = {"TrackletConstructor"}
    orch.run_iteration()
    assert be.benchmarks == 0
    assert last(tuners, "tracklet")[1] == math.inf and last(tuners, "merger")[1] == math.inf


def test_timeout_is_handled_like_failure(setup):
    orch, tuners, be = setup
    be.rtc_plan = [TimeoutError("stalled")]
    orch.run_iteration()
    assert be.benchmarks == 0 and last(tuners, "merger")[1] == math.inf


def test_benchmark_crash(setup):
    # Used to call study.tell(trial, None): ValueError on Optuna 2.x, silent FAIL on 4.x.
    orch, tuners, be = setup
    be.bench_fail = True
    orch.run_iteration()
    assert last(tuners, "tracklet") == (TrialState.COMPLETE, math.inf)
    assert last(tuners, "merger") == (TrialState.COMPLETE, math.inf)


def test_exhausted_space_prunes_only_that_step(setup):
    # TrialPruned used to escape the ask/tell loop and stop the run.
    orch, tuners, be = setup
    tuners["merger"].cache_block_size_limit["GMMergerCollect"] = 32
    orch.run_iteration()
    assert last(tuners, "merger")[0] == TrialState.PRUNED
    assert last(tuners, "tracklet") == (TrialState.COMPLETE, 1.0)
    assert "GMMergerCollect" not in be.compiled_configs[-1]


def test_all_steps_pruned_skips_rtc_and_benchmark(setup):
    orch, tuners, be = setup
    tuners["merger"].cache_block_size_limit["GMMergerCollect"] = 32
    tuners["tracklet"].cache_block_size_limit["TrackletConstructor"] = 16
    orch.run_iteration()
    assert ("rtc",) not in be.calls and be.benchmarks == 0
    assert last(tuners, "merger")[0] == TrialState.PRUNED and last(tuners, "tracklet")[0] == TrialState.PRUNED


def test_nan_timing_reported_as_inf(setup):
    orch, tuners, be = setup
    be.step_value = float("nan")
    orch.run_iteration()
    assert last(tuners, "tracklet") == (TrialState.COMPLETE, math.inf)


def test_recovers_after_failures(setup):
    orch, tuners, be = setup
    be.bench_fail = True
    orch.run_iteration()
    be.bench_fail = False
    be.rtc_plan = [RuntimeError("?")]
    orch.run_iteration()
    orch.run_iteration()
    assert last(tuners, "tracklet") == (TrialState.COMPLETE, 1.0)
    assert last(tuners, "merger") == (TrialState.COMPLETE, 1.0)
    assert all(not t.bad_iteration for t in tuners.values())
    assert len(tuners["tracklet"].study.trials) == 3


def test_log_written(setup, tmp_path):
    orch, _, be = setup
    be.bench_fail = True
    orch.run_iteration()
    log = (tmp_path / "tune.log").read_text()
    assert "Benchmark failed" in log


def test_unattributable_rtc_failure_shows_log_tail(setup, tmp_path):
    # Regression: tune.log said only "return code -6"; the reason (wrong parameter header) was in rtc.log.
    orch, tuners, be = setup
    (tmp_path / "rtc.log").write_text("AMD_EUS_PER_CU not set in the parameters provided for the AMD GPU\n"
                                      "terminate called after throwing an instance of 'std::exception'\n")
    be.rtc_plan = [RuntimeError("Benchmark crashed with return code -6")]
    be.detect = set()
    orch.run_iteration()
    log = (tmp_path / "tune.log").read_text()
    assert "Last lines of rtc.log" in log and "AMD_EUS_PER_CU not set" in log
