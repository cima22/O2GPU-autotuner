"""Failure paths of one tuning iteration. None of them may stop the tuning loop."""
import math
import re

import pytest
from conftest import FakeBackend
from optuna.trial import TrialState

from O2GPU_autotuner import config
from O2GPU_autotuner.orchestrator import Orchestrator
from O2GPU_autotuner.step_tuner import StepTuner

SPACES = {
    "tracklet": {"TrackletConstructor": {"block_size": {"type": "range", "min": 1, "max_value": "max_block_size", "step": 1}},
                 "PAR_X": {"type": "values", "values": [2, 4]}},
    "merger": {"GMMergerCollect": {"block_size": {"type": "values", "values": [64, 128]}}},
}


@pytest.fixture
def setup(tmp_path):
    be = FakeBackend()
    tuners = {n: StepTuner(n, s, be, str(tmp_path), startup=1, storage=None) for n, s in SPACES.items()}
    return Orchestrator(tuners, be, "hdr.h"), tuners, be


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


def test_messages_reach_the_log_file_with_timestamps(setup, tmp_path, capsys):
    orch, _, be = setup
    config.setup_logging(str(tmp_path / "tune.log"))
    be.bench_fail = True
    orch.run_iteration()
    assert "Benchmark failed" in capsys.readouterr().out
    line = next(line for line in (tmp_path / "tune.log").read_text().splitlines() if "Benchmark failed" in line)
    assert re.match(r"\d{4}-\d\d-\d\d \d\d:\d\d:\d\d INFO Benchmark failed", line)


def test_unattributable_rtc_failure_shows_log_tail(setup, tmp_path, capsys):
    # Regression: tune.log said only "return code -6"; the reason (wrong parameter header) was in rtc.log.
    orch, tuners, be = setup
    be.rtc_log = str(tmp_path / "rtc.log")
    (tmp_path / "rtc.log").write_text("AMD_EUS_PER_CU not set in the parameters provided for the AMD GPU\n"
                                      "terminate called after throwing an instance of 'std::exception'\n")
    be.rtc_plan = [RuntimeError("Benchmark crashed with return code -6")]
    be.detect = set()
    orch.run_iteration()
    out = capsys.readouterr().out
    assert "[WARN] Could not detect failing kernels" in out and "AMD_EUS_PER_CU not set" in out


# ---------------------------------------------------------------- baseline (trial 0)

DEFAULTS = {"tracklet": {"TrackletConstructor": {"block_size": 256, "blocks_per_sm": 2}, "PAR_X": 2},
            "merger": {"GMMergerCollect": {"block_size": 128, "blocks_per_sm": 0}}}


def test_baseline_benchmarks_the_defaults_once(setup):
    orch, tuners, be = setup
    be.step_value = 7.0
    assert orch.run_baseline(DEFAULTS) == 2
    assert be.compiled_configs == [{**DEFAULTS["tracklet"], **DEFAULTS["merger"]}] and be.benchmarks == 1
    for name in SPACES:
        trial = tuners[name].study.trials[0]
        assert trial.number == 0 and trial.value == 7.0 and trial.user_attrs["baseline"]
    orch.run_iteration()   # the tuning goes on as usual
    assert all(len(t.study.trials) == 2 for t in tuners.values())


def test_baseline_skipped_when_already_there(setup):
    orch, tuners, be = setup
    orch.run_baseline(DEFAULTS)
    assert orch.run_baseline(DEFAULTS) == 0 and be.benchmarks == 1


def test_baseline_only_for_steps_with_defaults(setup):
    orch, tuners, be = setup
    assert orch.run_baseline({"merger": DEFAULTS["merger"]}) == 1
    assert be.compiled_configs == [DEFAULTS["merger"]]
    assert tuners["tracklet"].study.trials == []


@pytest.mark.parametrize("failure", ["rtc", "benchmark"])
def test_baseline_failure_does_not_stop_the_tuning(setup, capsys, failure):
    orch, tuners, be = setup
    if failure == "rtc":
        be.rtc_plan = [RuntimeError("RTC failed")]
    else:
        be.bench_fail = True
    assert orch.run_baseline(DEFAULTS) == 0
    assert all(t.study.trials == [] for t in tuners.values())
    assert "[WARN] The default configuration failed" in capsys.readouterr().out
    be.bench_fail = False
    orch.run_iteration()
    assert all(last(tuners, n)[0] == TrialState.COMPLETE for n in SPACES)


def test_baseline_without_time_is_not_recorded(setup):
    orch, tuners, be = setup
    be.step_value = float("nan")
    assert orch.run_baseline(DEFAULTS) == 0
    assert all(t.study.trials == [] for t in tuners.values())


# ---------------------------------------------------------------- kernels set through links

def linked_setup(tmp_path):
    """mergerTrackFit sets the launch bounds of the three TrackFit variants through a link in the header,
    tracklet those of the StreamCompaction-like kernel Scan through PAR_X."""
    be = FakeBackend()
    spaces = {"mergerTrackFit": {"GMMergerTrackFit": {"block_size": {"type": "values", "values": [64, 128]}}},
              "tracklet": SPACES["tracklet"]}
    kernels = {"mergerTrackFit": {f"krnl_GPUTPCGMMergerTrackFit{v}": "GMMergerTrackFit" for v in ("", "_def", "_rebuild", "_retry")},
               "tracklet": {"krnl_GPUTPCTrackletConstructor": "TrackletConstructor", "krnl_GPUTPCScan": "PAR_X"}}
    tuners = {n: StepTuner(n, s, be, str(tmp_path), startup=1, storage=None, kernels=kernels[n]) for n, s in spaces.items()}
    return Orchestrator(tuners, be, "hdr.h"), tuners, be


def test_failing_linked_kernel_is_attributed_to_its_step(tmp_path):
    # Regression: a failure in GMMergerTrackFit_def matched no step, so every step was marked bad.
    orch, tuners, be = linked_setup(tmp_path)
    be.rtc_plan = [RuntimeError("RTC failed"), None]
    be.detect = {"GMMergerTrackFit_def"}
    orch.run_iteration()
    assert last(tuners, "mergerTrackFit")[1] == math.inf and last(tuners, "tracklet") == (TrialState.COMPLETE, 1.0)
    assert "GMMergerTrackFit" in tuners["mergerTrackFit"].cache_block_size_limit


def test_failing_kernel_set_by_par_marks_its_step_without_cap(tmp_path):
    orch, tuners, be = linked_setup(tmp_path)
    be.rtc_plan = [RuntimeError("RTC failed"), None]
    be.detect = {"Scan"}
    orch.run_iteration()
    assert last(tuners, "tracklet")[1] == math.inf and last(tuners, "mergerTrackFit") == (TrialState.COMPLETE, 1.0)
    assert tuners["tracklet"].cache_block_size_limit == {}


def test_steps_are_timed_on_their_kernels(tmp_path):
    orch, tuners, be = linked_setup(tmp_path)
    orch.run_iteration()
    timed = [c[1] for c in be.calls if c[0] == "busy_times_ms"]
    for t in tuners.values():
        assert list(t.kernels) in timed
        if len(t.units) > 1:     # each entry's own kernels and the rest of the step, for the per-entry times
            for entry, kernels in t.units.items():
                assert kernels in timed and [k for k in t.kernels if k not in kernels] in timed
