import csv
import warnings

import numpy as np
import pytest

from O2GPU_autotuner.benchmark_backend.parsing import (
    LAST_KERNEL, mean_std, parse_amd_trace, parse_nvidia_trace, split_events, step_durations_ms,
)
from conftest import FIXTURES, event_rows, make_trace

TRACKLET = ["TrackletConstructor", "TrackletSelector", "NeighboursCleaner", "NeighboursFinder",
            "StartHitsSorter", "CreateTrackingData", "StartHitsFinder", "ExtrapolationTracking"]


def two_events():
    return make_trace(
        event_rows(0, [("TrackletConstructor", 1, 3), ("TrackletSelector", 3.5, 4), ("GMMergerCollect", 5, 6)])
        + event_rows(100_000_000, [("TrackletConstructor", 1, 2), ("TrackletSelector", 2, 6), ("GMMergerCollect", 7, 8)])
    )


# ---------------------------------------------------------------- split_events

def test_split_two_events_each_ends_with_delimiter():
    events = split_events(two_events())
    assert len(events) == 2
    for ev in events:
        assert ev["Kernel_Name"].iloc[-1] == LAST_KERNEL
        assert (ev["Kernel_Name"] == LAST_KERNEL).sum() == 1


def test_split_sorts_by_start_time():
    shuffled = two_events().sample(frac=1.0, random_state=1)
    events = split_events(shuffled)
    assert len(events) == 2
    for ev in events:
        assert ev["StartNs"].is_monotonic_increasing


def test_split_without_delimiter_is_one_event():
    trace = make_trace([("krnl_GPUTPCTrackletConstructor", 0, 10), ("krnl_GPUTPCTrackletSelector", 20, 30)])
    assert len(split_events(trace)) == 1


def test_split_trailing_kernels_form_last_event():
    trace = make_trace(event_rows(0, [("TrackletConstructor", 1, 2)]) + [("krnl_GPUTPCTrackletSelector", 10**9, 10**9 + 5)])
    events = split_events(trace)
    assert len(events) == 2
    assert list(events[1]["Kernel_Name"]) == ["krnl_GPUTPCTrackletSelector"]


# ---------------------------------------------------------------- step_durations_ms

def test_step_span_per_event():
    events = split_events(two_events())
    d = step_durations_ms(events, ["TrackletConstructor", "TrackletSelector"])
    np.testing.assert_allclose(d, [3.0, 5.0])   # event 1: 1..4 ms, event 2: 1..6 ms


def test_step_span_includes_gaps_and_foreign_kernels_inside_window():
    # The step is measured as a window: anything running between its first and last kernel counts.
    trace = make_trace(event_rows(0, [("TrackletConstructor", 0, 1), ("GMMergerCollect", 1, 9), ("TrackletSelector", 9, 10)]))
    np.testing.assert_allclose(step_durations_ms(split_events(trace), ["TrackletConstructor", "TrackletSelector"]), [10.0])


def test_step_span_with_concurrent_kernels():
    trace = make_trace(event_rows(0, [("TrackletConstructor", 0, 4), ("TrackletSelector", 1, 2), ("TrackletSelector", 3, 6)]))
    np.testing.assert_allclose(step_durations_ms(split_events(trace), ["TrackletConstructor", "TrackletSelector"]), [6.0])


def test_events_without_step_kernels_are_skipped():
    trace = make_trace(event_rows(0, [("TrackletConstructor", 0, 1)]) + event_rows(10**9, [("GMMergerCollect", 0, 1)]))
    np.testing.assert_allclose(step_durations_ms(split_events(trace), ["TrackletConstructor"]), [1.0])


def test_no_kernel_names_gives_empty():
    assert step_durations_ms(split_events(two_events()), []).size == 0


def test_mean_std_empty_is_nan_without_warning():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        mean, std = mean_std([])
    assert np.isnan(mean) and np.isnan(std)


def test_mean_std():
    assert mean_std([1.0, 3.0]) == (2.0, 1.0)


# ---------------------------------------------------------------- real AMD trace

def _independent_tracklet_spans():
    """Recompute the tracklet step spans from the raw CSV with plain Python, as a cross-check."""
    with open(FIXTURES / "amd" / "times_raw_3events.csv", newline="") as f:
        rows = sorted((r for r in csv.DictReader(f) if r["Operation"] == "KernelExecution"),
                      key=lambda r: int(r["Start_Timestamp"]))
    spans, cur = [], []
    for r in rows:
        if any(k in r["Kernel_Name"] for k in TRACKLET):
            cur.append((int(r["Start_Timestamp"]), int(r["Stop_Timestamp"])))
        if r["Kernel_Name"] == LAST_KERNEL:
            spans.append((max(e for _, e in cur) - min(s for s, _ in cur)) / 1e6)
            cur = []
    return spans


def test_real_amd_tracklet_step_matches_independent_computation():
    events = split_events(parse_amd_trace(FIXTURES / "amd" / "times_raw_3events.csv"))
    d = step_durations_ms(events, TRACKLET)
    assert len(d) == 3
    np.testing.assert_allclose(d, _independent_tracklet_spans())
    for ev, span in zip(events, d):
        assert 0 < span < (ev["EndNs"].max() - ev["StartNs"].min()) / 1e6


def test_real_amd_each_tune_space_kernel_is_found():
    events = split_events(parse_amd_trace(FIXTURES / "amd" / "times_raw_3events.csv"))
    for kernel in TRACKLET + ["GMMergerCollect", "GMMergerTrackFit", "GMMergerSectorRefit", "CompressionKernels_step1unattached"]:
        assert len(step_durations_ms(events, [kernel])) == 3, kernel


def test_synthetic_nvidia_tracklet_step():
    events = split_events(parse_nvidia_trace(FIXTURES / "nvidia" / "times_raw_synthetic.jsonl"))
    np.testing.assert_allclose(step_durations_ms(events, ["TrackletConstructor", "TrackletSelector"]), [3.0, 3.6])


# ---------------------------------------------------------------- known issues (strict xfail: flip when fixed)

@pytest.mark.xfail(strict=True, reason="Known issue: kernels are matched by substring, so "
                   "'ExtrapolationTracking' also matches 'ExtrapolationTrackingCopyNumbers'")
def test_kernel_matching_is_exact():
    trace = make_trace(event_rows(0, [("ExtrapolationTracking", 0, 1), ("ExtrapolationTrackingCopyNumbers", 5, 6)]))
    np.testing.assert_allclose(step_durations_ms(split_events(trace), ["ExtrapolationTracking"]), [1.0])


@pytest.mark.xfail(strict=True, reason="Known issue: PAR_LB_* tune-space keys never match the kernels "
                   "whose launch bounds they set, so those kernels only count if inside the step window")
def test_par_lb_key_matches_its_kernels():
    trace = make_trace(event_rows(0, [("CFNoiseSuppression_noiseSuppression", 0, 1), ("CFNoiseSuppression_updatePeaks", 1, 2)]))
    np.testing.assert_allclose(step_durations_ms(split_events(trace), ["PAR_LB_GPUTPCCFNoiseSuppression"]), [2.0])
