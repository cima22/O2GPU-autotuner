import csv
import warnings

import numpy as np
import pytest
from conftest import FIXTURES, LAST_KERNEL, event_rows, make_trace

from O2GPU_autotuner.base_header import step_kernels
from O2GPU_autotuner.traces import (
    busy_ns,
    mean_std,
    parse_amd_trace,
    parse_nvidia_trace,
    split_events,
    step_durations_ms,
)

TRACKLET = ["TrackletConstructor", "TrackletSelector", "NeighboursCleaner", "NeighboursFinder",
            "StartHitsSorter", "CreateTrackingData", "StartHitsFinder", "ExtrapolationTracking"]


def krnl(*names):
    """Trace names of tune-space kernels, as StepTuner.kernels holds them."""
    return [f"krnl_GPUTPC{n}" for n in names]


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
    events = split_events(trace, LAST_KERNEL)
    assert len(events) == 2
    assert list(events[1]["Kernel_Name"]) == ["krnl_GPUTPCTrackletSelector"]


def test_split_on_the_last_kernel_of_the_trace():
    """The delimiter is the trace's last kernel, whatever the chain ends with (e.g. the track output in --async);
    other entries after it (copies) form a final view."""
    chain = [("krnl_GPUTPCTrackletConstructor", 0, 2), ("krnl_GPUTPCGMO2Output_output", 3, 4)]
    rows = [(n, t0 + s, t0 + e) for t0 in (0, 100) for n, s, e in chain] + [("__amd_rocclr_copyBuffer", 200, 201)]
    events = split_events(make_trace(rows))
    assert [list(ev["Kernel_Name"]) for ev in events] == [[n for n, _, _ in chain]] * 2 + [["__amd_rocclr_copyBuffer"]]


# ---------------------------------------------------------------- step_durations_ms

def test_step_busy_time_per_event():
    events = split_events(two_events())
    d = step_durations_ms(events, krnl("TrackletConstructor", "TrackletSelector"))
    np.testing.assert_allclose(d, [2.5, 5.0])   # event 1: 1..3 + 3.5..4 ms, event 2: 1..6 ms


def test_step_time_excludes_gaps_and_foreign_kernels():
    # Regression: the step was measured as a window from its first to its last kernel, so kernels of other steps
    # running in between (HitWeights between TrackFit_def and TrackFit_rebuild) counted, and the step's time depended
    # on their launch bounds when they are tuned in the same iteration.
    trace = make_trace(event_rows(0, [("TrackletConstructor", 0, 1), ("GMMergerCollect", 1, 9), ("TrackletSelector", 9, 10)]))
    np.testing.assert_allclose(step_durations_ms(split_events(trace), krnl("TrackletConstructor", "TrackletSelector")), [2.0])


def test_step_time_counts_concurrent_kernels_once():
    trace = make_trace(event_rows(0, [("TrackletConstructor", 0, 4), ("TrackletSelector", 1, 2), ("TrackletSelector", 3, 6)]))
    np.testing.assert_allclose(step_durations_ms(split_events(trace), krnl("TrackletConstructor", "TrackletSelector")), [6.0])


@pytest.mark.parametrize("intervals, busy", [([], 0), ([(0, 2)], 2), ([(0, 2), (1, 3)], 3), ([(0, 2), (2, 3)], 3),
                                             ([(5, 6), (0, 10)], 10), ([(0, 1), (3, 4), (0, 1)], 2)])
def test_busy_ns(intervals, busy):
    assert busy_ns(intervals) == busy


def test_events_without_step_kernels_are_skipped():
    trace = make_trace(event_rows(0, [("TrackletConstructor", 0, 1)]) + event_rows(10**9, [("GMMergerCollect", 0, 1)]))
    np.testing.assert_allclose(step_durations_ms(split_events(trace), krnl("TrackletConstructor")), [1.0])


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
    """Recompute the tracklet step busy times from the raw CSV with plain Python, as a cross-check: the time covered
    by at least one tracklet kernel, from a sweep over the start and end points."""
    with open(FIXTURES / "amd" / "times_raw_3events.csv", newline="") as f:
        rows = sorted((r for r in csv.DictReader(f) if r["Kind"] == "KERNEL_DISPATCH"),
                      key=lambda r: int(r["Start_Timestamp"]))
    spans, cur = [], []
    for r in rows:
        if r["Kernel_Name"] in krnl(*TRACKLET):
            cur.append((int(r["Start_Timestamp"]), int(r["End_Timestamp"])))
        if r["Kernel_Name"] == LAST_KERNEL:
            points = sorted([(s, 1) for s, _ in cur] + [(e, -1) for _, e in cur])
            running, busy = 0, 0
            for (t, delta), (t_next, _) in zip(points, points[1:]):
                running += delta
                busy += t_next - t if running > 0 else 0
            spans.append(busy / 1e6)
            cur = []
    return spans


def test_real_amd_tracklet_step_matches_independent_computation():
    events = split_events(parse_amd_trace(FIXTURES / "amd" / "times_raw_3events.csv"))
    d = step_durations_ms(events, krnl(*TRACKLET))
    assert len(d) == 3
    np.testing.assert_allclose(d, _independent_tracklet_spans())
    for ev, span in zip(events, d):
        assert 0 < span < (ev["EndNs"].max() - ev["StartNs"].min()) / 1e6


def test_real_amd_each_tune_space_kernel_is_found():
    events = split_events(parse_amd_trace(FIXTURES / "amd" / "times_raw_3events.csv"))
    for kernel in TRACKLET + ["GMMergerCollect", "GMMergerTrackFit", "GMMergerSectorRefit", "CompressionKernels_step1unattached"]:
        assert len(step_durations_ms(events, krnl(kernel))) == 3, kernel


def test_synthetic_nvidia_tracklet_step():
    events = split_events(parse_nvidia_trace(FIXTURES / "nvidia" / "times_raw_synthetic.jsonl"))
    np.testing.assert_allclose(step_durations_ms(events, krnl("TrackletConstructor", "TrackletSelector")), [2.5, 3.6])   # busy time: event 1 has a 0.5 ms gap


# ---------------------------------------------------------------- exact kernel matching

def test_kernel_matching_is_exact():
    # Regression: kernels were matched by substring, so 'ExtrapolationTracking' also counted
    # 'ExtrapolationTrackingCopyNumbers', a kernel the tracklet step does not tune.
    trace = make_trace(event_rows(0, [("ExtrapolationTracking", 0, 1), ("ExtrapolationTrackingCopyNumbers", 5, 6)]))
    np.testing.assert_allclose(step_durations_ms(split_events(trace), krnl("ExtrapolationTracking")), [1.0])


@pytest.mark.parametrize("name", ["krnl_GPUTPCTrackletSelector", "void krnl_GPUTPCTrackletSelector(int)",
                                  "krnl_GPUTPCTrackletSelector [clone .kd]", '"krnl_GPUTPCTrackletSelector"'])
def test_kernel_matching_ignores_signature_and_suffix(name):
    trace = make_trace([(name, 0, 2_000_000), (LAST_KERNEL, 3_000_000, 4_000_000)])
    np.testing.assert_allclose(step_durations_ms(split_events(trace), krnl("TrackletSelector")), [2.0])


def test_linked_kernels_are_timed():
    # Regression: the kernels following an entry through a link (the TrackFit variants for GMMergerTrackFit,
    # the StreamCompaction kernels for PAR_CF_SCAN_WORKGROUP_SIZE) only counted if their names contained the entry's.
    header = "#define GPUCA_LB_GPUTPCGMMergerTrackFit 64, 8\n" \
             "#define GPUCA_LB_GPUTPCGMMergerTrackFit_def GPUCA_LB_GPUTPCGMMergerTrackFit\n" \
             "#define GPUCA_PAR_CF_SCAN_WORKGROUP_SIZE 512\n" \
             "#define GPUCA_LB_GPUTPCCFStreamCompaction_scanUp GPUCA_PAR_CF_SCAN_WORKGROUP_SIZE\n"
    trace = make_trace(event_rows(0, [("GMMergerTrackFit_def", 0, 3), ("CFStreamCompaction_scanUp", 4, 9)]))
    events = split_events(trace)
    trackfit = step_kernels(header, {"GMMergerTrackFit": {}})
    scan = step_kernels(header, {"PAR_CF_SCAN_WORKGROUP_SIZE": {}})
    np.testing.assert_allclose(step_durations_ms(events, trackfit), [3.0])
    np.testing.assert_allclose(step_durations_ms(events, scan), [5.0])
