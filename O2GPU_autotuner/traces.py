"""Kernel traces of the profiled ca runs: reading them, splitting them into events, and the busy time of a set of
kernels per event. Pure functions on files and tables: nothing runs ca or a profiler here.
"""
import json
import re

import numpy as np
import pandas as pd

# Last kernel of the TPC chain: used as event delimiter in the profiler trace.
LAST_KERNEL = "krnl_GPUTPCCompressionGatherKernels_multiBlock"

TRACE_COLUMNS = ["Kernel_Name", "StartNs", "EndNs", "DurationMs"]


def _finalize_trace(df):
    df = df.copy()
    df["StartNs"] = pd.to_numeric(df["StartNs"], errors="coerce")
    df["EndNs"] = pd.to_numeric(df["EndNs"], errors="coerce")
    df["DurationMs"] = (df["EndNs"] - df["StartNs"]) / 1e6
    return df[TRACE_COLUMNS].reset_index(drop=True)


def parse_amd_trace(path):
    """AMD kernel trace (CSV) -> normalized kernel table: rocprofv3 --kernel-trace (Kernel_Name, Start_Timestamp,
    End_Timestamp) or rocprofv2 --hip-activity hcc_ops (Operation, Kernel_Name, Start_Timestamp, Stop_Timestamp)."""
    stats = pd.read_csv(path)
    if "Operation" in stats.columns:                        # rocprofv2: copies and kernels
        stats = stats[stats["Operation"] == "KernelExecution"]
        stats = stats.rename(columns={"Start_Timestamp": "StartNs", "Stop_Timestamp": "EndNs"})
    else:                                                   # rocprofv3: kernel dispatches only
        if "Kind" in stats.columns:
            stats = stats[stats["Kind"] == "KERNEL_DISPATCH"]
        stats = stats.rename(columns={"Start_Timestamp": "StartNs", "End_Timestamp": "EndNs"})
    return _finalize_trace(stats)


def parse_nvidia_trace(path):
    """`nsys export --type jsonlines` (nsys >= 2026.4.1) -> normalized kernel table."""
    names = []
    events = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                print("Skipping malformed line:", line[:80])
                continue
            if not isinstance(row, dict):
                continue
            if row.get("table") == "StringIds":
                names.append(row)
            elif row.get("table") == "CUPTI_ACTIVITY_KIND_KERNEL":
                events.append({"demangledName": row.get("demangledName"), "StartNs": row.get("start"), "EndNs": row.get("end")})
    if not names or not events:
        return pd.DataFrame(columns=TRACE_COLUMNS)
    merged = pd.merge(pd.DataFrame(names), pd.DataFrame(events), left_on="id", right_on="demangledName", how="inner")
    merged = merged.rename(columns={"value": "Kernel_Name"})
    return _finalize_trace(merged)


def read_trace(path):
    """Kernel table of a trace written by the tuner's profiling: rocprofv3/rocprofv2 CSV (AMD) or nsys JSON lines (NVIDIA)."""
    if path.endswith(".csv"):
        return parse_amd_trace(path)
    if path.endswith(".jsonl"):
        return parse_nvidia_trace(path)
    raise ValueError(f"Unknown trace format: {path} (expected the tuner's times_raw.csv from rocprofv3/rocprofv2 or "
                     "times_raw.jsonl from nsys)")


def split_events(trace, last_kernel=LAST_KERNEL):
    """Split a kernel table into per-event views, each ending with `last_kernel` (matched on the krnl_ name, so a
    profiler that adds a signature or suffix to the names still splits). Kernels after the last delimiter form a
    final view; empty views are dropped."""
    ordered = trace.sort_values(by="StartNs").reset_index(drop=True)
    indices = ordered.index[ordered["Kernel_Name"].map(kernel_id) == last_kernel].tolist()
    boundaries = [-1] + indices + [len(ordered)]
    views = []
    for i in range(len(boundaries) - 1):
        view = ordered.iloc[boundaries[i] + 1:boundaries[i + 1] + 1]
        if not view.empty:
            views.append(view)
    return views


_KERNEL_ID = re.compile(r"\bkrnl_\w+")


def kernel_id(name):
    """The `krnl_<X>` name in a trace kernel name (ignoring a signature or suffix around it), else None."""
    m = _KERNEL_ID.search(str(name))
    return m.group(0) if m else None


def busy_ns(intervals):
    """Length of the union of the (start, end) intervals: the time at least one of them is running."""
    total, current_start, current_end = 0, None, None
    for start, end in sorted(intervals):
        if current_end is None or start > current_end:
            if current_end is not None:
                total += current_end - current_start
            current_start, current_end = start, end
        else:
            current_end = max(current_end, end)
    return total + (current_end - current_start if current_end is not None else 0)


def step_durations_ms(events, kernel_names):
    """Per event, the busy time (ms) of the kernels named exactly one of `kernel_names` (krnl_<X>, e.g.
    krnl_GPUTPCExtrapolationTracking, which does not match krnl_GPUTPCExtrapolationTrackingCopyNumbers): the length of
    the union of their [start, end] intervals. Concurrent kernels count once, and the gaps between them, where only
    other kernels (of other steps) run, do not count, so a step's time depends only on its own kernels.
    Events without such kernels are skipped."""
    names = set(kernel_names)
    if not names:
        return np.array([])
    durations = []
    for view in events:
        sub = view[view["Kernel_Name"].map(kernel_id).isin(names)]
        if not sub.empty:
            durations.append(busy_ns(zip(sub["StartNs"], sub["EndNs"])) / 1e6)
    return np.array(durations, dtype=float)


def mean_std(values):
    """(mean, std) of an array, or (nan, nan) if empty, without numpy's empty-slice warning."""
    values = np.asarray(values, dtype=float)
    if values.size == 0:
        return float("nan"), float("nan")
    return float(np.mean(values)), float(np.std(values))
