"""Kernel traces of the profiled ca runs: reading them, splitting them into events, and the busy time of a set of
kernels per event. Pure functions on files and tables: nothing runs ca or a profiler here.
"""
import json
import logging
import re

import numpy as np
import pandas as pd

log = logging.getLogger(__name__)

TRACE_COLUMNS = ["Kernel_Name", "StartNs", "EndNs", "DurationMs"]
KERNEL_COLUMN = "Kernel"   # added by split_events: the krnl_ name of the kernel (kernel_id)


def _finalize_trace(df):
    df = df.copy()
    df["StartNs"] = pd.to_numeric(df["StartNs"], errors="coerce")
    df["EndNs"] = pd.to_numeric(df["EndNs"], errors="coerce")
    df["DurationMs"] = (df["EndNs"] - df["StartNs"]) / 1e6
    return df[TRACE_COLUMNS].reset_index(drop=True)


def parse_amd_trace(path):
    """`rocprofv3 --kernel-trace` CSV (Kind, Kernel_Name, Start_Timestamp, End_Timestamp, ...) -> normalized kernel
    table."""
    stats = pd.read_csv(path)
    stats = stats[stats["Kind"] == "KERNEL_DISPATCH"]
    return _finalize_trace(stats.rename(columns={"Start_Timestamp": "StartNs", "End_Timestamp": "EndNs"}))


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
                log.warning(f"Skipping malformed line of {path}: {line[:80]}")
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
    """Kernel table of a trace written by the tuner's profiling: rocprofv3 CSV (AMD) or nsys JSON lines (NVIDIA)."""
    if path.endswith(".csv"):
        return parse_amd_trace(path)
    if path.endswith(".jsonl"):
        return parse_nvidia_trace(path)
    raise ValueError(f"Unknown trace format: {path} (expected the tuner's times_raw.csv from rocprofv3 or "
                     "times_raw.jsonl from nsys)")


def last_kernel_of(kernels):
    """The last kernel of the chain: the last one of the trace (`kernels`: krnl_ names in start order), as each event
    ends with it. None without any."""
    kernels = kernels.dropna()
    return kernels.iloc[-1] if len(kernels) else None


def split_events(trace, last_kernel=None):
    """Split a kernel table into per-event views, each ending with `last_kernel` (default: last_kernel_of; matched
    on the krnl_ name, so a profiler that adds a signature or suffix to the names still splits). Kernels after the last
    delimiter form a final view; empty views are dropped. The views have a KERNEL_COLUMN with the krnl_ name of each
    kernel (kernel_id), computed once here for step_durations_ms, which runs for many kernel sets per trace."""
    ordered = trace.sort_values(by="StartNs").reset_index(drop=True)
    ordered[KERNEL_COLUMN] = ordered["Kernel_Name"].map(kernel_id)
    last_kernel = last_kernel or last_kernel_of(ordered[KERNEL_COLUMN])
    log.debug(f"Event delimiter: {last_kernel}")
    indices = ordered.index[ordered[KERNEL_COLUMN] == last_kernel].tolist()
    boundaries = [-1] + indices + [len(ordered)]
    views = []
    for i in range(len(boundaries) - 1):
        view = ordered.iloc[boundaries[i] + 1:boundaries[i + 1] + 1]
        if not view.empty:
            views.append(view)
    return views


def max_scratch_bytes(path):
    """Largest scratch memory per thread of a krnl_ kernel in a trace file: Scratch_Size (rocprofv3 CSV) or
    localMemoryPerThread (nsys JSON lines); 0 without it."""
    if path.endswith(".csv"):
        stats = pd.read_csv(path)
        if "Scratch_Size" not in stats:
            return 0
        sizes = stats.loc[stats["Kernel_Name"].map(kernel_id).notna(), "Scratch_Size"]
    else:
        with open(path) as f:
            rows = [json.loads(line) for line in f if line.strip()]
        names = {r.get("id"): r.get("value") for r in rows if isinstance(r, dict) and r.get("table") == "StringIds"}
        sizes = [r.get("localMemoryPerThread") or 0 for r in rows if isinstance(r, dict)
                 and r.get("table") == "CUPTI_ACTIVITY_KIND_KERNEL" and kernel_id(names.get(r.get("demangledName")))]
    sizes = pd.to_numeric(pd.Series(sizes, dtype=object), errors="coerce").dropna()
    return int(sizes.max()) if len(sizes) else 0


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
    """`events`: views of split_events. Per event, the busy time (ms) of the kernels named exactly one of `kernel_names` (krnl_<X>, e.g.
    krnl_GPUTPCExtrapolationTracking, which does not match krnl_GPUTPCExtrapolationTrackingCopyNumbers): the length of
    the union of their [start, end] intervals. Concurrent kernels count once, and the gaps between them, where only
    other kernels (of other steps) run, do not count, so a step's time depends only on its own kernels.
    Events without such kernels are skipped."""
    names = set(kernel_names)
    if not names:
        return np.array([])
    durations = []
    for view in events:
        sub = view[view[KERNEL_COLUMN].isin(names)]
        if not sub.empty:
            durations.append(busy_ns(zip(sub["StartNs"], sub["EndNs"])) / 1e6)
    return np.array(durations, dtype=float)


def mean_std(values):
    """(mean, std) of an array, or (nan, nan) if empty, without numpy's empty-slice warning."""
    values = np.asarray(values, dtype=float)
    if values.size == 0:
        return float("nan"), float("nan")
    return float(np.mean(values)), float(np.std(values))
