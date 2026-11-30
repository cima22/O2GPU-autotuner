"""Pure parsing / transformation helpers used by BenchmarkBackend.

Nothing in this module touches the GPU, runs subprocesses or depends on the current
working directory, so everything here is unit-testable with static files.
"""
import json
import re

import numpy as np
import pandas as pd

# Last kernel of the TPC chain: used as event delimiter in the profiler trace.
LAST_KERNEL = "krnl_GPUTPCCompressionGatherKernels_multiBlock"

TRACE_COLUMNS = ["Kernel_Name", "StartNs", "EndNs", "DurationMs"]


# --------------------------------------------------------------------------- header

def rewrite_header(text, kernels_config):
    """Return `text` (a GPU parameter header) with launch bounds and PAR macros replaced.

    kernels_config maps
      - kernel name -> {"block_size": int|None, "blocks_per_sm": int|None}
        (rewrites `#define GPUCA_LB_GPUTPC<kernel> <block_size>[, <blocks_per_sm>]`;
        blocks_per_sm == 0 drops the second value, None leaves it untouched)
      - "PAR_<NAME>" -> value  (rewrites `#define GPUCA_PAR_<NAME> <value>`)
    Lines that do not match any entry are returned unchanged.
    Raises ValueError for a parameter of config.do_not_tune().
    """
    from O2GPU_autotuner import config
    forbidden = sorted(set(kernels_config) & set(config.do_not_tune()))
    if forbidden:
        raise ValueError(f"Refusing to change {', '.join(forbidden)}: listed in {config.DO_NOT_TUNE_FILE}")
    macro_updates = {}
    kernel_updates = {}
    for key, value in kernels_config.items():
        if isinstance(value, dict):
            kernel_updates[key] = value
        elif key.startswith("PAR_"):
            macro_updates[f"GPUCA_{key}"] = value

    new_lines = []
    for line in text.splitlines(keepends=True):
        stripped = line.strip()
        for macro_name, macro_value in macro_updates.items():
            if re.match(rf"#define\s+{re.escape(macro_name)}(\s|$)", stripped):
                line = f"#define {macro_name} {macro_value}\n"
                break
        for kernel_name, bounds in kernel_updates.items():
            define_name = f"GPUCA_LB_GPUTPC{kernel_name}"
            match = re.match(rf"^(\s*#define\s+{re.escape(define_name)}\s+)(.*)", line)
            if not match:
                continue
            prefix = match.group(1)
            existing_vals = [v.strip() for v in match.group(2).strip().split(",") if v.strip()]
            if not existing_vals:
                continue
            if bounds.get("block_size") is not None:
                existing_vals[0] = str(bounds["block_size"])
            bpsm = bounds.get("blocks_per_sm")
            if bpsm is not None:
                if bpsm > 0:
                    if len(existing_vals) >= 2:
                        existing_vals[1] = str(bpsm)
                    else:
                        existing_vals.append(str(bpsm))
                else:
                    existing_vals = existing_vals[:1]
            line = f"{prefix}{', '.join(existing_vals)}\n"
            break
        new_lines.append(line)
    return "".join(new_lines)


# --------------------------------------------------------------------------- traces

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


# --------------------------------------------------------------------------- logs

def detect_failing_kernels_amd(log_text):
    """Kernel names (without the krnl_GPUTPC prefix) that hipcc rejected during RTC."""
    if "error:" not in log_text:
        return set()
    return set(re.findall(r"error:.*?'krnl_GPUTPC(\w+)'", log_text))


def detect_failing_kernels_nvidia(log_text):
    """Kernel names (without the krnl_GPUTPC prefix) that ptxas rejected during RTC."""
    if "ptxas error" not in log_text:
        return set()
    return set(re.findall(r"ptxas error.*?Entry function 'krnl_GPUTPC(\w+)'", log_text, re.DOTALL))


def parse_wall_times_ms(output):
    """All `Total Wall Time: <N> us` values printed by `ca` (one per processed event), in ms."""
    return np.array([int(x) for x in re.findall(r"Total Wall Time:\s+([0-9]+) us", output)], dtype=float) / 1000.0
