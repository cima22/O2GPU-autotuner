import csv

import numpy as np
import pytest
from conftest import FIXTURES

from O2GPU_autotuner.benchmark_backend.parsing import (
    LAST_KERNEL,
    TRACE_COLUMNS,
    parse_amd_trace,
    parse_nvidia_trace,
    split_events,
)

AMD_TRACE = FIXTURES / "amd" / "times_raw_3events.csv"
NV_TRACE = FIXTURES / "nvidia" / "times_raw_synthetic.jsonl"

ALL_TRACES = sorted((FIXTURES / "amd").glob("*.csv")) + sorted((FIXTURES / "nvidia").glob("*.jsonl"))


def parse(path):
    return parse_amd_trace(path) if path.suffix == ".csv" else parse_nvidia_trace(path)


# ---------------------------------------------------------------- invariants for every fixture

@pytest.mark.parametrize("path", ALL_TRACES, ids=lambda p: f"{p.parent.name}/{p.name}")
def test_trace_invariants(path):
    df = parse(path)
    assert list(df.columns) == TRACE_COLUMNS
    assert len(df) > 0
    assert df["StartNs"].notna().all() and df["EndNs"].notna().all()
    assert (df["EndNs"] >= df["StartNs"]).all()
    np.testing.assert_allclose(df["DurationMs"], (df["EndNs"] - df["StartNs"]) / 1e6)
    assert (df["Kernel_Name"] == LAST_KERNEL).sum() >= 1, "fixture must contain at least one event delimiter"
    assert any(name.startswith("krnl_GPUTPC") for name in df["Kernel_Name"])


# ---------------------------------------------------------------- AMD (real data)

def test_amd_keeps_only_kernel_rows():
    with open(AMD_TRACE, newline="") as f:
        rows = list(csv.DictReader(f))
    n_kernels = sum(r["Operation"] == "KernelExecution" for r in rows)
    assert n_kernels < len(rows), "fixture should contain non-kernel rows to filter out"
    assert len(parse_amd_trace(AMD_TRACE)) == n_kernels


def test_amd_three_events():
    assert len(split_events(parse_amd_trace(AMD_TRACE))) == 3


def test_amd_durations_in_ms():
    df = parse_amd_trace(AMD_TRACE)
    with open(AMD_TRACE, newline="") as f:
        first = next(r for r in csv.DictReader(f) if r["Operation"] == "KernelExecution")
    row = df.sort_values("StartNs").iloc[0]
    assert row["Kernel_Name"] == first["Kernel_Name"]
    assert row["DurationMs"] == pytest.approx((int(first["Stop_Timestamp"]) - int(first["Start_Timestamp"])) / 1e6)


# ---------------------------------------------------------------- NVIDIA (synthetic nsys jsonlines)

def test_nvidia_resolves_names_and_skips_noise(capsys):
    df = parse_nvidia_trace(NV_TRACE)
    assert "Skipping malformed line" in capsys.readouterr().out
    # 10 well-formed kernel rows; memcpy/target-info rows and the unreferenced string are dropped.
    assert len(df) == 10
    names = set(df["Kernel_Name"])
    assert "string not referenced by any kernel" not in names
    assert {"krnl_GPUTPCTrackletConstructor", "krnl_GPUTPCTrackletSelector", "krnl_GPUTPCGMMergerCollect", LAST_KERNEL} <= names
    assert any(n.startswith("void cub::") for n in names)


def test_nvidia_times():
    df = parse_nvidia_trace(NV_TRACE).sort_values("StartNs")
    first = df.iloc[0]
    assert first["Kernel_Name"] == "krnl_GPUTPCTrackletConstructor"
    assert (first["StartNs"], first["EndNs"], first["DurationMs"]) == (1_000_000, 3_000_000, 2.0)


def test_nvidia_two_events():
    assert len(split_events(parse_nvidia_trace(NV_TRACE))) == 2


def test_nvidia_empty_export(tmp_path):
    empty = tmp_path / "times_raw.jsonl"
    empty.write_text('{"table": "TARGET_INFO_GPU", "id": 0}\n')
    df = parse_nvidia_trace(empty)
    assert df.empty and list(df.columns) == TRACE_COLUMNS


# ---------------------------------------------------------------- AMD rocprofv3 (ROCm >= 7: no rocprofv2)

ROCPROFV3_COLUMNS = ["Guid", "Kind", "Agent_Id", "Queue_Id", "Stream_Id", "Thread_Id", "Dispatch_Id", "Kernel_Id",
                     "Kernel_Name", "Correlation_Id", "Start_Timestamp", "End_Timestamp", "LDS_Block_Size",
                     "Scratch_Size", "VGPR_Count", "Accum_VGPR_Count", "SGPR_Count", "Workgroup_Size_X",
                     "Workgroup_Size_Y", "Workgroup_Size_Z", "Grid_Size_X", "Grid_Size_Y", "Grid_Size_Z"]


def as_rocprofv3(src, dst):
    """The kernels of a rocprofv2 hcc_ops trace in the layout of rocprofv3 --kernel-trace --output-format csv."""
    with open(src, newline="") as f:
        rows = [r for r in csv.DictReader(f) if r["Operation"] == "KernelExecution"]
    with open(dst, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=ROCPROFV3_COLUMNS)
        w.writeheader()
        for i, r in enumerate(rows):
            w.writerow({**{c: 0 for c in ROCPROFV3_COLUMNS}, "Kind": "KERNEL_DISPATCH", "Kernel_Name": r["Kernel_Name"],
                        "Dispatch_Id": i, "Correlation_Id": r["Correlation_ID"],
                        "Start_Timestamp": r["Start_Timestamp"], "End_Timestamp": r["Stop_Timestamp"]})
    return dst


def test_rocprofv3_trace_gives_the_same_table(tmp_path):
    v3 = parse_amd_trace(as_rocprofv3(AMD_TRACE, tmp_path / "times_raw.csv"))
    v2 = parse_amd_trace(AMD_TRACE)
    assert v3.equals(v2)
    assert len(split_events(v3)) == len(split_events(v2)) == 3


def test_events_split_when_the_profiler_decorates_kernel_names(tmp_path):
    df = parse_amd_trace(AMD_TRACE)
    df["Kernel_Name"] = df["Kernel_Name"].map(lambda n: f"{n}.kd" if n.startswith("krnl_") else n)
    assert len(split_events(df)) == 3
