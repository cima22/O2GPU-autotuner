"""Shared helpers: a scriptable fake backend and a synthetic trace builder.

No test outside test_gpu_smoke.py needs a GPU, `ca`, ROOT or a profiler.
"""
from pathlib import Path

import numpy as np
import optuna
import pandas as pd
import pytest

from O2GPU_autotuner import base_header, config
from O2GPU_autotuner.traces import TRACE_COLUMNS

LAST_KERNEL = "krnl_GPUTPCCompressionGatherKernels_multiBlock"   # last kernel of the chain in the synthetic traces

optuna.logging.set_verbosity(optuna.logging.ERROR)

REPO = Path(__file__).resolve().parents[1]
FIXTURES = Path(__file__).resolve().parent / "fixtures"


def generated_header():
    """The base header o2gpu-tune generates from the real MI50 `ca` printout and the GPUParameters.csv excerpt."""
    printed = (FIXTURES / "amd" / "ca_print_launch_bounds.txt").read_text()
    defines, _ = base_header.waves_to_min_blocks(base_header.parse_printed_defines(printed))
    links = base_header.merge_links(base_header.csv_links(FIXTURES / "GPUParameters_excerpt.csv"), base_header.load_groups())
    return base_header.build_header(defines, links)[0]


class FakeBackend:
    """Stands in for BenchmarkBackend. Failures are scripted per call:
      rtc_plan     list consumed by rtc(): an exception instance raises, None succeeds
      bench_fail   profile_benchmark() raises RuntimeError
      detect       set returned by detect_failing_kernels()
      step_value   busy time returned by busy_times_ms() for any kernels
      busy         if set, busy_times_ms() returns busy(dump of the last profile_benchmark, kernel names) instead
      wall_times   {dump_path: [array, array, ...]} consumed by get_wall_times()
      wall         if set, get_wall_times() returns [wall(dump, options)] instead
      scratch      returned by max_scratch_bytes()
    Every call is recorded in `calls`.
    """

    def __init__(self, vendor="nvidia", warp=32):
        self.vendor = vendor
        self.warp_size = warp
        self.rtc_log = "rtc.log"
        self.limits = {"max_threads_per_sm": 2048, "max_threads_per_block": 1024, "max_blocks_per_sm": 32,
                       "max_shared_per_block": 65536}
        self.rtc_plan = []
        self.bench_fail = False
        self.detect = set()
        self.step_value = 1.0
        self.busy = None
        self.last_dump = None
        self.wall_times = {}
        self.wall = None
        self.scratch = 0
        self.compiled_configs = []
        self.written = []
        self.calls = []
        self.benchmarks = 0
        self.dataset = None
        self.num_events = None
        self.last_run = {}

    def update_param_file(self, kernels_config, filename, modified_header_path=None, dump_path=None):
        self.calls.append(("update_param_file", dict(kernels_config)))
        self.compiled_configs.append(dict(kernels_config))
        for path in (modified_header_path, dump_path):
            if path:
                Path(path).write_text(repr(sorted(kernels_config.items())))
                self.written.append(path)

    def rtc(self, dump=None, cache_dir=None):
        self.calls.append(("rtc", dump) if dump else ("rtc",))
        err = self.rtc_plan.pop(0) if self.rtc_plan else None
        if err is not None:
            raise err

    def detect_failing_kernels(self):
        return set(self.detect)

    def profile_benchmark(self, dump=None, cache_dir=None):
        self.calls.append(("profile_benchmark", dump) if dump else ("profile_benchmark",))
        self.last_dump = dump
        self.benchmarks += 1
        if self.bench_fail:
            raise RuntimeError("Benchmark crashed with return code 139")

    def busy_times_ms(self, kernel_names):
        self.calls.append(("busy_times_ms", list(kernel_names)))
        if self.busy is not None:
            return np.array([self.busy(self.last_dump, list(kernel_names))])
        return np.array([self.step_value])

    def max_scratch_bytes(self):
        return self.scratch

    def get_wall_times(self, dump=None, cache_dir=None, options=()):
        self.calls.append(("get_wall_times", dump, list(options)) if options else ("get_wall_times", dump))
        if self.wall is not None:
            return np.array([self.wall(dump, list(options))])
        queue = self.wall_times.get(dump)
        if not queue:
            return np.array([100.0])
        return np.asarray(queue.pop(0), dtype=float)


@pytest.fixture
def fake_backend():
    return FakeBackend()


@pytest.fixture(autouse=True)
def _log_to_stdout():
    """The tuner's messages go to stdout, as in a real run (tests read them with capsys)."""
    config.setup_logging()
    yield
    config.setup_logging()     # close a log file a command under test opened


@pytest.fixture(autouse=True)
def _isolate_tuner_environment(request, monkeypatch):
    """Unit tests must not depend on the user's tuner settings (typically exported in the shell running pytest):
    they are read when a setting is resolved (config.py), not at import. The GPU tests need them, so they are exempt."""
    if request.node.get_closest_marker("gpu"):
        return
    for var in ("TUNER_ENV_SETUP", "TUNER_WORKDIR", "TUNER_DATASET", "TUNER_PARAMETER_FILE", "TUNER_GPU", "TUNE_SPACE_DIR", "OUTPUT_DIR"):
        monkeypatch.delenv(var, raising=False)


def make_trace(rows):
    """rows: iterable of (kernel_name, start_ns, end_ns) -> normalized kernel table."""
    df = pd.DataFrame(list(rows), columns=["Kernel_Name", "StartNs", "EndNs"])
    df["DurationMs"] = (df["EndNs"] - df["StartNs"]) / 1e6
    return df[TRACE_COLUMNS]


def event_rows(t0, kernels):
    """kernels: list of (short_name, start_offset_ms, end_offset_ms); appends the delimiter
    right after the last kernel. Returns rows for make_trace."""
    ms = 1_000_000
    rows = [(f"krnl_GPUTPC{name}", t0 + int(s * ms), t0 + int(e * ms)) for name, s, e in kernels]
    last_end = max(r[2] for r in rows)
    rows.append((LAST_KERNEL, last_end + ms, last_end + 2 * ms))
    return rows
