import numpy as np
import pytest

from O2GPU_autotuner.benchmark_backend.benchmarkBackend import BenchmarkBackend
from O2GPU_autotuner.benchmark_backend.parsing import (
    detect_failing_kernels_amd, detect_failing_kernels_nvidia, parse_wall_times_ms,
)
from conftest import FIXTURES

RTC_OK = """GPU processing enabled
Created GPUReconstruction instance for device type HIP (3)
Cache file content outdated (launch bounds)
Starting HIP RTC Compilation
RTC Compilation finished (29.092610 seconds)
Storing RTC compilation result in cache file
"""


# ---------------------------------------------------------------- failing kernel detection

def test_amd_real_rtc_error_log():
    text = (FIXTURES / "amd" / "rtc_error.log").read_text()
    assert detect_failing_kernels_amd(text) == {"TrackletSelector", "NeighboursFinder"}


def test_amd_successful_rtc():
    assert detect_failing_kernels_amd(RTC_OK) == set()


def test_nvidia_detects_every_failing_kernel():
    # Regression: a greedy `.*` with DOTALL used to return only the last failing kernel.
    text = (FIXTURES / "nvidia" / "rtc_ptxas_error.log").read_text()
    assert detect_failing_kernels_nvidia(text) == {"NeighboursFinder", "TrackletSelector"}


def test_nvidia_ignores_ptxas_info_lines():
    text = "ptxas info    : Compiling entry function 'krnl_GPUTPCNeighboursCleaner' for 'sm_90'\n"
    assert detect_failing_kernels_nvidia(text) == set()


def test_nvidia_successful_rtc():
    assert detect_failing_kernels_nvidia(RTC_OK.replace("HIP", "CUDA")) == set()


def test_kernel_variant_names_are_kept_whole():
    text = "x.hip:1:2: error: local memory (1) exceeds limit (0) in 'krnl_GPUTPCCompressionKernels_step0attached'\n"
    assert detect_failing_kernels_amd(text) == {"CompressionKernels_step0attached"}


def test_backend_reads_log_files(tmp_path):
    log = tmp_path / "rtc.log"
    log.write_text((FIXTURES / "amd" / "rtc_error.log").read_text())
    assert BenchmarkBackend._AMD_detectFailingKernels(str(log)) == {"TrackletSelector", "NeighboursFinder"}
    log.write_text((FIXTURES / "nvidia" / "rtc_ptxas_error.log").read_text())
    assert BenchmarkBackend._NVIDIA_detectFailingKernels(str(log)) == {"NeighboursFinder", "TrackletSelector"}


def test_backend_missing_log_file(tmp_path):
    missing = str(tmp_path / "nope.log")
    assert BenchmarkBackend._AMD_detectFailingKernels(missing) == set()
    assert BenchmarkBackend._NVIDIA_detectFailingKernels(missing) == set()


# ---------------------------------------------------------------- wall times

def test_real_ca_output_wall_times():
    out = (FIXTURES / "amd" / "ca_sync_output.txt").read_text()
    np.testing.assert_allclose(parse_wall_times_ms(out), [4371.630, 5021.780, 5084.702])


def test_no_wall_times():
    assert parse_wall_times_ms(RTC_OK).size == 0


# ---------------------------------------------------------------- RTC logs

def test_rtc_keeps_every_attempt_in_history(tmp_path, monkeypatch):
    # Regression: rtc.log was rewritten on every compile and never copied anywhere, so only the last
    # failure survived. rtc.log must still hold only the latest attempt: failing kernels are read from it.
    monkeypatch.chdir(tmp_path)
    ca = tmp_path / "ca"
    ca.write_text('#!/bin/sh\nn=$(cat attempt 2>/dev/null || echo 0); n=$((n+1)); echo $n > attempt\n'
                  'echo "error in attempt $n"; exit 1\n')
    ca.chmod(0o755)
    backend = object.__new__(BenchmarkBackend)   # no GPU detection
    backend.output_folder, backend.env, backend.param_dump = str(tmp_path), None, "parameters.out"
    backend.gpu_lang, backend.vRAM = "HIP", 1
    for _ in range(2):
        with pytest.raises(RuntimeError, match="return code 1"):
            backend.rtc()
    latest = (tmp_path / "rtc.log").read_text()
    assert "attempt 2" in latest and "attempt 1" not in latest
    history = (tmp_path / "rtc_history.log").read_text()
    assert history.count("===== RTC ") == 2
    assert history.index("error in attempt 1") < history.index("error in attempt 2")
    assert history.count("Benchmark crashed") == 2
