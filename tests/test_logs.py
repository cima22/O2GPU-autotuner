import os

import numpy as np
import pytest
from conftest import FIXTURES

from O2GPU_autotuner import gpu
from O2GPU_autotuner.backend import (
    VENDORS,
    BenchmarkBackend,
    detect_failing_kernels_amd,
    detect_failing_kernels_nvidia,
    parse_wall_times_ms,
)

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


def test_backend_reads_the_rtc_log(tmp_path):
    amd, nvidia = bare_backend(tmp_path, tmp_path), bare_backend(tmp_path, tmp_path, vendor="nvidia")
    assert amd.detect_failing_kernels() == nvidia.detect_failing_kernels() == set()      # no RTC yet
    log = tmp_path / "logs" / "rtc.log"
    log.write_text((FIXTURES / "amd" / "rtc_error.log").read_text())
    assert amd.detect_failing_kernels() == {"TrackletSelector", "NeighboursFinder"}
    log.write_text((FIXTURES / "nvidia" / "rtc_ptxas_error.log").read_text())
    assert nvidia.detect_failing_kernels() == {"NeighboursFinder", "TrackletSelector"}


# ---------------------------------------------------------------- wall times

def test_real_ca_output_wall_times():
    out = (FIXTURES / "amd" / "ca_sync_output.txt").read_text()
    np.testing.assert_allclose(parse_wall_times_ms(out), [4371.630, 5021.780, 5084.702])


def test_no_wall_times():
    assert parse_wall_times_ms(RTC_OK).size == 0


# ---------------------------------------------------------------- RTC logs

def bare_backend(ca_dir, output, gpu=None, vendor="amd"):
    """A BenchmarkBackend without GPU detection and device queries."""
    backend = object.__new__(BenchmarkBackend)
    backend.output_folder, backend.env, backend.ca_dir, backend.gpu = str(output), None, str(ca_dir), gpu
    backend.vendor, backend.dataset, backend.sync = vendor, "ds", False
    backend.trace_file = str(output / VENDORS[vendor].trace_file)
    backend.scratch = str(output / "work")
    backend.param_dump, backend.rtc_cache_dir = str(output / "work" / "parameters.out"), str(output / "work" / "rtccache")
    backend.gpu_lang, backend.mem_size, backend.num_events, backend.num_runs = "HIP", 1, None, 3
    backend.log_dir = str(output / "logs")
    (output / "logs").mkdir(exist_ok=True)
    backend.ca_log, backend.rtc_log = str(output / "logs" / "ca.log"), str(output / "logs" / "rtc.log")
    (output / "work").mkdir(exist_ok=True)
    return backend


def test_rtc_keeps_every_attempt_in_history(tmp_path, monkeypatch):
    # Regression: rtc.log was rewritten on every compile and never copied anywhere, so only the last
    # failure survived. rtc.log must still hold only the latest attempt: failing kernels are read from it.
    ca = tmp_path / "ca"
    ca.write_text('#!/bin/sh\nn=$(cat attempt 2>/dev/null || echo 0); n=$((n+1)); echo $n > attempt\n'
                  'echo "error in attempt $n"; exit 1\n')
    ca.chmod(0o755)
    backend = bare_backend(tmp_path, tmp_path)
    for _ in range(2):
        with pytest.raises(RuntimeError, match="return code 1"):
            backend.rtc()
    latest = (tmp_path / "logs" / "rtc.log").read_text()
    assert "attempt 2" in latest and "attempt 1" not in latest
    history = (tmp_path / "logs" / "rtc_history.log").read_text()
    assert history.count("===== RTC ") == 2
    assert history.index("error in attempt 1") < history.index("error in attempt 2")
    assert history.count("Benchmark crashed") == 2


# ---------------------------------------------------------------- a run touches only its own files

def recording_ca(ca_dir):
    """A fake ca recording its arguments and current directory, printing a wall time."""
    ca = ca_dir / "ca"
    ca.write_text('#!/bin/sh\necho "cwd=$(pwd)" > "$(dirname "$0")/ca_call"; echo "$@" >> "$(dirname "$0")/ca_call"\n'
                  'echo "Total Wall Time: 1000 us"\n')
    ca.chmod(0o755)
    return ca_dir / "ca_call"


@pytest.mark.parametrize("gpu", [None, 2])
def test_ca_runs_in_its_directory_on_the_selected_gpu(tmp_path, gpu):
    ca_dir, output = tmp_path / "build", tmp_path / "run"
    ca_dir.mkdir(), output.mkdir()
    call = recording_ca(ca_dir)
    backend = bare_backend(ca_dir, output, gpu)
    stale = output / "work" / "rtccache" / "rtc.hip.cache"
    stale.parent.mkdir()
    stale.touch()
    backend.rtc()
    assert not stale.exists()   # ca would load it as the latest cache
    cwd, args = call.read_text().splitlines()
    assert cwd == f"cwd={ca_dir}"
    assert ("--gpuDevice 2" in args) == (gpu == 2)
    # the parameter dump and the RTC cache of this run, not ./parameters.out and ./rtccache of the build
    assert f"--RTCTECHloadLaunchBoundsFromFile {output}/work/parameters.out" in args
    assert f"--RTCTECHcacheFolder {output}/work/rtccache/" in args
    assert "-e ds" in args and "--noEvents" not in args     # compiled with the settings of the benchmark
    assert "--RTCTECHignoreCacheValid" not in args and "--sync" not in args
    backend.sync = True
    backend.get_wall_times(dump=str(output / "x.par"))
    cwd, args = call.read_text().splitlines()
    assert cwd == f"cwd={ca_dir}" and "-e ds" in args and ("--gpuDevice 2" in args) == (gpu == 2)
    assert args.split()[0] == "--sync"
    backend.get_wall_times(dump="x.par", cache_dir=str(output / "c"), options=["--PROCtpcCompressionGatherMode", "2"])
    args = call.read_text().splitlines()[1]
    assert f"--RTCTECHcacheFolder {output / 'c'}/" in args and args.endswith("--PROCtpcCompressionGatherMode 2")
    assert sorted(p.name for p in ca_dir.iterdir()) == ["ca", "ca_call"]   # nothing written into the build


def test_each_event_runs_several_times_without_the_first(tmp_path):
    """ca -n <events> --runs <runs> processes each event <runs> times in a row; the first run of each is a warm-up."""
    backend = bare_backend(tmp_path, tmp_path)
    backend.num_events, backend.num_runs = 3, 4
    assert backend._events_options() == ["-e", "ds", "--preloadEvents", "--runs", "4", "-n", "3"]
    assert backend.warm(list(range(12))) == [1, 2, 3, 5, 6, 7, 9, 10, 11]
    backend.num_events, backend.num_runs = None, 1   # all events, once: nothing to drop
    assert backend._events_options() == ["-e", "ds", "--preloadEvents", "--runs", "1"]
    assert backend.warm([5, 6]) == [5, 6]


def test_parameter_dump_written_without_shell(tmp_path):
    """The ROOT dump gets its input on stdin, with absolute paths, from the ca directory."""
    ca_dir, output = tmp_path / "build", tmp_path / "run"
    ca_dir.mkdir(), output.mkdir()
    tools = tmp_path / "bin"
    tools.mkdir()
    (tools / "root").write_text(f'#!/bin/sh\necho "cwd=$(pwd) args=$*" > {tmp_path}/root_call; cat >> {tmp_path}/root_call\n')
    (tools / "root").chmod(0o755)
    header = tmp_path / "base params.h"   # a space would have broken the old shell command
    header.write_text("#define GPUCA_LB_GPUTPCA 256, 2\n")
    backend = bare_backend(ca_dir, output)
    backend.env = {**os.environ, "PATH": f"{tools}:{os.environ['PATH']}"}
    backend.update_param_file({"A": {"block_size": 128, "blocks_per_sm": 0}}, str(header), dump_path=str(output / "d.par"))
    call = (tmp_path / "root_call").read_text().splitlines()
    rewritten = output / "work" / "base params.h"
    assert call[0] == f"cwd={ca_dir} args=-l -b"
    assert call[1:] == [f'#define PARAMETER_FILE "{rewritten}"', f'gInterpreter->AddIncludePath("{ca_dir}/include/GPU");',
                        f'.x {ca_dir}/share/GPU/tools/dumpGPUDefParam.C("{output}/d.par")', ".q"]
    assert rewritten.read_text() == "#define GPUCA_LB_GPUTPCA 128\n"
    assert header.read_text() == "#define GPUCA_LB_GPUTPCA 256, 2\n"   # the base header is never overwritten
    assert sorted(p.name for p in output.iterdir()) == ["logs", "work"]


# ---------------------------------------------------------------- AMD profiler: rocprofv3 (ROCm >= 7), else rocprofv2

def test_rocprofv3_kernel_trace_becomes_times_raw(tmp_path):
    backend = bare_backend(tmp_path, tmp_path)
    backend.profiler = "rocprofv3"
    (tmp_path / "times_raw_kernel_trace.csv").write_text("Kind,Kernel_Name\n")
    (tmp_path / "times_raw.csv").write_text("old\n")
    backend._postprocess_profiler_output()
    assert (tmp_path / "times_raw.csv").read_text() == "Kind,Kernel_Name\n"
    assert not (tmp_path / "times_raw_kernel_trace.csv").exists()


def test_rocprofv3_trace_in_a_subfolder_is_found(tmp_path):
    backend = bare_backend(tmp_path, tmp_path)
    backend.profiler = "rocprofv3"
    (tmp_path / "host" / "123").mkdir(parents=True)
    (tmp_path / "host" / "123" / "123_kernel_trace.csv").write_text("x\n")
    backend._postprocess_profiler_output()
    assert (tmp_path / "times_raw.csv").read_text() == "x\n"


def test_rocprofv3_without_trace_is_an_error(tmp_path):
    backend = bare_backend(tmp_path, tmp_path)
    backend.profiler = "rocprofv3"
    with pytest.raises(RuntimeError, match="no kernel trace"):
        backend._postprocess_profiler_output()


def test_amd_profiler_is_rocprofv3(tmp_path, monkeypatch):
    monkeypatch.setattr(gpu, "device_limits", lambda *a, **k: (64, {}, None))
    backend = BenchmarkBackend(str(tmp_path / "out"), backend="amd", env={"PATH": str(tmp_path)}, ca_dir=str(tmp_path))
    assert backend.profiler == "rocprofv3"
    assert backend.profiler_options[-1] == "--" and "--kernel-trace" in backend.profiler_options
