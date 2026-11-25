"""What the tuner detects on this node: GPU vendor, GPU model, device limits, profiler. Opt-in, needs a GPU node:

    python3 -m pytest -m gpu -s tests/test_gpu_detect.py

`-s` shows the report. Uses the same environment as o2gpu-tune: TUNER_ENV_SETUP, else TUNER_O2_DIR, else the
CMake cache of the build in TUNER_WORKDIR (with o2gpu-tune's default when unset). Run it from a clean shell, without sourcing prepare.sh.
Takes well under a minute (a few small hipcc/nvcc compilations).
"""
import glob
import os
import shutil
import subprocess

import pytest

from O2GPU_autotuner import environment
from O2GPU_autotuner.benchmark_backend.benchmarkBackend import BenchmarkBackend

pytestmark = pytest.mark.gpu

TOOLS = ["python3", "nvidia-smi", "rocm-smi", "rocminfo", "hipcc", "nvcc", "rocprofv2", "nsys", "root"]


@pytest.fixture(scope="module")
def prepared_env():
    from O2GPU_autotuner.tune import TUNER_WORKDIR   # same default as o2gpu-tune
    env, setup = environment.resolve_and_load(None, os.path.realpath(TUNER_WORKDIR))
    print(f"\n[setup] {setup or 'none: the current environment'}")
    return env


@pytest.fixture(scope="module")
def vendor(prepared_env):
    detected = BenchmarkBackend._detect_GPUs_vendor(debug=True, env=prepared_env)
    if detected is None:
        pytest.fail("no GPU vendor detected (see the warnings above); o2gpu-tune would need --backend")
    return detected


def failure(out):
    """The informative lines of a failure (Python's fatal errors end with a useless thread dump)."""
    lines = [l.strip() for l in out if l.strip() and "Current thread" not in l and "Python frame" not in l]
    return "FAILED: " + " | ".join(lines[:3])


def run(cmd, env=None):
    """(ok, last lines of output) of a command, never raising."""
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, env=env, timeout=120)
        out = (r.stdout + r.stderr).strip().splitlines()
        return r.returncode == 0, out
    except (OSError, subprocess.TimeoutExpired) as e:
        return False, [str(e)]


def test_report_tools(prepared_env):
    """Where each tool resolves in the tuner's own environment and in the prepared one (where ca/root/profilers run)."""
    print("\n[sysfs] GPUs by PCI vendor id:")
    for vfile in sorted(glob.glob("/sys/class/drm/card*/device/vendor")):
        card = vfile.split("/")[4]
        with open(vfile) as f:
            vid = f.read().strip()
        device = os.path.join(os.path.dirname(vfile), "device")
        did = open(device).read().strip() if os.path.exists(device) else "?"
        print(f"  {card}: vendor {vid} ({BenchmarkBackend.PCI_VENDORS.get(vid.lower(), 'other')}), device {did}")
    print(f"  -> {sorted(BenchmarkBackend._vendors_from_sysfs()) or 'none'}")

    print(f"\n{'tool':<11} {'tuner environment':<45} prepared environment")
    for tool in TOOLS:
        own = shutil.which(tool) or "-"
        prep = shutil.which(tool, path=prepared_env.get("PATH")) if prepared_env else own
        print(f"{tool:<11} {own:<45} {prep or '-'}")

    print("\n[smi] running the vendor tools:")
    for label, env in (("tuner", None), ("prepared", prepared_env)):
        for tool in ("nvidia-smi", "rocm-smi"):
            if BenchmarkBackend._which(tool, env):
                ok, out = run([tool], env)
                status = "ok" if ok else failure(out)
                print(f"  {tool} in the {label} environment: {status}")


def test_prepared_python_runs(prepared_env):
    """Python-script children (rocm-smi, ...) run with the first python3 on the prepared PATH, so it must start."""
    ok, out = run(["python3", "-c", "import sys; print(sys.version.split()[0], sys.prefix)"], prepared_env)
    print(f"\n[python3] in the prepared environment: {' '.join(out) if ok else failure(out)}")
    assert ok, f"python3 does not start in the prepared environment: {failure(out)}"


def test_vendor_and_model(vendor):
    cmd = ["nvidia-smi", "-L"] if vendor == "nvidia" else ["rocm-smi", "--showproductname"]
    ok, out = run(cmd)
    print(f"\n[vendor] {vendor}")
    print("\n".join("  " + line for line in out if line.strip() and not set(line) <= set("=-")))


def test_device_limits(vendor, prepared_env, capsys):
    """The queries run hipcc/nvcc in the prepared environment, as o2gpu-tune does. Fails if any fell back to a default."""
    if vendor == "amd":
        values = {"warp size": BenchmarkBackend._AMD_get_warp_size(prepared_env),
                  "compute units": BenchmarkBackend._AMD_get_number_of_compute_units(prepared_env),
                  **BenchmarkBackend._AMD_get_sm_limits(prepared_env)}
    else:
        values = {"warp size": BenchmarkBackend._NVIDIA_get_warp_size(),
                  "SMs": BenchmarkBackend._NVIDIA_get_number_of_streaming_multiprocessors(prepared_env),
                  **BenchmarkBackend._NVIDIA_get_sm_limits(prepared_env)}
    warnings = capsys.readouterr().out
    with capsys.disabled():
        print("\n[limits]")
        for name, value in values.items():
            print(f"  {name:<22} {value}")
        if warnings:
            print(warnings)
    assert "[WARN]" not in warnings, "a device query failed and a default was used (see above)"


def test_profiler(vendor, prepared_env):
    profiler = "nsys" if vendor == "nvidia" else "rocprofv2"
    ok, out = run([profiler, "--version"], prepared_env)
    print(f"\n[profiler] {profiler}: {out[-1] if out else ''}")
    assert ok, f"{profiler} --version failed in the prepared environment: {out[-3:]}"


def test_base_header_from_ca(vendor, prepared_env, tmp_path):
    """o2gpu-tune's default base header: ca prints its defaults (no RTC compile), the links are restored from
    O2's GPUParameters.csv, and every tune-space entry exists in the result. Needs ca in TUNER_WORKDIR."""
    import time
    from O2GPU_autotuner import base_header, tune
    workdir = os.path.realpath(tune.TUNER_WORKDIR)
    if not os.path.exists(os.path.join(workdir, "ca")):
        pytest.skip(f"no ca in {workdir}")
    backend = object.__new__(BenchmarkBackend)   # skip the device queries done above
    backend.env, backend.vRAM, backend.gpu_lang = prepared_env, 13000000000, "HIP" if vendor == "amd" else "CUDA"
    cwd = os.getcwd()
    os.chdir(workdir)
    try:
        t0 = time.time()
        path = tune.generate_base_header(backend, str(tmp_path), environment.find_o2_dir(workdir))
        elapsed = time.time() - t0
    finally:
        os.chdir(cwd)
    text = open(path).read()
    spaces = tune.load_spaces(tune.TUNE_SPACE_DIR, tune.discover_steps(tune.TUNE_SPACE_DIR))
    print(f"\n[base header] {len(base_header.parse_defines(text))} defines in {elapsed:.1f} s")
    assert base_header.missing_names(text, spaces) == [], base_header.format_missing(base_header.missing_names(text, spaces), path)
    assert elapsed < 30, "printing the launch bounds should not RTC-compile"
