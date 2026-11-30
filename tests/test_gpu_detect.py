"""What the tuner detects on this node: GPU vendor, GPU model, device limits, profiler. Opt-in, needs a GPU node:

    python3 -m pytest -m gpu -s tests/test_gpu_detect.py

`-s` shows the report. Uses the same environment as o2gpu-tune: TUNER_ENV_SETUP, else TUNER_O2_DIR, else the
CMake cache of the build in TUNER_WORKDIR (with o2gpu-tune's default when unset). TUNER_GPU selects the GPU. Run it from a clean shell, without sourcing prepare.sh.
Takes well under a minute (a few small hipcc/nvcc compilations).
"""
import glob
import os
import shutil
import subprocess

import pytest

from O2GPU_autotuner import config, environment
from O2GPU_autotuner.benchmark_backend.benchmarkBackend import BenchmarkBackend

pytestmark = pytest.mark.gpu

TOOLS = ["python3", "nvidia-smi", "rocm-smi", "amd-smi", "rocminfo", "hipcc", "nvcc", "rocprofv3", "rocprofv2", "nsys", "root"]


@pytest.fixture(scope="module")
def prepared_env():
    env, setup = environment.resolve_and_load(None, config.workdir())   # same default as o2gpu-tune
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
    lines = [line.strip() for line in out if line.strip() and "Current thread" not in line and "Python frame" not in line]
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
    """The query compiles a program with hipcc/nvcc in the prepared environment, as o2gpu-tune does.
    Fails if it fell back to defaults."""
    device = config.gpu() or 0
    props = BenchmarkBackend._device_query(vendor, prepared_env, device)
    warp, limits = BenchmarkBackend.device_limits(vendor, prepared_env, device)
    warnings = capsys.readouterr().out
    with capsys.disabled():
        print(f"\n[device {device}] queried properties:")
        for name, value in (props or {}).items():
            print(f"  {name:<22} {value}")
        print(f"[limits used by the tuner] warp size {warp}, {limits}")
        if warnings:
            print(warnings)
    assert props is not None and "[WARN]" not in warnings, "the device query failed and defaults were used (see above)"


def test_profiler(vendor, prepared_env):
    import shutil
    path = prepared_env.get("PATH")
    profiler = "nsys" if vendor == "nvidia" else ("rocprofv3" if shutil.which("rocprofv3", path=path)
                                                 or not shutil.which("rocprofv2", path=path) else "rocprofv2")
    ok, out = run([profiler, "--version"], prepared_env)
    print(f"\n[profiler] {profiler}: {out[-1] if out else ''}")
    assert ok, f"{profiler} --version failed in the prepared environment: {out[-3:]}"


def test_base_header_from_ca(vendor, prepared_env, tmp_path):
    """o2gpu-tune's default base header: ca prints its defaults (no RTC compile), the links are restored from
    O2's GPUParameters.csv, and every tune-space entry exists in the result. Needs ca in TUNER_WORKDIR."""
    import time

    from O2GPU_autotuner import base_header
    from O2GPU_autotuner import spaces as tune_spaces
    workdir = config.workdir()
    if not os.path.exists(os.path.join(workdir, "ca")):
        pytest.skip(f"no ca in {workdir}")
    backend = object.__new__(BenchmarkBackend)   # skip the device queries done above
    backend.env, backend.vRAM, backend.gpu_lang = prepared_env, 13000000000, "HIP" if vendor == "amd" else "CUDA"
    backend.ca_dir, backend.gpu = workdir, config.gpu()
    t0 = time.time()
    path = base_header.generate_base_header(backend, str(tmp_path), environment.find_o2_dir(workdir))
    elapsed = time.time() - t0
    text = open(path).read()
    step_spaces = tune_spaces.load_spaces(config.tune_space_dir(), tune_spaces.discover_steps(config.tune_space_dir()))
    print(f"\n[base header] {len(base_header.parse_defines(text))} defines in {elapsed:.1f} s")
    assert base_header.missing_names(text, step_spaces) == [], base_header.format_missing(base_header.missing_names(text, step_spaces), path)
    assert elapsed < 30, "printing the launch bounds should not RTC-compile"
