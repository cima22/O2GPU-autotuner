"""Environment for child processes (TUNER_ENV_SETUP): captured once, passed explicitly,
never applied to the tuner's own interpreter."""
import os
import stat
import subprocess

import pytest

from O2GPU_autotuner import environment
from O2GPU_autotuner.benchmark_backend.benchmarkBackend import BenchmarkBackend


@pytest.fixture
def setup_script(tmp_path):
    """A prepare.sh look-alike: prints noise, exports variables (one multi-line), sets
    PYTHONHOME/PYTHONPATH like the ALICE environment, exports a bash function, uses `return`."""
    script = tmp_path / "prepare.sh"
    script.write_text(
        'echo "noise on stdout"\n'
        'echo "noise on stderr" >&2\n'
        'export O2GPU_TEST_FOO=bar\n'
        'export O2GPU_TEST_MULTI="line1\nline2"\n'
        'export O2GPU_TEST_PATH_PREFIX="$PWD"\n'
        'export PYTHONHOME=/broken/python/home\n'
        'export PYTHONPATH=/broken/python/path\n'
        'o2gpu_test_func() {\n  echo hi\n}\n'
        'export -f o2gpu_test_func\n'
        'return 0\n'
    )
    return script


def executable(path, body="#!/bin/sh\nexit 0\n"):
    path.write_text(body)
    path.chmod(path.stat().st_mode | stat.S_IXUSR)
    return path


# ---------------------------------------------------------------- capture_env

def test_capture_exports_variables(setup_script):
    env = environment.capture_env(f"source {setup_script}")
    assert env["O2GPU_TEST_FOO"] == "bar"
    assert env["O2GPU_TEST_MULTI"] == "line1\nline2"


def test_capture_drops_shell_bookkeeping(setup_script):
    env = environment.capture_env(f"source {setup_script}")
    for var in ("PWD", "OLDPWD", "SHLVL", "_"):
        assert var not in env


def test_capture_keeps_python_configuration(setup_script, monkeypatch):
    # Regression: dropping them left ALICE's python3 first on PATH but unable to start
    # ("Fatal Python error: init_fs_encoding"), which broke rocm-smi in the prepared environment.
    monkeypatch.delenv("PYTHONHOME", raising=False)
    env = environment.capture_env(f"source {setup_script}")
    assert env["PYTHONHOME"] == "/broken/python/home" and env["PYTHONPATH"] == "/broken/python/path"
    assert "PYTHONHOME" not in os.environ, "the tuner's own environment must stay untouched"


def test_capture_keeps_exported_functions(setup_script):
    env = environment.capture_env(f"source {setup_script}")
    func = next(k for k in env if "o2gpu_test_func" in k)
    assert "echo hi" in env[func]
    out = subprocess.run(["bash", "-c", "o2gpu_test_func"], env=env, capture_output=True, text=True)
    assert out.stdout.strip() == "hi"


def test_capture_ignores_printed_noise(setup_script):
    env = environment.capture_env(f"source {setup_script}")
    printed = ("noise on stdout", "noise on stderr")
    assert not any(p in k or p in v for k, v in env.items() for p in printed)


def test_capture_runs_snippet_in_its_own_directory(setup_script, tmp_path):
    other = tmp_path / "alice"
    other.mkdir()
    before = os.getcwd()
    env = environment.capture_env(f"cd {other} && source {setup_script}")
    assert env["O2GPU_TEST_PATH_PREFIX"] == str(other)   # prepare.sh uses `pwd`/sw
    assert os.getcwd() == before


def test_capture_does_not_touch_current_process(setup_script):
    environment.capture_env(f"source {setup_script}")
    assert "O2GPU_TEST_FOO" not in os.environ


def test_capture_inherits_current_environment(monkeypatch):
    monkeypatch.setenv("O2GPU_TEST_PARENT", "kept")
    assert environment.capture_env("true")["O2GPU_TEST_PARENT"] == "kept"


def test_capture_failing_setup_raises(tmp_path):
    bad = tmp_path / "bad.sh"
    bad.write_text('echo "aliBuild architecture failed" >&2\nreturn 4\n')
    with pytest.raises(RuntimeError, match=r"exit 4[\s\S]*aliBuild architecture failed"):
        environment.capture_env(f"source {bad}")


def test_capture_failing_command_in_chain_raises(tmp_path):
    with pytest.raises(RuntimeError, match="exit"):
        environment.capture_env(f"cd {tmp_path / 'does-not-exist'} && true")


def test_capture_timeout():
    with pytest.raises(RuntimeError, match="timed out"):
        environment.capture_env("sleep 5", timeout=0.5)


def test_load_env_without_setup_inherits():
    assert environment.load_env(None) is None
    assert environment.load_env("") is None


def test_load_env_with_setup(setup_script, capsys):
    env = environment.load_env(f"source {setup_script}")
    assert env["O2GPU_TEST_FOO"] == "bar"
    assert "Environment loaded" in capsys.readouterr().out


# ---------------------------------------------------------------- backend passes it on

def test_run_and_log_uses_given_env(tmp_path):
    log = tmp_path / "global.log"
    env = {"PATH": os.environ["PATH"], "O2GPU_TEST_FOO": "from-setup"}
    BenchmarkBackend._run_and_log(["bash", "-c", "echo FOO=$O2GPU_TEST_FOO PYHOME=${PYTHONHOME:-unset}"],
                                  str(log), str(tmp_path / "run.log"), env=env)
    assert "FOO=from-setup PYHOME=unset" in log.read_text()


def test_run_and_log_without_env_inherits(tmp_path, monkeypatch):
    monkeypatch.setenv("O2GPU_TEST_FOO", "from-parent")
    log = tmp_path / "global.log"
    BenchmarkBackend._run_and_log(["bash", "-c", "echo FOO=$O2GPU_TEST_FOO"], str(log), str(tmp_path / "run.log"))
    assert "FOO=from-parent" in log.read_text()


def test_run_and_log_failure_keeps_output(tmp_path):
    log = tmp_path / "global.log"
    with pytest.raises(RuntimeError, match="return code 3"):
        BenchmarkBackend._run_and_log(["bash", "-c", "echo before-crash; exit 3"], str(log), str(tmp_path / "run.log"))
    assert "before-crash" in log.read_text() and "Benchmark crashed" in log.read_text()


def test_vendor_from_smi_searches_env_path(tmp_path):
    tools = tmp_path / "gpu-system" / "bin"
    tools.mkdir(parents=True)
    executable(tools / "rocm-smi")
    empty = tmp_path / "empty"
    empty.mkdir()
    assert BenchmarkBackend._vendor_from_smi(env={"PATH": str(tools)}) == "amd"
    executable(tools / "nvidia-smi")
    assert BenchmarkBackend._vendor_from_smi(env={"PATH": str(tools)}) == "nvidia"
    assert BenchmarkBackend._vendor_from_smi(env={"PATH": str(empty)}) is None


def test_vendor_from_smi_reports_failing_tool(tmp_path, capsys):
    # Regression: rocm-smi (a Python script) failed in the ALICE environment and detection said only
    # "found but not working properly", then the backend was left half-built.
    tools = tmp_path / "bin"
    tools.mkdir()
    executable(tools / "rocm-smi", "#!/bin/sh\necho 'Fatal Python error: init_fs_encoding' >&2; exit 1\n")
    assert BenchmarkBackend._vendor_from_smi(env={"PATH": str(tools)}) is None
    out = capsys.readouterr().out
    assert "rocm-smi found but failed in the prepared environment" in out and "init_fs_encoding" in out


def fake_drm(root, *vendor_ids):
    for i, vid in enumerate(vendor_ids):
        device = root / f"card{i}" / "device"
        device.mkdir(parents=True)
        (device / "vendor").write_text(vid + "\n")
    return str(root)


def fake_pci(root, *devices):
    """devices: (class, vendor) of PCI devices."""
    for i, (cls, vid) in enumerate(devices):
        device = root / f"0000:{i:02x}:00.0"
        device.mkdir(parents=True)
        (device / "class").write_text(cls + "\n")
        (device / "vendor").write_text(vid + "\n")
    return str(root)


def test_vendors_from_sysfs(tmp_path):
    nopci = str(tmp_path / "nopci")
    assert BenchmarkBackend._vendors_from_sysfs(fake_drm(tmp_path / "a", "0x1002", "0x1002", "0x1a03"), nopci) == {"amd"}
    assert BenchmarkBackend._vendors_from_sysfs(fake_drm(tmp_path / "n", "0x10de"), nopci) == {"nvidia"}
    assert BenchmarkBackend._vendors_from_sysfs(str(tmp_path / "missing"), nopci) == set()


def test_vendors_from_pci_without_drm_nodes(tmp_path):
    # Regression (epn035 on Alma 10): no vendor from /sys/class/drm, and the ROCm of alidist has no rocm-smi.
    pci = fake_pci(tmp_path / "pci", ("0x038000", "0x1002"), ("0x030000", "0x1a03"), ("0x020000", "0x10de"))
    assert BenchmarkBackend._vendors_from_sysfs(str(tmp_path / "nodrm"), pci) == {"amd"}   # a NIC is not a GPU
    assert BenchmarkBackend._vendors_from_sysfs(str(tmp_path / "nodrm"), fake_pci(tmp_path / "acc", ("0x120000", "0x10de"))) == {"nvidia"}


def test_amd_smi_is_a_fallback(tmp_path, capsys):
    tools = tmp_path / "bin"
    tools.mkdir()
    executable(tools / "amd-smi", '#!/bin/sh\n[ "$1" = list ] || exit 2\n')
    assert BenchmarkBackend._vendor_from_smi(env={"PATH": str(tools)}) == "amd"


def test_failed_detection_says_what_it_saw(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("PATH", str(tmp_path / "nothing"))
    assert BenchmarkBackend._detect_GPUs_vendor(env={"PATH": str(tmp_path / "nothing")}, drm_root=str(tmp_path / "d"),
                                                pci_root=str(tmp_path / "p")) is None
    assert "no AMD or NVIDIA GPU" in capsys.readouterr().out


def test_detection_prefers_sysfs_over_broken_smi(tmp_path, monkeypatch):
    tools = tmp_path / "bin"
    tools.mkdir()
    executable(tools / "rocm-smi", "#!/bin/sh\nexit 1\n")
    monkeypatch.setenv("PATH", str(tools))
    drm = fake_drm(tmp_path / "drm", "0x1002")
    assert BenchmarkBackend._detect_GPUs_vendor(env={"PATH": str(tools)}, drm_root=drm, pci_root=str(tmp_path / "nopci")) == "amd"


def test_detection_tries_own_environment_before_prepared_one(tmp_path, monkeypatch):
    system, prepared = tmp_path / "system", tmp_path / "prepared"
    system.mkdir()
    prepared.mkdir()
    executable(system / "rocm-smi")                  # works with the system python3
    executable(prepared / "rocm-smi", "#!/bin/sh\nexit 1\n")      # breaks with ALICE's python3
    monkeypatch.setenv("PATH", str(system))
    nodrm = str(tmp_path / "nodrm")
    assert BenchmarkBackend._detect_GPUs_vendor(env={"PATH": str(prepared)}, drm_root=nodrm, pci_root=nodrm) == "amd"
    monkeypatch.setenv("PATH", str(tmp_path / "nothing"))
    executable(prepared / "nvidia-smi")
    assert BenchmarkBackend._detect_GPUs_vendor(env={"PATH": str(prepared)}, drm_root=nodrm, pci_root=nodrm) == "nvidia"
    assert BenchmarkBackend._detect_GPUs_vendor(env={"PATH": str(tmp_path / "nothing")}, drm_root=nodrm, pci_root=nodrm) is None


def test_unknown_vendor_is_an_error(tmp_path, monkeypatch):
    monkeypatch.setattr(BenchmarkBackend, "_detect_GPUs_vendor", staticmethod(lambda *a, **k: None))
    with pytest.raises(RuntimeError, match="--backend amd or --backend nvidia"):
        BenchmarkBackend(str(tmp_path / "out"))


def fake_compiler(tmp_path, name, program_output, fail=False):
    """A `name` (hipcc / nvcc) on a PATH of its own: copies the query source next to the program it "builds" (so
    tests can read it) and makes a program printing `program_output`; or fails like a broken toolchain."""
    tools = tmp_path / "bin"
    tools.mkdir(exist_ok=True)
    body = ('echo "fatal error: hip/hip_runtime.h: No such file" >&2; exit 1' if fail else
            f'cp "$1" "{tmp_path}/source"; printf \'#!/bin/sh\\necho "{program_output}"\\n\' > "$3"; chmod +x "$3"')
    (tools / name).write_text(f"#!/bin/sh\n{body}\n")
    (tools / name).chmod(0o755)
    return {**os.environ, "PATH": f"{tools}:{os.environ['PATH']}"}


def test_device_query_compiles_and_parses(tmp_path):
    env = fake_compiler(tmp_path, "hipcc", "64 60 2560 1024 65536 65536 32")
    props = BenchmarkBackend._device_query("amd", env, device=3)
    assert props == {"warp_size": 64, "multiprocessors": 60, "max_threads_per_sm": 2560, "max_threads_per_block": 1024,
                     "registers_per_sm": 65536, "shared_mem_per_sm": 65536, "max_blocks_per_sm": 32}
    source = (tmp_path / "source").read_text()
    assert "hipGetDeviceProperties(&p, 3)" in source   # the selected GPU, not always device 0


def test_device_query_builds_in_a_private_directory(tmp_path):
    # Regression: the query programs were written to fixed /tmp paths shared by every run and user on the node.
    env = fake_compiler(tmp_path, "nvcc", "32 132 2048 1024 65536 233472 32")
    tools = tmp_path / "bin"
    (tools / "nvcc").write_text((tools / "nvcc").read_text().replace('cp "$1"', 'echo "$1" > "' + str(tmp_path) + '/where"; cp "$1"'))
    assert BenchmarkBackend._device_query("nvidia", env)["warp_size"] == 32
    used = (tmp_path / "where").read_text().strip()
    assert os.path.basename(os.path.dirname(used)).startswith("o2gpu_device_query_") and not os.path.exists(used)


@pytest.mark.parametrize("fail, output", [(True, ""), (False, "garbage"), (False, "64 60")])
def test_device_query_warns_on_fallback(tmp_path, capsys, fail, output):
    env = fake_compiler(tmp_path, "hipcc", output, fail=fail)
    assert BenchmarkBackend._device_query("amd", env) is None
    out = capsys.readouterr().out
    assert "[WARN] Could not query the properties of GPU 0 with hipcc" in out
    if fail:
        assert "No such file" in out


def test_device_query_without_compiler(tmp_path, capsys):
    assert BenchmarkBackend._device_query("amd", {"PATH": str(tmp_path)}) is None
    assert "Could not query" in capsys.readouterr().out


@pytest.mark.parametrize("vendor, output, expected", [
    ("amd", "64 60 2560 1024 65536 65536 32",
     (64, {"max_threads_per_sm": 2560, "max_threads_per_block": 1024, "registers_per_sm": -1, "shared_mem_per_sm": 65536, "max_blocks_per_sm": 24})),
    ("nvidia", "32 132 2048 1024 65536 233472 32",
     (32, {"max_threads_per_sm": 2048, "max_threads_per_block": 1024, "registers_per_sm": 65536, "shared_mem_per_sm": 233472, "max_blocks_per_sm": 32})),
])
def test_device_limits(tmp_path, vendor, output, expected):
    env = fake_compiler(tmp_path, "hipcc" if vendor == "amd" else "nvcc", output)
    assert BenchmarkBackend.device_limits(vendor, env) == expected


def test_device_limits_defaults(tmp_path):
    env = fake_compiler(tmp_path, "hipcc", "", fail=True)
    warp, limits = BenchmarkBackend.device_limits("amd", env)
    assert warp == 64 and limits["max_threads_per_sm"] == 2048 and limits["registers_per_sm"] == -1


def test_profiler_check_uses_env(tmp_path):
    tools = tmp_path / "bin"
    tools.mkdir()
    executable(tools / "nsys")
    BenchmarkBackend._detect_profiler("nsys", env={"PATH": str(tools)})
    with pytest.raises(FileNotFoundError):
        BenchmarkBackend._detect_profiler("nsys", env={"PATH": str(tmp_path)})


# ---------------------------------------------------------------- automatic setup (TUNER_O2_DIR / CMake cache)

def make_alice_tree(root, with_sw=True, with_prepare=True):
    """Fake aliBuild layout: <root>/O2 (sources with prepare.sh), <root>/sw, and a standalone build
    in <root>/standalone (ca installed there, CMake build in standalone/build)."""
    o2 = root / "O2"
    standalone_src = o2 / "GPU" / "GPUTracking" / "Standalone"
    (standalone_src / "cmake").mkdir(parents=True)
    if with_prepare:
        # like the real script: sources sw/<arch>/... relative to the current directory
        (standalone_src / "cmake" / "prepare.sh").write_text(
            'source sw/arch/ROOT/latest/etc/profile.d/init.sh || return 1\n')
    if with_sw:
        init = root / "sw" / "arch" / "ROOT" / "latest" / "etc" / "profile.d"
        init.mkdir(parents=True)
        (init / "init.sh").write_text('export O2GPU_TEST_ROOTSYS="$PWD/sw/arch/ROOT"\nexport PYTHONHOME=/alice/python\n')
    workdir = root / "standalone"
    (workdir / "build").mkdir(parents=True)
    executable(workdir / "ca")
    return o2, standalone_src, workdir


def write_cache(path, source_dir, key="GPUTrackingStandalone_SOURCE_DIR:STATIC"):
    path.write_text(
        "# This is the CMakeCache file.\n"
        "//Value Computed by CMake\n"
        "CMAKE_PROJECT_NAME:STATIC=GPUTrackingStandalone\n"
        f"{key}={source_dir}\n"
        "CMAKE_INSTALL_PREFIX:PATH=/somewhere\n"
    )


def test_find_o2_dir_in_build_subdir(tmp_path):
    o2, src, workdir = make_alice_tree(tmp_path)
    write_cache(workdir / "build" / "CMakeCache.txt", src)
    assert environment.find_o2_dir_from_build(str(workdir)) == (str(o2), str(workdir / "build" / "CMakeCache.txt"))


def test_find_o2_dir_in_workdir(tmp_path):
    o2, src, workdir = make_alice_tree(tmp_path)
    write_cache(workdir / "CMakeCache.txt", src)
    assert environment.find_o2_dir_from_build(str(workdir))[0] == str(o2)


def test_find_o2_dir_prefers_build_subdir(tmp_path):
    o2, src, workdir = make_alice_tree(tmp_path)
    write_cache(workdir / "build" / "CMakeCache.txt", src)
    write_cache(workdir / "CMakeCache.txt", "/elsewhere/O2/GPU/GPUTracking/Standalone")
    assert environment.find_o2_dir_from_build(str(workdir))[0] == str(o2)


def test_find_o2_dir_falls_back_to_cmake_home_directory(tmp_path):
    o2, src, workdir = make_alice_tree(tmp_path)
    write_cache(workdir / "build" / "CMakeCache.txt", src, key="CMAKE_HOME_DIRECTORY:INTERNAL")
    assert environment.find_o2_dir_from_build(str(workdir))[0] == str(o2)


def test_find_o2_dir_ignores_unrelated_cmake_projects(tmp_path):
    _, _, workdir = make_alice_tree(tmp_path)
    write_cache(workdir / "build" / "CMakeCache.txt", "/some/other/project", key="CMAKE_HOME_DIRECTORY:INTERNAL")
    assert environment.find_o2_dir_from_build(str(workdir)) == (None, None)


def test_find_o2_dir_without_cache(tmp_path):
    assert environment.find_o2_dir_from_build(str(tmp_path)) == (None, None)
    assert environment.find_o2_dir_from_build(None) == (None, None)


def test_setup_from_o2_dir_sources_from_parent_with_sw(tmp_path):
    o2, _, _ = make_alice_tree(tmp_path)
    setup = environment.setup_from_o2_dir(str(o2))
    env = environment.capture_env(setup)
    assert env["O2GPU_TEST_ROOTSYS"] == str(tmp_path / "sw" / "arch" / "ROOT")   # relative sw/ resolved from <root>
    assert env["PYTHONHOME"] == "/alice/python"


def test_setup_from_o2_dir_quotes_paths(tmp_path):
    root = tmp_path / "my alice"
    root.mkdir()
    o2, _, _ = make_alice_tree(root)
    env = environment.capture_env(environment.setup_from_o2_dir(str(o2)))
    assert env["O2GPU_TEST_ROOTSYS"] == str(root / "sw" / "arch" / "ROOT")


def test_setup_from_o2_dir_missing_prepare(tmp_path):
    o2, _, _ = make_alice_tree(tmp_path, with_prepare=False)
    with pytest.raises(RuntimeError, match="prepare.sh not found"):
        environment.setup_from_o2_dir(str(o2))


def test_setup_from_o2_dir_missing_sw(tmp_path):
    o2, _, _ = make_alice_tree(tmp_path, with_sw=False)
    with pytest.raises(RuntimeError, match="No sw/ directory"):
        environment.setup_from_o2_dir(str(o2))


def test_resolve_explicit_wins(tmp_path, monkeypatch):
    o2, src, workdir = make_alice_tree(tmp_path)
    write_cache(workdir / "build" / "CMakeCache.txt", src)
    monkeypatch.setenv("TUNER_ENV_SETUP", "from-env-var")
    monkeypatch.setenv("TUNER_O2_DIR", str(o2))
    assert environment.resolve_setup("from-cli", str(workdir))[0] == "from-cli"
    assert environment.resolve_setup(None, str(workdir))[0] == "from-env-var"


def test_resolve_o2_dir_variable(tmp_path, monkeypatch):
    o2, _, workdir = make_alice_tree(tmp_path)          # no CMake cache: only TUNER_O2_DIR can work
    monkeypatch.setenv("TUNER_O2_DIR", str(o2))
    setup, origin = environment.resolve_setup(None, str(workdir))
    assert setup == environment.setup_from_o2_dir(str(o2)) and "TUNER_O2_DIR" in origin


def test_resolve_invalid_o2_dir_variable_raises(tmp_path, monkeypatch):
    monkeypatch.setenv("TUNER_O2_DIR", str(tmp_path / "nope"))
    with pytest.raises(RuntimeError, match="prepare.sh not found"):
        environment.resolve_setup(None, None)


def test_resolve_derives_from_cmake_cache(tmp_path):
    o2, src, workdir = make_alice_tree(tmp_path)
    write_cache(workdir / "build" / "CMakeCache.txt", src)
    setup, origin = environment.resolve_setup(None, str(workdir))
    assert setup == environment.setup_from_o2_dir(str(o2))
    assert "CMakeCache.txt" in origin


def test_resolve_unusable_derivation_warns_and_inherits(tmp_path, capsys):
    o2, src, workdir = make_alice_tree(tmp_path, with_sw=False)
    write_cache(workdir / "build" / "CMakeCache.txt", src)
    assert environment.resolve_setup(None, str(workdir))[0] is None
    assert "[WARNING] Could not derive" in capsys.readouterr().out


def test_resolve_nothing_found_inherits(tmp_path):
    setup, origin = environment.resolve_setup(None, str(tmp_path))
    assert setup is None and "current environment" in origin


@pytest.mark.parametrize("value", ["none", "NONE", " None "])
def test_resolve_none_disables_even_if_derivable(tmp_path, monkeypatch, value):
    o2, src, workdir = make_alice_tree(tmp_path)
    write_cache(workdir / "build" / "CMakeCache.txt", src)
    monkeypatch.setenv("TUNER_O2_DIR", str(o2))
    assert environment.resolve_setup(value, str(workdir))[0] is None
    monkeypatch.setenv("TUNER_ENV_SETUP", value)
    assert environment.resolve_setup(None, str(workdir))[0] is None


def test_resolve_and_load_end_to_end(tmp_path, capsys):
    o2, src, workdir = make_alice_tree(tmp_path)
    write_cache(workdir / "build" / "CMakeCache.txt", src)
    env, setup = environment.resolve_and_load(None, str(workdir))
    assert env["O2GPU_TEST_ROOTSYS"] == str(tmp_path / "sw" / "arch" / "ROOT")
    assert setup == environment.setup_from_o2_dir(str(o2))
    assert "derived from" in capsys.readouterr().out


def test_resolve_and_load_failure_explains_override(tmp_path):
    o2, src, workdir = make_alice_tree(tmp_path)
    (src / "cmake" / "prepare.sh").write_text('echo "Error obtaining aliBuild architecture" >&2\nreturn 1\n')
    write_cache(workdir / "build" / "CMakeCache.txt", src)
    with pytest.raises(RuntimeError, match=r"aliBuild architecture[\s\S]*TUNER_ENV_SETUP=none"):
        environment.resolve_and_load(None, str(workdir))


def test_resolve_and_load_disabled():
    assert environment.resolve_and_load("none", None) == (None, None)


def test_line_buffered_output_when_redirected(tmp_path):
    # Regression: `nohup o2gpu-tune ... > log &` showed nothing for minutes, the output sitting in Python's buffer.
    import subprocess
    import sys
    log = tmp_path / "log"
    code = ("import time; from O2GPU_autotuner import environment; environment.line_buffered_output(); "
            "print('started'); time.sleep(5)")
    with open(log, "w") as f:
        p = subprocess.Popen([sys.executable, "-c", code], stdout=f, stderr=subprocess.STDOUT, env={**os.environ, "PYTHONUNBUFFERED": ""})
    try:
        for _ in range(40):
            if log.read_text():
                break
            __import__("time").sleep(0.1)
        assert log.read_text() == "started\n"
    finally:
        p.kill()
