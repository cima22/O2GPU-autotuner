"""Environment for the external programs the tuner runs (ca, root, profilers, hipcc/nvcc).

The O2 standalone environment (e.g. GPUTracking/Standalone/cmake/prepare.sh) sets PYTHONHOME,
PYTHONPATH and LD_LIBRARY_PATH for ALICE's own Python, which breaks any other Python started in
the same shell. Instead of running the tuner inside that environment, the tuner runs from a clean
shell and captures the environment produced by a setup command once, then passes it explicitly
to every child process. The tuner's own interpreter never sees it.

PYTHONHOME/PYTHONPATH are kept in the captured copy: ALICE's python3 comes first on its PATH and
cannot start without them, which breaks Python-script children such as rocm-smi. Children thus get
exactly the environment they would get in a shell where prepare.sh was sourced.
"""
import os
import shlex
import subprocess

ENV_VAR = "TUNER_ENV_SETUP"
O2_DIR_VAR = "TUNER_O2_DIR"
DISABLED = "none"   # TUNER_ENV_SETUP=none: do not load anything, inherit the current environment

# Path of the standalone environment script inside an O2 checkout.
PREPARE_SCRIPT = os.path.join("GPU", "GPUTracking", "Standalone", "cmake", "prepare.sh")
# CMake cache entries of the standalone build that point to <O2>/GPU/GPUTracking/Standalone.
_CMAKE_SOURCE_KEYS = ("GPUTrackingStandalone_SOURCE_DIR", "CMAKE_HOME_DIRECTORY")
_STANDALONE_SUFFIX = os.path.join("GPU", "GPUTracking", "Standalone")

_MARKER = "__O2GPU_AUTOTUNER_ENV__"

# Never handed to child processes: Python configuration of ALICE's interpreter (no child needs it,
# and it breaks any other Python a child might start) and shell bookkeeping of the capture shell.
DROPPED = ("PWD", "OLDPWD", "SHLVL", "_")   # shell bookkeeping of the capturing bash, meaningless for children


def capture_env(setup, timeout=300):
    """Run the shell snippet `setup` in a bash subshell and return the environment it produces.

    `setup` is sourced in the snippet's own shell, e.g.
        cd ~/alice && source O2/GPU/GPUTracking/Standalone/cmake/prepare.sh
    so `cd`, `source` and scripts that use `return` work. Anything the snippet prints is ignored.
    Raises RuntimeError if the snippet fails (non-zero status of its last command) or times out.
    The current process' environment is not modified.
    """
    script = f'{setup}\n__rc=$?\n[ "$__rc" -eq 0 ] || exit "$__rc"\nprintf "%s\\0" {_MARKER}\nenv -0\n'
    try:
        result = subprocess.run(["bash", "-c", script], capture_output=True, timeout=timeout)
    except subprocess.TimeoutExpired as e:
        raise RuntimeError(f"Environment setup timed out after {timeout}s: {setup}") from e
    if result.returncode != 0:
        stderr = result.stderr.decode(errors="replace").strip()[-2000:]
        raise RuntimeError(f"Environment setup failed (exit {result.returncode}): {setup}\n{stderr}")
    marker = _MARKER.encode() + b"\0"
    if marker not in result.stdout:
        raise RuntimeError(f"Environment setup did not complete: {setup}")
    payload = result.stdout.split(marker, 1)[1]
    env = {}
    for entry in payload.split(b"\0"):
        if b"=" in entry:
            key, value = entry.decode(errors="surrogateescape").split("=", 1)
            env[key] = value
    for key in DROPPED:
        env.pop(key, None)
    return env


def load_env(setup):
    """Environment for child processes: captured from `setup`, or None (inherit the current
    environment, i.e. the previous behaviour) if no setup command is given."""
    if not setup:
        return None
    print(f"[INFO] Loading environment for ca/root/profilers: {setup}")
    env = capture_env(setup)
    print(f"[INFO] Environment loaded ({len(env)} variables)")
    return env


# --------------------------------------------------------------------------- finding prepare.sh

def find_o2_dir_from_build(workdir):
    """O2 checkout used to build the standalone `ca` in `workdir`, read from the CMake cache of the
    build (`<workdir>/build/CMakeCache.txt`, the usual layout, or `<workdir>/CMakeCache.txt`).
    Returns (o2_dir, cache_path), or (None, None) if it cannot be determined."""
    if not workdir:
        return None, None
    for cache in (os.path.join(workdir, "build", "CMakeCache.txt"), os.path.join(workdir, "CMakeCache.txt")):
        if not os.path.isfile(cache):
            continue
        entries = {}
        with open(cache, errors="replace") as f:
            for line in f:
                key, sep, value = line.partition("=")
                if sep:
                    entries[key.split(":", 1)[0].strip()] = value.strip()
        for key in _CMAKE_SOURCE_KEYS:
            source = os.path.normpath(entries.get(key, ""))
            if entries.get(key) and source.endswith(_STANDALONE_SUFFIX):
                return os.path.normpath(os.path.join(source, "..", "..", "..")), cache
    return None, None


def find_o2_dir(workdir):
    """The O2 checkout: $TUNER_O2_DIR, else the one recorded in the CMake cache of the build in `workdir`, else None."""
    o2_dir = os.getenv(O2_DIR_VAR)
    if o2_dir:
        return os.path.realpath(os.path.expanduser(o2_dir))
    return find_o2_dir_from_build(workdir)[0]


def setup_from_o2_dir(o2_dir):
    """Setup command sourcing <o2_dir>/GPU/GPUTracking/Standalone/cmake/prepare.sh. The script
    sources `sw/<arch>/...` relative to the current directory, so it is sourced from the directory
    containing `sw/`, which in the aliBuild layout is the parent of the O2 checkout."""
    o2_dir = os.path.abspath(os.path.expanduser(o2_dir))
    prepare = os.path.join(o2_dir, PREPARE_SCRIPT)
    base = os.path.dirname(o2_dir)
    if not os.path.isfile(prepare):
        raise RuntimeError(f"prepare.sh not found: {prepare}")
    if not os.path.isdir(os.path.join(base, "sw")):
        raise RuntimeError(f"No sw/ directory in {base} (the parent of {o2_dir}): prepare.sh sources sw/<arch>/... "
                           f"from there. Set {ENV_VAR} explicitly instead.")
    return f"cd {shlex.quote(base)} && source {shlex.quote(prepare)}"


def resolve_setup(explicit=None, workdir=None):
    """Decide which setup command to use. Returns (setup or None, origin description).

    1. `explicit` (--env-setup), else $TUNER_ENV_SETUP; the value "none" disables loading.
    2. $TUNER_O2_DIR: source prepare.sh of that O2 checkout (errors are raised).
    3. Derived from the CMake cache of the standalone build in `workdir` (TUNER_WORKDIR); if the
       derived paths are unusable, a warning is printed and nothing is loaded.
    4. None: child processes inherit the current environment.
    """
    if explicit is None:
        explicit = os.getenv(ENV_VAR)
    if explicit:
        if explicit.strip().lower() == DISABLED:
            return None, f"disabled ({ENV_VAR}=none), using the current environment"
        return explicit, f"--env-setup / ${ENV_VAR}"
    o2_dir = os.getenv(O2_DIR_VAR)
    if o2_dir:
        return setup_from_o2_dir(o2_dir), f"${O2_DIR_VAR}={o2_dir}"
    o2_dir, cache = find_o2_dir_from_build(workdir)
    if o2_dir:
        try:
            return setup_from_o2_dir(o2_dir), f"derived from {cache}"
        except RuntimeError as e:
            print(f"[WARNING] Could not derive the environment setup from {cache}: {e}")
    return None, f"no setup found ({ENV_VAR}, {O2_DIR_VAR} or CMakeCache.txt in TUNER_WORKDIR), using the current environment"


def resolve_and_load(explicit=None, workdir=None):
    """resolve_setup + load_env. Returns (env or None, setup or None)."""
    setup, origin = resolve_setup(explicit, workdir)
    print(f"[INFO] Environment for ca/root/profilers: {origin}")
    if setup is None:
        return None, None
    try:
        return load_env(setup), setup
    except RuntimeError as e:
        raise RuntimeError(f"{e}\n(setup from {origin}; set {ENV_VAR} to override it, or {ENV_VAR}=none to disable it)") from e


def line_buffered_output():
    """Write stdout/stderr line by line also when redirected to a file (e.g. `nohup o2gpu-tune ... > log &`),
    where Python would otherwise buffer them in large blocks and the log stays empty for a long time."""
    import sys
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(line_buffering=True)
        except (AttributeError, ValueError):   # replaced stream (e.g. pytest capture)
            pass
