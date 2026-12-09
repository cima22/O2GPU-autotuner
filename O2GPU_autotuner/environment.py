"""Environment for the external programs the tuner runs (ca, root, profilers, hipcc/nvcc).

The O2 standalone environment (e.g. GPUTracking/Standalone/cmake/prepare.sh) sets PYTHONHOME,
PYTHONPATH and LD_LIBRARY_PATH for ALICE's own Python, which breaks any other Python started in
the same shell. Instead of running the tuner inside that environment, the tuner runs from a clean
shell and captures the environment produced by a setup command once, then passes it explicitly
to every child process. The tuner's own interpreter never sees it.

PYTHONHOME/PYTHONPATH are kept in the captured copy: ALICE's python3 comes first on its PATH and
cannot start without them, which breaks Python-script children. Children thus get
exactly the environment they would get in a shell where prepare.sh was sourced.
"""
import logging
import os
import shlex
import subprocess

log = logging.getLogger(__name__)

ENV_VAR = "TUNER_ENV_SETUP"
DISABLED = "none"   # --env-setup none: do not load anything, inherit the current environment

# Path of the standalone environment script inside an O2 checkout.
PREPARE_SCRIPT = os.path.join("GPU", "GPUTracking", "Standalone", "cmake", "prepare.sh")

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
    log.info(f"Loading environment for ca/root/profilers: {setup}")
    env = capture_env(setup)
    log.info(f"Environment loaded ({len(env)} variables)")
    return env


# --------------------------------------------------------------------------- finding prepare.sh

def find_o2_dir(workdir):
    """O2 checkout of the standalone `ca` in `workdir`: the target of the `src` link made by its install, else None.
    Only this link is resolved: `sw/` is next to the checkout as the build saw it, even if that is a link too."""
    link = os.path.join(workdir, "src") if workdir else ""
    if not os.path.islink(link):
        return None
    return os.path.normpath(os.path.join(workdir, os.readlink(link)))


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
                           "from there. Pass --env-setup explicitly instead.")
    return f"cd {shlex.quote(base)} && source {shlex.quote(prepare)}"


def resolve_setup(explicit=None, workdir=None):
    """Decide which setup command to use. Returns (setup or None, origin description).

    1. `explicit` (--env-setup), else $TUNER_ENV_SETUP; the value "none" disables loading.
    2. prepare.sh of the O2 checkout that `<workdir>/src` links to; if the
       derived paths are unusable, a warning is printed and nothing is loaded.
    3. None: child processes inherit the current environment.
    """
    explicit = explicit or os.getenv(ENV_VAR)
    if explicit:
        if explicit.strip().lower() == DISABLED:
            return None, "disabled (--env-setup none), using the current environment"
        return explicit, f"--env-setup / ${ENV_VAR}"
    o2_dir = find_o2_dir(workdir)
    if o2_dir:
        try:
            return setup_from_o2_dir(o2_dir), f"derived from {workdir}/src"
        except RuntimeError as e:
            log.warning(f"Could not derive the environment setup from {workdir}/src: {e}")
    return None, f"no setup found (--env-setup, or the src link to O2 in {workdir}), using the current environment"


def resolve_and_load(explicit=None, workdir=None):
    """resolve_setup + load_env. Returns (env or None, setup or None)."""
    setup, origin = resolve_setup(explicit, workdir)
    log.info(f"Environment for ca/root/profilers: {origin}")
    if setup is None:
        return None, None
    try:
        return load_env(setup), setup
    except RuntimeError as e:
        raise RuntimeError(f"{e}\n(setup from {origin}; pass --env-setup to override it, or --env-setup none to disable it)") from e
