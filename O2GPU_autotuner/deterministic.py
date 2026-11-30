"""Deterministic check of o2gpu-analyze: do the tuned parameters give exactly the results of the defaults?

Launch bounds must not change the reconstruction. In normal builds the results vary slightly from run to run
(concurrency, fast math), so a difference cannot be told from noise. A standalone build compiled with
GPUCA_DETERMINISTIC_MODE=GPU and run with --PROCdeterministicGPUReconstruction 1 gives identical results run after run
(GPU/documentation/deterministic-mode.md), so any difference between the defaults and the tuned parameters is a bug:
in O2 (e.g. shared memory sized by the launch bounds of another kernel) or in the parameters.

The check runs ca of that build three times: the defaults twice (they must agree, otherwise the mode is not active and
nothing can be concluded) and the tuned parameters once. It compares, per event, the cluster and track counts ca prints
and the hash of its full output dump (--PROCdebugDumpFinal with --PROCdebugDumpChecksum: one hash of all events).
"""
import os
import re
from dataclasses import dataclass, field

DEFAULT_RUN, REPEAT_RUN, OPTIMIZED_RUN = "default", "default_repeat", "optimized"
RUNS = [(DEFAULT_RUN, "default"), (REPEAT_RUN, "default"), (OPTIMIZED_RUN, "optimized")]   # (run, parameter set)

IDENTICAL = "identical"
DIFFERENT = "different"
NOT_DETERMINISTIC = "not deterministic"

RESULT_LINES = re.compile(r"^(Processing Event \d+|Event has .*TPC Clusters.*|Output Tracks.*|Total: .*tracks.*|Debug hash: .*)$")
ENABLED = "GPU Deterministic Reconstruction is enabled"
NOT_COMPILED = "needs GPUCA_DETERMINISTIC_MODE"          # GPUReconstruction.cxx: runtime option without the build option
INVALID_ARGUMENT = re.compile(r"^Invalid argument: (.*)$", re.M)
OPTIONS = ["--PROCdeterministicGPUReconstruction", "1"]
DUMP_OPTIONS = ["--PROCdebugDumpFinal", "1", "--PROCdebugDumpChecksum", "1"]


@dataclass
class Result:
    verdict: str
    lines: dict                        # {run: [result lines]}
    differences: list = field(default_factory=list)   # [(line of the default, line of the other run)]
    compared_with: str = ""            # the run compared with the default


def result_lines(output):
    """The lines of a ca output that describe its results (per event: clusters, tracks; the dump hash)."""
    return [line.strip() for line in output.splitlines() if RESULT_LINES.match(line.strip())]


CRASH = re.compile(r"\*\*\* Break \*\*\* (.*)")         # ROOT's signal handler in ca


def check_crash(output, build_dir):
    """Raise RuntimeError if ca crashed (ROOT's signal handler prints '*** Break *** <signal>')."""
    crash = CRASH.search(output)
    if crash:
        hint = (" The standalone build uses -march=native: rebuild it, after wiping its build directory, on this node"
                if "illegal instruction" in crash.group(1) else "")
        raise RuntimeError(f"ca of {build_dir} crashed: {crash.group(1).strip()}.{hint}")


def check_mode(output, build_dir, require_enabled=True):
    """Raise ValueError unless the output of ca shows the fully deterministic mode (`require_enabled`: the line
    reporting it must be there; without it only the known problems are checked)."""
    check_crash(output, build_dir)
    bad = INVALID_ARGUMENT.search(output)
    if bad:
        hint = (" (an O2 from before the debugDumpFinal option: pass --deterministic-counts-only)"
                if "debugDump" in bad.group(1) else "")
        raise ValueError(f"ca of {build_dir} does not know the option {bad.group(1)}{hint}")
    if NOT_COMPILED in output:
        raise ValueError(f"The build in {build_dir} is not compiled in deterministic mode: set "
                         "GPUCA_DETERMINISTIC_MODE GPU in its config.cmake and rebuild it")
    if require_enabled and ENABLED not in output:
        raise ValueError(f"ca of {build_dir} did not report '{ENABLED}'")


def differences(reference, other):
    """[(reference line, other line)] where the two lists of result lines differ (None for a missing line)."""
    n = max(len(reference), len(other))
    padded = [lines + [None] * (n - len(lines)) for lines in (reference, other)]
    return [(a, b) for a, b in zip(*padded) if a != b]


def compare(lines):
    """Result from the result lines of the three runs ({run: [lines]})."""
    for run in (DEFAULT_RUN, REPEAT_RUN, OPTIMIZED_RUN):
        if not any(line.startswith("Output Tracks") for line in lines.get(run, [])):
            raise ValueError(f"No 'Output Tracks' line in the output of the {run} run")
    repeat = differences(lines[DEFAULT_RUN], lines[REPEAT_RUN])
    if repeat:
        return Result(NOT_DETERMINISTIC, lines, repeat, REPEAT_RUN)
    diff = differences(lines[DEFAULT_RUN], lines[OPTIMIZED_RUN])
    return Result(DIFFERENT if diff else IDENTICAL, lines, diff, OPTIMIZED_RUN)


def run_checks(backend, dumps, log_dir, counts_only=False, timeout=None):
    """Run ca of `backend` (its ca_dir: the deterministic build) for RUNS with the parameter dumps `dumps`
    ({"default": path, "optimized": path}). Output of each run in <log_dir>/deterministic_<run>.log.
    Returns {run: [result lines]}. Raises ValueError if the mode is not active, RuntimeError if ca fails."""
    n = backend.num_events if backend.num_events and backend.num_events > 0 else 10
    timeout = timeout or 900 + 180 * n            # RTC compile in deterministic mode + slow events
    lines = {}
    for run, parameters in RUNS:
        log = os.path.join(log_dir, f"deterministic_{run}.log")
        command = backend._ca(*backend._events_options(backend.dataset), "--RTCenable", "1",
                              *backend._rtc_cache_options(), "--RTCTECHloadLaunchBoundsFromFile", dumps[parameters],
                              *OPTIONS, *([] if counts_only else DUMP_OPTIONS))
        print(f"[INFO] Deterministic run '{run}' ({parameters} parameters): output in {log}")
        try:
            backend._run_and_log(command, os.path.join(log_dir, "deterministic.log"), run_log_path=log,
                                 timeout=timeout, env=backend.env, cwd=backend.ca_dir)
        except (RuntimeError, TimeoutError) as e:
            with open(log, errors="replace") as f:
                output = f.read()
            check_mode(output, backend.ca_dir, require_enabled=False)     # a clearer reason, if that is it
            tail = "".join("\n    " + line for line in output.strip().splitlines()[-5:])
            raise RuntimeError(f"Deterministic run '{run}' failed ({e}). Last lines of {log}:{tail}") from e
        with open(log, errors="replace") as f:
            output = f.read()
        check_mode(output, backend.ca_dir)
        lines[run] = result_lines(output)
    return lines


def format_report(result, build_dir):
    out = ["========== DETERMINISTIC CHECK ==========", f"Build: {build_dir}"]
    tracks = [line for line in result.lines[DEFAULT_RUN] if line.startswith(("Output Tracks", "Debug hash"))]
    out += [f"[DEFAULT]   {line}" for line in tracks]
    if result.verdict == NOT_DETERMINISTIC:
        out += ["", "The two runs of the defaults differ, so the deterministic mode is not effective and nothing can be "
                    "concluded. Differences (default | repeat):"]
    elif result.verdict == DIFFERENT:
        out += ["", "The tuned parameters change the results: a bug in O2 or in the parameters. "
                    "Differences (default | optimized):"]
    else:
        out += ["", "The tuned parameters give exactly the results of the defaults."]
    for a, b in result.differences[:10]:
        out += [f"  - {a}", f"  + {b}"]
    if len(result.differences) > 10:
        out.append(f"  ... {len(result.differences) - 10} more")
    out += ["", f"Verdict: {result.verdict.upper()}", "========================================="]
    return "\n".join(out)
