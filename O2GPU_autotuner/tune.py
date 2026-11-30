#!/usr/bin/env python3

import argparse
import os
import re
import subprocess
import time

import yaml

from O2GPU_autotuner import base_header, config, environment, o2_checks, step_finder
from O2GPU_autotuner.benchmark_backend.benchmarkBackend import BenchmarkBackend
from O2GPU_autotuner.orchestrator import Orchestrator
from O2GPU_autotuner.step_tuner import StepTuner

DEFAULTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "defaults")
BUNDLED = "bundled"   # --parameter-file value selecting the bundled header of the detected vendor
AMD_MARKER = "GPUCA_PAR_AMD_EUS_PER_CU"   # defined by AMD headers only; ca aborts on AMD GPUs without it
AUTO = "auto"            # --tune-spaces value (the default): find the steps from a profiling run of the defaults
AUTO_SPACES = "tune_spaces"   # <output>/tune_spaces: the steps found for this output


def bundled_parameter_file(vendor):
    return os.path.join(DEFAULTS_DIR, "defaultParamsAMD.h" if vendor == "amd" else "defaultParamsNVIDIA.h")


def resolve_parameter_file(explicit, vendor):
    """The header given with --parameter-file / TUNER_PARAMETER_FILE ("bundled": the bundled one of `vendor`).
    Raises ValueError if the file is missing or is an NVIDIA header used on an AMD GPU."""
    path = bundled_parameter_file(vendor) if explicit == BUNDLED else os.path.realpath(explicit)
    if not os.path.isfile(path):
        raise ValueError(f"Parameter file not found: {path}")
    with open(path, errors="replace") as f:
        is_amd = AMD_MARKER in f.read()
    if vendor == "amd" and not is_amd:
        raise ValueError(f"{path} does not define {AMD_MARKER}, so it is not a parameter header for AMD GPUs "
                         f"(ca aborts with it). Use an AMD header, e.g. {bundled_parameter_file('amd')}.")
    if vendor == "nvidia" and is_amd:
        print(f"[WARN] {path} defines {AMD_MARKER}: it looks like a parameter header for AMD GPUs, but the GPU is NVIDIA.")
    return path


def check_dataset(workdir, dataset):
    """`ca -e <dataset>` reads <workdir>/events/<dataset>/. Raises ValueError listing the available datasets if none
    is given or it does not exist (otherwise every benchmark run fails with "Error reading event config file")."""
    events = os.path.join(workdir, "events")
    if dataset and os.path.isdir(os.path.join(events, dataset)):
        return
    available = sorted(d for d in os.listdir(events) if os.path.isdir(os.path.join(events, d))) if os.path.isdir(events) else []
    problem = f"Dataset '{dataset}' not found: no directory {os.path.join(events, dataset)}." if dataset else "No dataset given."
    raise ValueError(f"{problem} Available: {', '.join(available) or 'none'}. "
                     f"Pass --dataset <name> or set {config.DATASET_VAR}.")


def generate_base_header(backend, output_dir, o2_dir):
    """Write <output_dir>/baseParams.h from the defaults of this ca build on this GPU, with the links between
    parameters restored (see base_header). Returns its path. Raises ValueError if that is not possible."""
    output = backend.print_launch_bounds()
    log = os.path.join(config.log_dir(output_dir), "ca_launch_bounds.log")
    with open(log, "w") as f:
        f.write(output)
    try:
        defines, notes = base_header.waves_to_min_blocks(base_header.parse_printed_defines(output))
    except ValueError as e:
        tail = "".join("\n    " + line for line in output.strip().splitlines()[-5:])
        raise ValueError(f"{e}. Last lines of its output (all of it in {log}):{tail}\n"
                         f"To use a header instead: --parameter-file <header>, or --parameter-file {BUNDLED}.") from e
    csv_path = os.path.join(o2_dir, base_header.CSV_IN_O2) if o2_dir else None
    if not csv_path or not os.path.isfile(csv_path):
        raise ValueError(f"GPUParameters.csv of the O2 checkout not found ({csv_path or 'O2 checkout unknown'}). It is "
                         "needed to restore the links between parameters (e.g. the StreamCompaction kernels follow "
                         f"PAR_CF_SCAN_WORKGROUP_SIZE). Set ${environment.O2_DIR_VAR}, or pass --parameter-file.")
    links = base_header.merge_links(base_header.csv_links(csv_path), base_header.load_groups())
    text, link_notes = base_header.build_header(defines, links)
    for note in notes + link_notes:
        print(f"[INFO] {note}")
    path = os.path.join(output_dir, base_header.HEADER_NAME)
    with open(path, "w") as f:
        f.write(text)
    print(f"[INFO] Base parameters generated from ca's defaults ({len(defines)} values, links from {csv_path}): {path}")
    return path


def step_defaults(header_text, spaces, steps):
    """{step: default configuration} for the baseline trial; a step whose defaults cannot be read is left out."""
    defaults = {}
    for step in steps:
        config, problems = base_header.default_config(header_text, spaces[step])
        if problems:
            print(f"[WARN] No baseline for step {step}: {'; '.join(problems)}")
        else:
            defaults[step] = config
    return defaults


def tune_space_choice(cli_value):
    """(AUTO, None) or (BUNDLED / "dir", directory) from --tune-spaces / $TUNE_SPACE_DIR (default: AUTO)."""
    value = config.setting(cli_value, config.TUNE_SPACE_DIR_VAR, AUTO)
    if value == AUTO:
        return AUTO, None
    if value == BUNDLED:
        return BUNDLED, config.DEFAULT_TUNE_SPACE_DIR
    path = os.path.realpath(os.path.expanduser(value))
    if not os.path.isdir(path):
        raise ValueError(f"Tune-space directory not found: {path} (--tune-spaces takes a directory, '{AUTO}' or '{BUNDLED}')")
    return "dir", path


def auto_tune_spaces(backend, parameter_file, header_text, output_dir, threshold):
    """<output>/tune_spaces: the steps found earlier for this output (so a continued run tunes the same steps), else
    found now from a profiling run of the defaults (as o2gpu-steps). Returns (directory, seconds of that run or None)."""
    spaces_dir = os.path.join(output_dir, AUTO_SPACES)
    if os.path.isfile(os.path.join(spaces_dir, step_finder.REPORT_FILE)):
        print(f"[INFO] Steps: those found earlier for this output, in {spaces_dir} (delete it to find them again)")
        return spaces_dir, None
    studies = sorted(f for f in os.listdir(output_dir) if f.endswith(".db"))
    if studies:
        raise ValueError(f"{output_dir} holds studies ({', '.join(studies)}) tuned with other tune spaces: continue it "
                         f"with the same --tune-spaces (e.g. '{BUNDLED}'), or use a new --output for automatic steps.")
    print(f"[INFO] Steps: found from a profiling run of the defaults (--tune-spaces <dir> or '{BUNDLED}' to give them)")
    start = time.time()
    views, trace = step_finder.profile_views(backend, parameter_file)
    seconds = time.time() - start
    # The trials overwrite the trace: keep it with the steps (o2gpu-steps --trace can group it again).
    os.makedirs(spaces_dir, exist_ok=True)
    kept = os.path.join(spaces_dir, "defaults_" + os.path.basename(trace))
    os.replace(trace, kept)
    step_finder.find_and_write(views, header_text, config.DEFAULT_TUNE_SPACE_DIR, spaces_dir, [kept], threshold)
    return spaces_dir, seconds


def discover_steps(tune_space_dir):
    steps = []
    for f in os.listdir(tune_space_dir):
        if f.endswith(".yaml") and not f.startswith("_"):
            steps.append(os.path.splitext(f)[0])
    steps.sort()
    return steps

def load_spaces(tune_space_dir, steps):
    spaces = {}
    for s in steps:
        path = os.path.join(tune_space_dir, f"{s}.yaml")
        with open(path, "r") as f:
            spaces[s] = yaml.safe_load(f)
    return spaces

def check_not_forbidden(spaces):
    """Raise ValueError if a tune space ({step: space}) holds a parameter of do_not_tune.yaml."""
    forbidden = config.forbidden_entries(spaces)
    if forbidden:
        raise ValueError(f"Tune spaces hold parameters that must not be tuned ({config.DO_NOT_TUNE_FILE}): "
                         + "; ".join(f"{entry} in {step}.yaml: {reason}" for step, entry, reason in forbidden))


def parse_time_budget(time_str):
    """Accepts minutes (30, 30m), hours (1h), hours+minutes (2h30m) or hh:mm (1:30). Returns seconds."""
    time_str = time_str.strip().lower()
    m = re.fullmatch(r"(\d+):(\d+)", time_str)
    if m:
        return int(m.group(1)) * 3600 + int(m.group(2)) * 60
    if re.fullmatch(r"\d+", time_str):
        return int(time_str) * 60
    m = re.fullmatch(r"(?:(\d+)h)?(?:(\d+)m)?", time_str)
    if m and (m.group(1) or m.group(2)):
        return int(m.group(1) or 0) * 3600 + int(m.group(2) or 0) * 60
    raise ValueError(f"Invalid time format: {time_str}")

def estimate_iterations(backend, time_budget_sec, parameter_file, iter_time=None):
    """Number of iterations fitting in the time budget. `iter_time`: seconds of an iteration already measured (the
    profiling run of the step finder); otherwise an empty iteration is run to measure it."""
    if iter_time is None:
        print("[INFO] Running empty iteration to estimate timing...")
        t0 = time.time()
        backend.update_param_file({}, parameter_file, log_file=backend.benchmark_backend_log)
        backend.rtc()
        backend.profile_benchmark()
        iter_time = time.time() - t0
    print(f"[INFO] Estimated iteration time: {iter_time:.2f}s")
    n_trials = max(1, int(time_budget_sec / iter_time))
    print(f"[INFO] Total trials: {n_trials}")
    return n_trials

def resolve_trials(trials, startup, estimate):
    """Number of trials (explicit, or `estimate()` from the time budget) and TPE startup trials
    (explicit, clamped below the number of trials, or 15% of the trials)."""
    n_trials = trials if trials is not None else estimate()
    if startup is None:
        return n_trials, max(1, int(0.15 * n_trials))
    if startup >= n_trials:
        adjusted = max(1, n_trials // 5)
        print(f"[WARNING] Startup iterations ({startup}) >= total trials ({n_trials}), adjusting startup to {adjusted}")
        return n_trials, adjusted
    return n_trials, startup

def parse_args(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default=None, help=f"Directory to store tuning results and logs (default: ${config.OUTPUT_DIR_VAR}, else ./tuning_results)")
    parser.add_argument("--dataset", default=None, help=f"Dataset to use for benchmarking: a directory in <workdir>/events (default: ${config.DATASET_VAR})")
    parser.add_argument("--nEvents", type=int, help="Override number of events for benchmarking")
    parser.add_argument("--trials", type=int, help="Override automatically computed number of trials")
    parser.add_argument("--startup", type=int, help="Override automatically computed number of startup iterations")
    parser.add_argument("--time-budget", default="30m", help="Time budget for tuning: minutes (30m), hours (1h), or hh:mm (1:30)")
    parser.add_argument("--backend", default="auto", help="Force a backend: auto, nvidia, amd")
    parser.add_argument("--workdir", default=None,
                        help=f"Directory of the standalone build containing ca, events/, include/GPU and share/GPU "
                             f"(default: ${config.WORKDIR_VAR}, else ../standalone next to this repository)")
    parser.add_argument("--gpu", default=None,
                        help=f"GPU device index used by ca (--gpuDevice) and the device queries (default: ${config.GPU_VAR}, "
                             "else ca's automatic choice). Runs on different GPUs can share a build: give each its own --output.")
    parser.add_argument("--tune-spaces", default=None,
                        help=f"Steps to tune: '{AUTO}' finds them from a profiling run of the defaults (as o2gpu-steps) "
                             f"into <output>/{AUTO_SPACES}, reused when the run is continued; '{BUNDLED}' the hand-written "
                             f"ones of O2GPU_autotuner/tune_spaces; or a directory of tune-space YAML files. "
                             f"Default: ${config.TUNE_SPACE_DIR_VAR}, else '{AUTO}'.")
    parser.add_argument("--step-threshold", type=float, default=step_finder.DEFAULT_THRESHOLD,
                        help="With automatic steps: drop the steps whose busy time is below this fraction of the GPU "
                             "busy time of an event (default 0.01)")
    parser.add_argument("--parameter-file", default=None,
                        help="Parameter header used as the base of the tuning, or 'bundled' for "
                             "O2GPU_autotuner/defaults/defaultParams{AMD,NVIDIA}.h of the detected GPU vendor. "
                             f"Default: ${config.PARAMETER_FILE_VAR}, else generated from the defaults of ca "
                             "(--RTCTECHprintLaunchBounds) into <output>/baseParams.h.")
    parser.add_argument("--env-setup", default=None,
                        help="Shell snippet preparing the environment for ca/root/profilers, e.g. "
                             "'cd ~/alice && source O2/GPU/GPUTracking/Standalone/cmake/prepare.sh', or 'none'. "
                             f"Default: ${environment.ENV_VAR}, else prepare.sh of ${environment.O2_DIR_VAR}, "
                             "else of the O2 checkout recorded in the CMake cache of the build in the workdir, "
                             "else the current environment.")
    return parser.parse_args(argv)


def main(argv=None):
    environment.line_buffered_output()
    args = parse_args(argv)
    try:
        workdir = config.workdir(args.workdir)
        gpu = config.gpu(args.gpu)
        dataset = config.dataset(args.dataset)
        explicit_parameter_file = config.parameter_file(args.parameter_file)
        tune_space_mode, tune_space_dir = tune_space_choice(args.tune_spaces)
        if not 0 <= args.step_threshold < 1:
            raise ValueError("--step-threshold is a fraction in [0, 1)")
        child_env, env_setup = environment.resolve_and_load(args.env_setup, workdir)
    except (RuntimeError, ValueError) as e:
        print(f"[ERROR] {e}")
        return 1

    output_dir = config.output_dir(args.output)
    os.makedirs(output_dir, exist_ok=True)

    profile_seconds = None
    try:
        check_dataset(workdir, dataset)
        backend = BenchmarkBackend(output_dir, backend=args.backend, env=child_env, ca_dir=workdir, gpu=gpu)
        backend.dataset = dataset
        if args.nEvents is not None:
            backend.num_events = args.nEvents
        o2_checks.warn_about_bugs(workdir, environment.find_o2_dir(workdir), backend.backend)
        if explicit_parameter_file:
            parameter_file = resolve_parameter_file(explicit_parameter_file, backend.backend)
        else:
            parameter_file = generate_base_header(backend, output_dir, environment.find_o2_dir(workdir))
        with open(parameter_file, errors="replace") as f:
            header_text = f.read()
        if tune_space_mode == AUTO:
            tune_space_dir, profile_seconds = auto_tune_spaces(backend, parameter_file, header_text, output_dir,
                                                               args.step_threshold)
        steps = discover_steps(tune_space_dir)
        if not steps:
            raise ValueError(f"No tune space (<step>.yaml) in {tune_space_dir}")
        spaces = load_spaces(tune_space_dir, steps)
        check_not_forbidden(spaces)
        missing = base_header.missing_names(header_text, spaces)
        if missing:
            raise ValueError(base_header.format_missing(missing, parameter_file))
    except (RuntimeError, ValueError, OSError, subprocess.SubprocessError) as e:
        print(f"[ERROR] {e}")
        return 1
    print(f"[INFO] GPU vendor: {backend.backend}{'' if gpu is None else f' (device {gpu})'}, parameter file: {parameter_file}")

    config.RunConfig(
        output=output_dir,
        dataset=dataset,
        nEvents=args.nEvents,
        trials=args.trials,
        startup=args.startup,
        time_budget=args.time_budget,
        parameter_file=parameter_file,
        backend=backend.backend,                        # the detected one, so analyze does not detect again
        env_setup=env_setup or environment.DISABLED,   # what was actually used, so analyze does the same
        workdir=workdir,
        gpu=gpu,
        tune_spaces=tune_space_dir,
    ).save(output_dir)

    print(f"Steps ({tune_space_dir}):")
    for s in steps:
        print(f"  - {s}")

    time_budget_sec = parse_time_budget(args.time_budget)
    # The baseline (trial 0) takes one benchmark run of the time budget.
    n_trials, startup = resolve_trials(args.trials, args.startup, lambda: max(1, estimate_iterations(backend, time_budget_sec, parameter_file, profile_seconds) - 1))
    print(f"[INFO] Running the default configuration (trial 0), then {n_trials} trials with {startup} startup trials.")

    step_tuners = {}
    for s in steps:
        kernels = base_header.step_kernels(header_text, spaces[s])
        print(f"[INFO] Step {s} times {len(kernels)} kernels: {', '.join(k[len('krnl_'):] for k in kernels)}")
        try:
            step_tuners[s] = StepTuner(s, spaces[s], backend, output_dir, startup, kernels=kernels)
        except ValueError as e:
            print(f"[ERROR] {e}")
            return 1
    orchestrator = Orchestrator(output_dir, step_tuners, backend, parameter_file)

    print("\n========== baseline: default configuration ==========")
    orchestrator.run_baseline(step_defaults(header_text, spaces, steps))

    for iteration in range(n_trials):
        print(f"\n========== iteration {iteration} / {n_trials} ==========")
        orchestrator.run_iteration()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
