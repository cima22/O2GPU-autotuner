#!/usr/bin/env python3

import argparse
import os
import sys
import yaml
import optuna
import time
import re
import subprocess
from dataclasses import dataclass, asdict
from typing import Optional

from O2GPU_autotuner.benchmark_backend.benchmarkBackend import BenchmarkBackend
from O2GPU_autotuner.step_tuner import StepTuner
from O2GPU_autotuner.orchestrator import Orchestrator
from O2GPU_autotuner import base_header, environment

@dataclass
class TunerConfig:
    output: str
    dataset: str
    nEvents: Optional[int]
    trials: Optional[int]
    startup: Optional[int]
    time_budget: str
    parameter_file: str
    backend: str
    env_setup: Optional[str] = None   # shell snippet preparing the environment of ca/root (see environment.py)

TUNE_SPACE_DIR = os.getenv("TUNE_SPACE_DIR", os.path.join(os.path.dirname(__file__), "tune_spaces"))
TUNER_WORKDIR = os.getenv("TUNER_WORKDIR", os.path.join(os.path.dirname(__file__), "../../standalone"))
TUNER_DATASET = os.getenv("TUNER_DATASET", "47kHz")
TUNER_PARAMETER_FILE = os.getenv("TUNER_PARAMETER_FILE")   # None: generate the base header from ca's own defaults
DEFAULTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "defaults")
BUNDLED = "bundled"   # --parameter-file value selecting the bundled header of the detected vendor
AMD_MARKER = "GPUCA_PAR_AMD_EUS_PER_CU"   # defined by AMD headers only; ca aborts on AMD GPUs without it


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
    """`ca -e <dataset>` reads <workdir>/events/<dataset>/. Raises ValueError listing the available datasets if it
    does not exist (otherwise every benchmark run fails with "Error reading event config file")."""
    events = os.path.join(workdir, "events")
    if os.path.isdir(os.path.join(events, dataset)):
        return
    available = sorted(d for d in os.listdir(events) if os.path.isdir(os.path.join(events, d))) if os.path.isdir(events) else []
    raise ValueError(f"Dataset '{dataset}' not found: no directory {os.path.join(events, dataset)}. "
                     f"Available: {', '.join(available) or 'none'}. Pass --dataset <name> or set TUNER_DATASET.")


def generate_base_header(backend, output_dir, o2_dir):
    """Write <output_dir>/baseParams.h from the defaults of this ca build on this GPU, with the links between
    parameters restored (see base_header). Returns its path. Raises ValueError if that is not possible."""
    output = backend.print_launch_bounds()
    log = os.path.join(output_dir, "ca_launch_bounds.log")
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


OUTPUT_DIR_ENV = os.getenv("OUTPUT_DIR", os.path.join(os.getcwd(), "tuning_results"))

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

def estimate_iterations(backend, time_budget_sec, parameter_file):
    print("[INFO] Running empty iteration to estimate timing...")
    t0 = time.time()
    backend.update_param_file({}, parameter_file, log_file="/tmp/empty_run.log")
    backend.rtc()
    backend.profile_benchmark()
    t1 = time.time()
    iter_time = t1 - t0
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

def main():
    environment.line_buffered_output()
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default=OUTPUT_DIR_ENV, help="Directory to store tuning results and logs")
    parser.add_argument("--dataset", default=TUNER_DATASET, help="Dataset to use for benchmarking")
    parser.add_argument("--nEvents", type=int, help="Override number of events for benchmarking")
    parser.add_argument("--trials", type=int, help="Override automatically computed number of trials")
    parser.add_argument("--startup", type=int, help="Override automatically computed number of startup iterations")
    parser.add_argument("--time-budget", default="30m", help="Time budget for tuning: minutes (30m), hours (1h), or hh:mm (1:30)")
    parser.add_argument("--backend", default="auto", help="Force a backend: auto, nvidia, amd")
    parser.add_argument("--parameter-file", default=TUNER_PARAMETER_FILE,
                        help="Parameter header used as the base of the tuning, or 'bundled' for "
                             "O2GPU_autotuner/defaults/defaultParams{AMD,NVIDIA}.h of the detected GPU vendor. "
                             "Default: $TUNER_PARAMETER_FILE, else generated from the defaults of ca "
                             "(--RTCTECHprintLaunchBounds) into <output>/baseParams.h.")
    parser.add_argument("--env-setup", default=None,
                        help="Shell snippet preparing the environment for ca/root/profilers, e.g. "
                             "'cd ~/alice && source O2/GPU/GPUTracking/Standalone/cmake/prepare.sh', or 'none'. "
                             f"Default: ${environment.ENV_VAR}, else prepare.sh of ${environment.O2_DIR_VAR}, "
                             "else of the O2 checkout recorded in the CMake cache of the build in TUNER_WORKDIR, "
                             "else the current environment.")
    args = parser.parse_args()

    try:
        child_env, env_setup = environment.resolve_and_load(args.env_setup, os.path.realpath(TUNER_WORKDIR))
    except RuntimeError as e:
        print(f"[ERROR] {e}")
        return 1

    output_dir = os.path.realpath(args.output)
    os.makedirs(output_dir, exist_ok=True)
    original_cwd = os.getcwd()
    explicit_parameter_file = args.parameter_file
    if explicit_parameter_file and explicit_parameter_file != BUNDLED:
        explicit_parameter_file = os.path.realpath(explicit_parameter_file)   # relative to the launch dir
    steps = discover_steps(TUNE_SPACE_DIR)
    spaces = load_spaces(TUNE_SPACE_DIR, steps)

    os.chdir(TUNER_WORKDIR)
    try:
        check_dataset(os.path.realpath(TUNER_WORKDIR), str(args.dataset))
        backend = BenchmarkBackend(output_dir, backend=args.backend, env=child_env)
        if explicit_parameter_file:
            parameter_file = resolve_parameter_file(explicit_parameter_file, backend.backend)
        else:
            parameter_file = generate_base_header(backend, output_dir, environment.find_o2_dir(os.path.realpath(TUNER_WORKDIR)))
        with open(parameter_file, errors="replace") as f:
            header_text = f.read()
        missing = base_header.missing_names(header_text, spaces)
        if missing:
            raise ValueError(base_header.format_missing(missing, parameter_file))
    except (RuntimeError, ValueError, subprocess.TimeoutExpired) as e:
        print(f"[ERROR] {e}")
        return 1
    print(f"[INFO] GPU vendor: {backend.backend}, parameter file: {parameter_file}")

    config = TunerConfig(
        output=output_dir,
        dataset=str(args.dataset),
        nEvents=args.nEvents,
        trials=args.trials,
        startup=args.startup,
        time_budget=args.time_budget,
        parameter_file=parameter_file,
        backend=backend.backend,                        # the detected one, so analyze does not detect again
        env_setup=env_setup or environment.DISABLED,   # what was actually used, so analyze does the same
    )
    config_path = os.path.join(output_dir, "run_config.yaml")
    with open(config_path, "w") as f:
        yaml.safe_dump(asdict(config), f, sort_keys=False)

    dataset = str(args.dataset)
    backend.dataset = dataset
    if args.nEvents is not None:
        backend.num_events = args.nEvents

    print("Discovered steps:")
    for s in steps:
        print(f"  - {s}")

    time_budget_sec = parse_time_budget(args.time_budget)
    # The baseline (trial 0) takes one benchmark run of the time budget.
    n_trials, startup = resolve_trials(args.trials, args.startup, lambda: max(1, estimate_iterations(backend, time_budget_sec, parameter_file) - 1))
    print(f"[INFO] Running the default configuration (trial 0), then {n_trials} trials with {startup} startup trials.")
    
    step_tuners = {}
    for s in steps:
        kernels = base_header.step_kernels(header_text, spaces[s])
        print(f"[INFO] Step {s} times {len(kernels)} kernels: {', '.join(k[len('krnl_'):] for k in kernels)}")
        step_tuners[s] = StepTuner(s, spaces[s], backend, output_dir, startup, kernels=kernels)
    orchestrator = Orchestrator(output_dir, step_tuners, backend, parameter_file)

    print("\n========== baseline: default configuration ==========")
    orchestrator.run_baseline(step_defaults(header_text, spaces, steps))

    for iteration in range(n_trials):
        print(f"\n========== iteration {iteration} / {n_trials} ==========")
        orchestrator.run_iteration()


if __name__ == "__main__":
    raise SystemExit(main())
