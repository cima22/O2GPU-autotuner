#!/usr/bin/env python3

import argparse
import os
import sys
import yaml
import optuna
import time
import re
from dataclasses import dataclass, asdict
from typing import Optional

from O2GPU_autotuner.benchmark_backend.benchmarkBackend import BenchmarkBackend
from O2GPU_autotuner.step_tuner import StepTuner
from O2GPU_autotuner.orchestrator import Orchestrator
from O2GPU_autotuner import environment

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
TUNER_PARAMETER_FILE = os.getenv("TUNER_PARAMETER_FILE", os.path.join(os.path.dirname(__file__), "defaults", "defaultParamsNVIDIA.h"))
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

def estimate_iterations(backend, time_budget_sec):
    print("[INFO] Running empty iteration to estimate timing...")
    t0 = time.time()
    backend.update_param_file({}, TUNER_PARAMETER_FILE, log_file="/tmp/empty_run.log")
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
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default=OUTPUT_DIR_ENV, help="Directory to store tuning results and logs")
    parser.add_argument("--dataset", default=TUNER_DATASET, help="Dataset to use for benchmarking")
    parser.add_argument("--nEvents", type=int, help="Override number of events for benchmarking")
    parser.add_argument("--trials", type=int, help="Override automatically computed number of trials")
    parser.add_argument("--startup", type=int, help="Override automatically computed number of startup iterations")
    parser.add_argument("--time-budget", default="30m", help="Time budget for tuning: minutes (30m), hours (1h), or hh:mm (1:30)")
    parser.add_argument("--backend", default="auto", help="Force a backend: auto, nvidia, amd")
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

    config = TunerConfig(
        output=os.path.realpath(args.output),
        dataset=str(args.dataset),
        nEvents=args.nEvents,
        trials=args.trials,
        startup=args.startup,
        time_budget=args.time_budget,
        parameter_file=TUNER_PARAMETER_FILE,
        backend=args.backend,
        env_setup=env_setup or environment.DISABLED,   # what was actually used, so analyze does the same
    )
    config_path = os.path.join(output_dir, "run_config.yaml")
    with open(config_path, "w") as f:
        yaml.safe_dump(asdict(config), f, sort_keys=False)

    os.chdir(TUNER_WORKDIR)
    backend = BenchmarkBackend(output_dir, backend=args.backend, env=child_env)
    dataset = str(args.dataset)
    backend.dataset = dataset
    if args.nEvents is not None:
        backend.num_events = args.nEvents
    steps = discover_steps(TUNE_SPACE_DIR)
    spaces = load_spaces(TUNE_SPACE_DIR, steps)

    print("Discovered steps:")
    for s in steps:
        print(f"  - {s}")

    time_budget_sec = parse_time_budget(args.time_budget)
    n_trials, startup = resolve_trials(args.trials, args.startup, lambda: estimate_iterations(backend, time_budget_sec))
    print(f"[INFO] Running {n_trials} trials with {startup} startup trials.")
    
    step_tuners = {s: StepTuner(s, spaces[s], backend, output_dir, startup) for s in steps}
    orchestrator = Orchestrator(output_dir, step_tuners, backend, TUNER_PARAMETER_FILE)

    for iteration in range(n_trials):
        print(f"\n========== iteration {iteration} / {n_trials} ==========")
        orchestrator.run_iteration()


if __name__ == "__main__":
    raise SystemExit(main())
