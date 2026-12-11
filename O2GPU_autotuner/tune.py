#!/usr/bin/env python3

import argparse
import logging
import os
import re
import subprocess
import time

from O2GPU_autotuner import base_header, config, environment, spaces, step_finder
from O2GPU_autotuner.backend import add_run_options, prepare_run
from O2GPU_autotuner.orchestrator import Orchestrator
from O2GPU_autotuner.step_tuner import DEFAULT_DROPOUT_UNITS, StepTuner

log = logging.getLogger("O2GPU_autotuner.tune")   # not __name__: "__main__" under python -m, outside the tuner's logger

AUTO = "auto"            # --tune-spaces value (the default): find the steps from a profiling run of the defaults
AUTO_SPACES = "tune_spaces"   # <output>/tune_spaces: the steps found for this output
BUNDLED = "bundled"      # --tune-spaces value: the hand-written steps of O2GPU_autotuner/tune_spaces


def step_defaults(header_text, step_spaces, steps):
    """{step: default configuration} for the baseline trial; a step whose defaults cannot be read is left out."""
    defaults = {}
    for step in steps:
        config, problems = base_header.default_config(header_text, step_spaces[step])
        if problems:
            log.warning(f"No baseline for step {step}: {'; '.join(problems)}")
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
        log.info(f"Steps: those found earlier for this output, in {spaces_dir} (delete it to find them again)")
        return spaces_dir, None
    studies = sorted(f for f in os.listdir(output_dir) if f.endswith(".db"))
    if studies:
        raise ValueError(f"{output_dir} holds studies ({', '.join(studies)}) tuned with other tune spaces: continue it "
                         f"with the same --tune-spaces (e.g. '{BUNDLED}'), or use a new --output for automatic steps.")
    log.info(f"Steps: found from a profiling run of the defaults (--tune-spaces <dir> or '{BUNDLED}' to give them)")
    start = time.time()
    views, trace = step_finder.profile_views(backend, parameter_file)
    seconds = time.time() - start
    # The trials overwrite the trace: keep it with the steps (o2gpu-steps --trace can group it again).
    os.makedirs(spaces_dir, exist_ok=True)
    kept = os.path.join(spaces_dir, "defaults_" + os.path.basename(trace))
    os.replace(trace, kept)
    step_finder.find_and_write(views, header_text, config.DEFAULT_TUNE_SPACE_DIR, spaces_dir, [kept], threshold)
    return spaces_dir, seconds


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
        log.info("Running empty iteration to estimate timing...")
        t0 = time.time()
        backend.update_param_file({}, parameter_file)
        backend.rtc()
        backend.profile_benchmark()
        iter_time = time.time() - t0
    log.info(f"Estimated iteration time: {iter_time:.2f}s")
    n_trials = max(1, int(time_budget_sec / iter_time))
    log.info(f"Total trials: {n_trials}")
    return n_trials

def resolve_trials(trials, startup, estimate):
    """Number of trials (explicit, or `estimate()` from the time budget) and TPE startup trials
    (explicit, clamped below the number of trials, or 15% of the trials)."""
    n_trials = trials if trials is not None else estimate()
    if startup is None:
        return n_trials, max(1, int(0.15 * n_trials))
    if startup >= n_trials:
        adjusted = max(1, n_trials // 5)
        log.warning(f"Startup iterations ({startup}) >= total trials ({n_trials}), adjusting startup to {adjusted}")
        return n_trials, adjusted
    return n_trials, startup

def parse_args(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default=None, help=f"Directory to store tuning results and logs (default: ${config.OUTPUT_DIR_VAR}, else ./tuning_results)")
    add_run_options(parser)
    parser.add_argument("--trials", type=int, help="Override automatically computed number of trials")
    parser.add_argument("--startup", type=int, help="Override automatically computed number of startup iterations")
    parser.add_argument("--time-budget", default="30m", help="Time budget for tuning: minutes (30m), hours (1h), or hh:mm (1:30)")
    parser.add_argument("--tune-spaces", default=None,
                        help=f"Steps to tune: '{AUTO}' finds them from a profiling run of the defaults (as o2gpu-steps) "
                             f"into <output>/{AUTO_SPACES}, reused when the run is continued; '{BUNDLED}' the hand-written "
                             f"ones of O2GPU_autotuner/tune_spaces; or a directory of tune-space YAML files. "
                             f"Default: ${config.TUNE_SPACE_DIR_VAR}, else '{AUTO}'.")
    parser.add_argument("--step-threshold", type=float, default=step_finder.DEFAULT_THRESHOLD,
                        help="With automatic steps: drop the steps whose busy time is below this fraction of the GPU "
                             f"busy time of an event (default {step_finder.DEFAULT_THRESHOLD})")
    parser.add_argument("--dropout-units", type=int, default=DEFAULT_DROPOUT_UNITS,
                        help="Unit dropout: after the startup trials, in a step of more entries, TPE samples this many "
                             "random entries per trial and the others keep the values of the step's best trial "
                             f"(default {DEFAULT_DROPOUT_UNITS}; 0: always sample all entries)")
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    output_dir = config.output_dir(args.output)
    config.setup_logging(os.path.join(config.log_dir(output_dir), "tune.log"))
    profile_seconds = None
    try:
        tune_space_mode, tune_space_dir = tune_space_choice(args.tune_spaces)
        if not 0 <= args.step_threshold < 1:
            raise ValueError("--step-threshold is a fraction in [0, 1)")
        if args.dropout_units < 0:
            raise ValueError("--dropout-units must be >= 0")
        # before prepare_run, which rewrites the base header in the output
        config.check_continued_run(output_dir, workdir=config.workdir(args.workdir), dataset=config.dataset(args.dataset),
                                   nEvents=args.nEvents, runs=args.runs, sync=args.sync,
                                   gpu=config.gpu(args.gpu))
        backend, parameter_file, env_setup = prepare_run(args, output_dir)
        with open(parameter_file, errors="replace") as f:
            header_text = f.read()
        if tune_space_mode == AUTO:
            tune_space_dir, profile_seconds = auto_tune_spaces(backend, parameter_file, header_text, output_dir,
                                                               args.step_threshold)
        steps = spaces.discover_steps(tune_space_dir)
        if not steps:
            raise ValueError(f"No tune space (<step>.yaml) in {tune_space_dir}")
        step_spaces = spaces.load_spaces(tune_space_dir, steps)
        spaces.check_not_forbidden(step_spaces)
        missing = base_header.missing_names(header_text, step_spaces)
        if missing:
            raise ValueError(base_header.format_missing(missing, parameter_file))
    except (RuntimeError, ValueError, OSError, subprocess.SubprocessError) as e:
        log.error(e)
        return 1
    gpu = backend.gpu
    log.info(f"GPU vendor: {backend.vendor}{'' if gpu is None else f' (device {gpu})'}, parameter file: {parameter_file}")

    config.RunConfig(
        output=output_dir,
        dataset=backend.dataset,
        nEvents=args.nEvents,
        trials=args.trials,
        startup=args.startup,
        time_budget=args.time_budget,
        parameter_file=parameter_file,
        backend=backend.vendor,                          # the detected one, so analyze does not detect again
        env_setup=env_setup or environment.DISABLED,   # what was actually used, so analyze does the same
        workdir=backend.ca_dir,
        gpu=gpu,
        tune_spaces=tune_space_dir,
        runs=backend.num_runs,
        sync=backend.sync,
    ).save(output_dir)

    log.info(f"Steps ({tune_space_dir}):")
    for s in steps:
        log.info(f"  - {s}")

    time_budget_sec = parse_time_budget(args.time_budget)
    # The baseline (trial 0) takes one benchmark run of the time budget.
    n_trials, startup = resolve_trials(args.trials, args.startup, lambda: max(1, estimate_iterations(backend, time_budget_sec, parameter_file, profile_seconds) - 1))
    log.info(f"Running the default configuration (trial 0), then {n_trials} trials with {startup} startup trials.")
    if args.dropout_units:
        log.info(f"Unit dropout: after the startup trials, steps of more than {args.dropout_units} entries sample "
                 f"{args.dropout_units} of them per trial.")

    step_tuners = {}
    for s in steps:
        kernels = base_header.step_kernels(header_text, step_spaces[s])
        log.info(f"Step {s} times {len(kernels)} kernels: {', '.join(k[len('krnl_'):] for k in kernels)}")
        try:
            step_tuners[s] = StepTuner(s, step_spaces[s], backend, output_dir, startup, kernels=kernels,
                                       dropout_units=args.dropout_units)
        except ValueError as e:
            log.error(e)
            return 1
    orchestrator = Orchestrator(step_tuners, backend, parameter_file)

    log.info("\n========== baseline: default configuration ==========")
    orchestrator.run_baseline(step_defaults(header_text, step_spaces, steps))

    for iteration in range(n_trials):
        log.info(f"\n========== iteration {iteration} / {n_trials} ==========")
        orchestrator.run_iteration()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
