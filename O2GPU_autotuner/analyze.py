#!/usr/bin/env python3

import argparse
import csv
import logging
import math
import os
import shutil
from dataclasses import asdict, dataclass

import numpy as np
import optuna
import yaml
from optuna.study import get_all_study_summaries
from scipy import stats as sps

from O2GPU_autotuner import base_header, config, deterministic, environment, o2_checks, params_csv, spaces, traces
from O2GPU_autotuner.backend import BenchmarkBackend
from O2GPU_autotuner.step_tuner import BASELINE_ATTR, TUNE_SPACE_ATTR, config_key, measured_value, trial_config

log = logging.getLogger("O2GPU_autotuner.analyze")   # not __name__: "__main__" under python -m, outside the tuner's logger

DEFAULT = "default"
OPTIMIZED = "optimized"



# --------------------------------------------------------------------------- validation statistics
# Welch's unequal-variance t-test (scipy ttest_ind, equal_var=False) on default vs. optimized.

IMPROVEMENT = "improvement"
SLOWDOWN = "slowdown"
NO_DIFFERENCE = "no significant difference"
INSUFFICIENT = "insufficient data"


@dataclass
class Comparison:
    n_default: int
    n_optimized: int
    mean_default: float
    mean_optimized: float
    std_default: float          # sample std (ddof=1)
    std_optimized: float
    gain: float                 # mean_default - mean_optimized (ms); > 0 means optimized is faster
    gain_ci_low: float
    gain_ci_high: float
    confidence: float
    p_value: float
    df: float
    speedup: float              # mean_default / mean_optimized
    improvement_pct: float      # 100 * gain / mean_default
    improvement_ci_low_pct: float
    improvement_ci_high_pct: float
    verdict: str


def welch(a, b, confidence=0.95):
    """Welch's t-test for mean(a) - mean(b). Returns (diff, ci_low, ci_high, p_value, df)."""
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    diff = float(a.mean() - b.mean())
    if a.var(ddof=1) == 0.0 and b.var(ddof=1) == 0.0:
        # Both samples constant: scipy returns NaN here, but the difference is exact.
        return diff, diff, diff, (1.0 if diff == 0.0 else 0.0), float(a.size + b.size - 2)
    result = sps.ttest_ind(a, b, equal_var=False)
    ci = result.confidence_interval(confidence_level=confidence)
    return diff, float(ci.low), float(ci.high), float(result.pvalue), float(result.df)


def compare(default_ms, optimized_ms, confidence=0.95):
    """Compare default vs. optimized wall-time samples (one sample per independent run).

    The verdict is IMPROVEMENT / SLOWDOWN only if the confidence interval of the
    difference of means excludes zero; otherwise NO_DIFFERENCE. With fewer than two
    samples per side no interval can be computed and the verdict is INSUFFICIENT.
    """
    d = np.asarray(default_ms, dtype=float)
    o = np.asarray(optimized_ms, dtype=float)
    if d.size == 0 or o.size == 0:
        raise ValueError("Need at least one sample per configuration")
    mean_d, mean_o = float(d.mean()), float(o.mean())
    nan = float("nan")
    gain = mean_d - mean_o
    speedup = mean_d / mean_o if mean_o > 0 else float("inf")
    improvement_pct = 100.0 * gain / mean_d if mean_d else nan

    if d.size < 2 or o.size < 2:
        return Comparison(int(d.size), int(o.size), mean_d, mean_o,
                          float(d.std(ddof=1)) if d.size > 1 else nan, float(o.std(ddof=1)) if o.size > 1 else nan,
                          gain, nan, nan, confidence, nan, nan, speedup, improvement_pct, nan, nan, INSUFFICIENT)

    gain, lo, hi, p, df = welch(d, o, confidence)
    if lo > 0:
        verdict = IMPROVEMENT
    elif hi < 0:
        verdict = SLOWDOWN
    else:
        verdict = NO_DIFFERENCE
    return Comparison(int(d.size), int(o.size), mean_d, mean_o, float(d.std(ddof=1)), float(o.std(ddof=1)),
                      gain, lo, hi, confidence, p, df, speedup, improvement_pct,
                      100.0 * lo / mean_d, 100.0 * hi / mean_d, verdict)


def format_report(c):
    pct = int(round(c.confidence * 100))
    lines = [
        "========== TIMING RESULTS ==========",
        f"[DEFAULT]   mean = {c.mean_default:.3f} ms | std = {c.std_default:.3f} ms | n = {c.n_default}",
        f"[OPTIMIZED] mean = {c.mean_optimized:.3f} ms | std = {c.std_optimized:.3f} ms | n = {c.n_optimized}",
        "",
        f"Gain        = {c.gain:.3f} ms  ({pct}% CI: [{c.gain_ci_low:.3f}, {c.gain_ci_high:.3f}] ms)",
        f"Improvement = {c.improvement_pct:.2f}%  ({pct}% CI: [{c.improvement_ci_low_pct:.2f}, {c.improvement_ci_high_pct:.2f}] %)",
        f"Speedup     = {c.speedup:.3f}x",
        f"p-value     = {c.p_value:.3g}  (Welch's t-test, df = {c.df:.1f})",
        "",
        f"Verdict: {c.verdict.upper()}",
    ]
    if c.verdict == INSUFFICIENT:
        lines.append("At least 2 repetitions per configuration are needed for a confidence interval (use --repeats).")
    lines.append("====================================")
    return "\n".join(lines)


# --------------------------------------------------------------------------- tuning results

@dataclass
class StepResult:
    """A tuned step: the kernels it is timed on and its distinct configurations, best first."""
    name: str
    kernels: dict       # {trace name (krnl_...): its tune-space entry}
    ranked: list        # [(config, mean ms over its runs, number of runs)], by mean; without the default configuration
    space: dict = None  # its tune space


def ranked_configs(study):
    """[(config, mean ms, runs)] of the distinct configurations of a study's finished trials (trial_config), by the
    mean step time of all their runs, not by the single luckiest run (the trial values already average the runs of a
    configuration proposed again, see StepTuner.tell; this also covers studies made before that). The default
    configuration (baseline trial) is left out: the validation compares with it."""
    runs = {}
    for t in study.get_trials(deepcopy=False, states=(optuna.trial.TrialState.COMPLETE,)):
        if t.user_attrs.get(BASELINE_ATTR) or not math.isfinite(measured_value(t)):
            continue
        cfg = trial_config(t.params, t.user_attrs)
        runs.setdefault(config_key(cfg), (cfg, []))[1].append(measured_value(t))
    return sorted(((cfg, float(np.mean(v)), len(v)) for cfg, v in runs.values()), key=lambda r: r[1])


def load_steps(workdir, header_text, tune_space_dir=None):
    """[StepResult] of the studies (*.db) in `workdir`. A step's kernels come from its tune space (recorded in the
    study, else <step>.yaml of `tune_space_dir`) and the links of the base header (base_header.step_kernels).
    Unreadable studies are skipped with an error. Raises FileNotFoundError if there is none."""
    db_files = sorted(f for f in os.listdir(workdir) if f.endswith(".db"))
    if not db_files:
        raise FileNotFoundError("No .db files found")
    steps = []
    for db in db_files:
        storage = f"sqlite:///{os.path.join(workdir, db)}"
        try:
            name = get_all_study_summaries(storage=storage)[0].study_name
            study = optuna.load_study(study_name=name, storage=storage)
            space = study.user_attrs.get(TUNE_SPACE_ATTR) or spaces.load_spaces(tune_space_dir, [name])[name]
        except Exception as e:
            log.error(f"Failed reading {db}: {e}")
            continue
        ranked = ranked_configs(study)
        if not ranked:
            log.info(f"{name}: no finished trial besides the defaults: keeps its defaults")
            continue
        steps.append(StepResult(name, base_header.step_kernels(header_text, space), ranked, space))
        best, mean, n = ranked[0]
        log.info(f"{name}: {len(ranked)} configurations; best mean {mean:.3f} ms over {n} runs: {best}")
    return steps


def merged(configs):
    """One configuration of all steps from a list of step configurations."""
    result = {}
    for cfg in configs:
        result.update(cfg)
    return result


# --------------------------------------------------------------------------- selection of the best configurations

FINALIST = "finalist"


def selection_candidates(steps, finalists):
    """{label: (configuration of all steps, {step: key of its configuration})}: finalist i made of the i-th best
    configuration of every step (a step with fewer configurations repeats its last; a finalist equal to the previous
    one is left out). Steps are timed on their own kernels, so one profiled run measures every step's finalist i at
    once. No defaults: a step's time depends on the output of the steps before it, so defaults measured with untuned
    upstream steps are no fair reference. The validation compares the whole configuration with the defaults."""
    candidates = {}
    for i in range(finalists):
        picks = {s.name: s.ranked[min(i, len(s.ranked) - 1)][0] for s in steps}
        keys = {n: config_key(c) for n, c in picks.items()}
        if any(keys == k for _, k in candidates.values()):
            break
        candidates[f"{FINALIST}{i + 1}"] = (merged(picks.values()), keys)
    return candidates


def measure_candidates(backend, steps, candidates, header_file, scratch, rounds, warmup=1):
    """Compile each candidate configuration into an RTC cache of its own, then profile ca with each in turn (ca loads
    its cache without compiling): `warmup` discarded rounds and `rounds` measured ones, the order rotating between
    rounds so that a drift hits every candidate alike. Returns ({step: {config key: [busy ms per run]}}, rows for
    selection_samples.csv). A candidate that fails to compile is left out, a failed run is skipped."""
    labels = []
    dumps, caches = {}, {}
    for label in candidates:
        dumps[label] = os.path.join(scratch, f"selection_{label}.par")
        caches[label] = os.path.join(scratch, f"rtccache_{label}")
        shutil.rmtree(caches[label], ignore_errors=True)   # may hold another configuration from an earlier selection
        os.makedirs(caches[label])
        backend.update_param_file(candidates[label][0], header_file, dump_path=dumps[label])
        log.info(f"Compiling {label}")
        try:
            backend.rtc(dump=dumps[label], cache_dir=caches[label])
            labels.append(label)
        except (RuntimeError, TimeoutError) as e:
            log.warning(f"{label} does not compile ({e}, see {backend.rtc_log}): left out")
    samples = {s.name: {} for s in steps}
    rows = []
    for r in range(warmup + rounds):
        measured = r >= warmup
        for label in labels[r % len(labels):] + labels[:r % len(labels)]:
            log.info(f"{'Round ' + str(r - warmup + 1) + '/' + str(rounds) if measured else 'Warm-up'}: {label}")
            try:
                backend.profile_benchmark(dump=dumps[label], cache_dir=caches[label])
            except (RuntimeError, TimeoutError) as e:
                log.warning(f"Run of {label} failed ({e}): no sample")
                continue
            if not measured:
                continue
            for s in steps:
                value = traces.mean_std(backend.busy_times_ms(s.kernels))[0]
                if math.isfinite(value):
                    samples[s.name].setdefault(candidates[label][1][s.name], []).append(value)
                rows.append({"round": r - warmup, "candidate": label, "step": s.name, "busy_ms": value,
                             **backend.last_run})
    return samples, rows


def choose(steps, samples):
    """{step: (configuration of its finalist with the lowest mean, or None (defaults) if not measured,
    [mean ms of each finalist, lowest first])}."""
    chosen = {}
    for s in steps:
        by_key = {config_key(cfg): cfg for cfg, _, _ in s.ranked}
        means = {k: float(np.mean(v)) for k, v in samples.get(s.name, {}).items() if v}
        if not means:
            log.warning(f"{s.name}: not measured (failed runs): keeps its defaults")
            chosen[s.name] = (None, [])
            continue
        chosen[s.name] = (by_key[min(means, key=means.get)], sorted(means.values()))
    return chosen


def format_selection(chosen):
    lines = ["========== SELECTION (busy ms per event of each step) ==========",
             f"{'step':36s} {'best':>9s}  other finalists"]
    for name, (cfg, means) in chosen.items():
        if cfg is None:
            lines.append(f"{name:36s} {'not measured':>12s}  (defaults)")
        else:
            lines.append(f"{name:36s} {means[0]:9.3f}  {', '.join(f'{m:.3f}' for m in means[1:])}")
    lines.append("=" * 64)
    return "\n".join(lines)


def write_selection(workdir, rows, chosen):
    if rows:
        fields = list(dict.fromkeys(k for row in rows for k in row))
        with open(os.path.join(workdir, "selection_samples.csv"), "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
    summary = {name: {"choice": "tuned" if cfg is not None else "defaults", "config": cfg, "finalist_means_ms": means}
               for name, (cfg, means) in chosen.items()}
    with open(os.path.join(workdir, "selection_summary.yaml"), "w") as f:
        yaml.safe_dump(summary, f, sort_keys=False)


def write_params_csv(workdir, ca_dir, vendor, header_text, tuned_config, steps):
    """Write the selected parameters in the layout of O2's GPUParameters.csv (params_csv); a warning if not possible."""
    try:
        o2_dir = environment.find_o2_dir(ca_dir)
        if o2_dir is None:
            raise ValueError(f"O2 checkout unknown (no src link in {ca_dir})")
        paths, missing = params_csv.write(workdir, os.path.join(o2_dir, base_header.CSV_IN_O2),
                                          params_csv.architecture(ca_dir, vendor), header_text, tuned_config,
                                          [cfg for s in steps for cfg, _, _ in s.ranked])
    except (OSError, ValueError) as e:
        log.warning(f"{params_csv.REPORT_NAME} and {params_csv.COPY_NAME} not written: {e}")
        return
    log.info(f"Parameter report written to: {paths[0]}")
    log.info(f"GPUParameters.csv with the tuned column written to: {paths[1]}")
    if missing:
        log.warning(f"Tuned parameters without a row in O2's GPUParameters.csv, left out: {', '.join(missing)}")


def measurement_order(repeats):
    """ABBA ordering: alternate which configuration runs first in each round, so that
    linear drift (thermals, clocks, other load) affects both configurations equally."""
    return [(DEFAULT, OPTIMIZED) if r % 2 == 0 else (OPTIMIZED, DEFAULT) for r in range(repeats)]

def measure_interleaved(backend, dumps, repeats, warmup=1):
    """Run `ca` alternately with each parameter dump. Each invocation contributes one sample:
    the mean of the per-event wall times it prints (events differ in size, so per-event values
    are not independent samples of the same quantity). Returns (samples, rows)."""
    for w in range(warmup):
        for label in (DEFAULT, OPTIMIZED):
            log.info(f"Warm-up {w + 1}/{warmup}: {label}")
            backend.get_wall_times(dump=dumps[label])
    samples = {DEFAULT: [], OPTIMIZED: []}
    rows = []
    for r, pair in enumerate(measurement_order(repeats)):
        for position, label in enumerate(pair):
            wall_times = np.asarray(backend.get_wall_times(dump=dumps[label]), dtype=float)
            if wall_times.size == 0:
                raise RuntimeError(f"No 'Total Wall Time' found in the output of the {label} run")
            value = float(np.mean(wall_times))
            samples[label].append(value)
            rows.append({"round": r, "position": position, "config": label, "mean_wall_time_ms": value,
                         "n_values": int(wall_times.size), "wall_times_ms": " ".join(f"{x:.3f}" for x in wall_times)})
            log.info(f"Round {r + 1}/{repeats} {label:9s}: {value:.3f} ms")
    return samples, rows

def write_validation(workdir, rows, comparison):
    with open(os.path.join(workdir, "validation_samples.csv"), "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["round", "position", "config", "mean_wall_time_ms", "n_values", "wall_times_ms"])
        writer.writeheader()
        writer.writerows(rows)
    with open(os.path.join(workdir, "validation_summary.yaml"), "w") as f:
        yaml.safe_dump({k: (v.item() if hasattr(v, "item") else v) for k, v in asdict(comparison).items()}, f, sort_keys=False)

DETERMINISTIC_WORKDIR_VAR = "TUNER_DETERMINISTIC_WORKDIR"


def run_deterministic_check(det_dir, workdir, run_config, param_file, tuned_config, env, gpu, backend_factory):
    """Run the deterministic check (see O2GPU_autotuner/deterministic.py) with the ca of `det_dir`, a standalone build
    compiled with GPUCA_DETERMINISTIC_MODE=GPU: the base header and the tuned configuration, dumped with that build.
    Writes deterministic_summary.yaml. Returns the Result."""
    if not os.path.isfile(os.path.join(det_dir, "ca")):
        raise ValueError(f"No ca in the deterministic build directory {det_dir}")
    config.check_dataset(det_dir, run_config["dataset"])
    o2_checks.warn_about_bugs(det_dir, environment.find_o2_dir(det_dir), run_config["backend"])
    backend = backend_factory(workdir, backend=str(run_config["backend"]), num_runs=1, env=env, ca_dir=det_dir, gpu=gpu,
                              dataset=run_config["dataset"], num_events=run_config["nEvents"],
                              sync=run_config.get("sync", True))
    scratch = os.path.join(workdir, "work")
    os.makedirs(scratch, exist_ok=True)
    dumps = {DEFAULT: os.path.join(scratch, "deterministic_default.par"),
             OPTIMIZED: os.path.join(scratch, "deterministic_optimized.par")}
    backend.update_param_file({}, param_file, dump_path=dumps[DEFAULT])          # dumped with this build's headers
    backend.update_param_file(tuned_config, param_file, dump_path=dumps[OPTIMIZED])
    lines = deterministic.run_checks(backend, dumps, config.log_dir(workdir))
    result = deterministic.compare(lines)
    log.info("\n" + deterministic.format_report(result, det_dir))
    summary = os.path.join(workdir, "deterministic_summary.yaml")
    with open(summary, "w") as f:
        yaml.safe_dump({"build": det_dir, "verdict": result.verdict, "compared_with": result.compared_with,
                        "differences": [list(d) for d in result.differences], "results": result.lines}, f,
                       sort_keys=False)
    log.info(f"Deterministic check: {summary}\n")
    return result


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Select the best configuration of every step of a tuning by measuring "
                                     "its finalists again, write param and header files, and validate them against "
                                     "the defaults.")
    parser.add_argument("directory", help="Tuning directory")
    parser.add_argument("--finalists", type=int, default=3,
                        help="Best configurations of each step (by mean over their runs in the tuning) measured again "
                             "in profiled runs; each step takes its fastest. 0 or 1: no selection runs, take each "
                             "step's best mean (default: 3)")
    parser.add_argument("--selection-rounds", type=int, default=5,
                        help="Measured rounds of the selection, each one profiled run per candidate (default: 5)")
    parser.add_argument("--repeats", type=int, default=5, help="Interleaved measurement rounds per configuration (default: 5)")
    parser.add_argument("--warmup", type=int, default=1,
                        help="Discarded warm-up rounds before measuring, in the selection and the validation (default: 1)")
    parser.add_argument("--confidence", type=float, default=0.95, help="Confidence level of the reported interval (default: 0.95)")
    parser.add_argument("--runs", type=int, default=None,
                        help="Runs of each event (`ca --runs`) per measurement, the first discarded (default: those of "
                             "the tuning, saved in run_config.yaml)")
    parser.add_argument("--workdir", default=None,
                        help="Directory of the standalone build containing ca (default: the one used by o2gpu-tune, saved in "
                             "run_config.yaml)")
    parser.add_argument("--gpu", default=None,
                        help="GPU device index used by ca (default: the one used by o2gpu-tune, saved in run_config.yaml)")
    parser.add_argument("--env-setup", default=None,
                        help="Shell snippet preparing the environment for ca/root, or 'none' (default: the one "
                             "used by o2gpu-tune, saved in run_config.yaml)")
    parser.add_argument("--refine", action="store_true",
                        help="After the selection, try block size +-warp of the main kernels of the large steps, the "
                             "compression gather mode and the RTC stack size (see README)")
    parser.add_argument("--refine-rounds", type=int, default=5,
                        help="Measured rounds per candidate of the refinement (default: 5)")
    parser.add_argument("--deterministic-workdir", default=None,
                        help="Standalone build compiled with GPUCA_DETERMINISTIC_MODE=GPU: also check that the tuned "
                             "parameters give exactly the results of the defaults there "
                             f"(default: ${DETERMINISTIC_WORKDIR_VAR}, else no check)")
    parser.add_argument("--deterministic-only", action="store_true",
                        help="Only the deterministic check, without the timing validation")
    args = parser.parse_args(argv)
    args.deterministic_workdir = config.setting(args.deterministic_workdir, DETERMINISTIC_WORKDIR_VAR)
    if args.deterministic_only and not args.deterministic_workdir:
        parser.error(f"--deterministic-only needs --deterministic-workdir (or ${DETERMINISTIC_WORKDIR_VAR})")
    if args.repeats < 1:
        parser.error("--repeats must be >= 1")
    if args.finalists < 0:
        parser.error("--finalists must be >= 0")
    if args.selection_rounds < 1:
        parser.error("--selection-rounds must be >= 1")
    if args.refine_rounds < 2:
        parser.error("--refine-rounds must be >= 2")
    if args.warmup < 0:
        parser.error("--warmup must be >= 0")
    if args.runs is not None and args.runs < 1:
        parser.error("--runs must be >= 1")
    if not 0.0 < args.confidence < 1.0:
        parser.error("--confidence must be in (0, 1)")
    return args

def main(argv=None, backend_factory=BenchmarkBackend):
    args = parse_args(argv)
    workdir = os.path.realpath(args.directory)
    config.setup_logging(os.path.join(config.log_dir(workdir), "analyze.log") if os.path.isdir(workdir) else None)
    if not os.path.isdir(workdir):
        log.error(f"Not a directory: {workdir}")
        return 1
    try:
        run_config = config.load_run_config(workdir)
        ca_dir = config.workdir(args.workdir or run_config["workdir"])
        gpu = config.gpu(args.gpu) if args.gpu is not None else run_config["gpu"]
        child_env, _ = environment.resolve_and_load(args.env_setup or run_config["env_setup"], ca_dir)
    except (FileNotFoundError, RuntimeError, ValueError) as e:
        log.error(e)
        return 1
    o2_checks.warn_about_bugs(ca_dir, environment.find_o2_dir(ca_dir), run_config["backend"])
    log.info("\n========== TUNED CONFIGURATIONS ==========\n")
    param_file = os.path.realpath(str(run_config["parameter_file"]))
    try:
        with open(param_file, errors="replace") as f:
            header_text = f.read()
        steps = load_steps(workdir, header_text, run_config["tune_spaces"])
    except (FileNotFoundError, OSError) as e:
        log.error(e)
        return 1

    dumps = {DEFAULT: os.path.join(workdir, "default.par"), OPTIMIZED: os.path.join(workdir, "optimized.par")}
    header_path = os.path.join(workdir, "optimized.h")
    selection_path = os.path.join(workdir, "selection_summary.yaml")
    try:
        runs = args.runs or run_config.get("runs", 1)
        backend = backend_factory(workdir, backend=str(run_config["backend"]), num_runs=runs, env=child_env,
                                  ca_dir=ca_dir, gpu=gpu, dataset=run_config["dataset"],
                                  num_events=run_config["nEvents"], sync=run_config.get("sync", True))
        candidates = {} if args.deterministic_only else selection_candidates(steps, args.finalists)
        if len(candidates) > 1:
            log.info(f"\n========== SELECTION: {len(candidates)} finalists, {args.warmup} warm-up + "
                     f"{args.selection_rounds} rounds ==========\n")
            scratch = os.path.join(workdir, "work")
            os.makedirs(scratch, exist_ok=True)
            samples, rows = measure_candidates(backend, steps, candidates, param_file, scratch, args.selection_rounds,
                                               warmup=args.warmup)
            if not any(samples.values()):
                log.error("No run of the selection gave a measurement (see logs/ca.log): nothing selected")
                return 1
            chosen = choose(steps, samples)
            write_selection(workdir, rows, chosen)
            log.info("\n" + format_selection(chosen))
            log.info(f"Samples: {os.path.join(workdir, 'selection_samples.csv')}")
            tuned_config = merged(cfg for cfg, _ in chosen.values() if cfg is not None)
        elif args.deterministic_only and os.path.isfile(selection_path):
            # Check what an earlier selection chose (and the timing validation measured), not each step's best mean.
            with open(selection_path) as f:
                tuned_config = merged(s["config"] for s in yaml.safe_load(f).values() if s["choice"] == "tuned")
            log.info(f"Configuration chosen by the earlier selection ({selection_path})")
            refine_path = os.path.join(workdir, "refine_summary.yaml")
            if os.path.isfile(refine_path):
                with open(refine_path) as f:
                    tuned_config.update(yaml.safe_load(f)["changes"])
                log.info(f"With the changes of the earlier refinement ({refine_path})")
        else:
            tuned_config = merged(s.ranked[0][0] for s in steps)
        if args.refine and not args.deterministic_only:
            from O2GPU_autotuner import refine   # imports this module
            tuned_config = refine.run(backend, steps, tuned_config, header_text, param_file, workdir,
                                      args.refine_rounds, args.warmup, args.confidence)

        log.info("\n========== WRITING PARAM FILE ==========\n")
        backend.update_param_file({}, param_file, dump_path=dumps[DEFAULT])
        backend.update_param_file(tuned_config, param_file, modified_header_path=header_path, dump_path=dumps[OPTIMIZED])
        log.info(f"Parameter file written to: {header_path}")
        log.info(f"Dump written to: {dumps[OPTIMIZED]}")
        write_params_csv(workdir, ca_dir, str(run_config["backend"]), header_text, tuned_config, steps)
        if not tuned_config:
            log.info("No tuned step: the optimized configuration is the default one, nothing to validate.")
            return 0

        code = 0
        if not args.deterministic_only:
            log.info(f"\nValidating: {args.warmup} warm-up + {args.repeats} interleaved rounds per configuration")
            samples, rows = measure_interleaved(backend, dumps, args.repeats, warmup=args.warmup)
            comparison = compare(samples[DEFAULT], samples[OPTIMIZED], confidence=args.confidence)
            write_validation(workdir, rows, comparison)
            log.info("\n" + format_report(comparison))
            log.info(f"Raw samples: {os.path.join(workdir, 'validation_samples.csv')}")
            log.info(f"Summary:     {os.path.join(workdir, 'validation_summary.yaml')}\n")
            code = 1 if comparison.verdict == SLOWDOWN else 0
    except Exception as e:
        log.error(f"Failed to test optimised configuration: {e}")
        return 1
    if args.deterministic_workdir:
        det_dir = os.path.realpath(os.path.expanduser(args.deterministic_workdir))
        log.info(f"\n========== DETERMINISTIC CHECK ({det_dir}) ==========\n")
        try:
            result = run_deterministic_check(det_dir, workdir, run_config, param_file, tuned_config, child_env,
                                             gpu, backend_factory)
        except Exception as e:
            log.error(f"Deterministic check failed: {e}")
            return 1
        if result.verdict != deterministic.IDENTICAL:
            code = 1
    return code


if __name__ == "__main__":
    raise SystemExit(main())
