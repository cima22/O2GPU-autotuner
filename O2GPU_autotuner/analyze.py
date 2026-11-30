#!/usr/bin/env python3

import argparse
import csv
import os
from dataclasses import asdict, dataclass

import numpy as np
import optuna
import yaml
from optuna.study import get_all_study_summaries
from scipy import stats as sps

from O2GPU_autotuner import config, deterministic, environment, o2_checks, tune
from O2GPU_autotuner.benchmark_backend.benchmarkBackend import BenchmarkBackend
from O2GPU_autotuner.step_tuner import BASELINE_ATTR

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

    def as_dict(self):
        return asdict(self)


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

def load_config(output_dir):
    """The run_config.yaml of a tuning run. Raises FileNotFoundError."""
    return config.load_run_config(output_dir)

def load_best_from_db(db_path):
    storage = f"sqlite:///{db_path}"
    summaries = get_all_study_summaries(storage=storage)
    if not summaries:
        raise RuntimeError("No studies found in DB")

    study_name = summaries[0].study_name
    study = optuna.load_study(study_name=study_name, storage=storage)
    best = study.best_trial

    return study_name, best.value, best.params, best.user_attrs

def reshape_config(flat_params, user_attrs):
    kernel_updates = {}
    macro_updates = {}
    # macros from params, or from user_attrs where the baseline trial stores the exact defaults
    for key, value in flat_params.items():
        if key.startswith("PAR_"):
            macro_updates[key] = value
    # everything else from user_attrs ONLY
    for key, value in user_attrs.items():
        if key.startswith("PAR_"):
            macro_updates[key] = value
        elif key.endswith("_block_size"):
            kernel = key[:-len("_block_size")]
            kernel_updates.setdefault(kernel, {})["block_size"] = value
        elif key.endswith("_blocks_per_sm"):
            kernel = key[:-len("_blocks_per_sm")]
            kernel_updates.setdefault(kernel, {})["blocks_per_sm"] = value
    # validation
    for k, v in kernel_updates.items():
        if "block_size" not in v or "blocks_per_sm" not in v:
            raise RuntimeError(f"Incomplete kernel config: {k}")

    return {**kernel_updates, **macro_updates}

def extract_best_configs(workdir):
    """Merge the best trial of every study (*.db) in `workdir`. Returns (params, user_attrs)."""
    db_files = sorted(f for f in os.listdir(workdir) if f.endswith(".db"))
    if not db_files:
        raise FileNotFoundError("No .db files found")
    merged_config = {}
    merged_user_attrs = {}
    for db in db_files:
        db_path = os.path.join(workdir, db)
        try:
            study_name, value, params, user_attrs = load_best_from_db(db_path)
        except Exception as e:
            print(f"[ERROR] Failed reading {db}: {e}")
            continue
        print(f"{db}:")
        print(f"  study: {study_name}")
        print(f"  best value: {value}")
        print(f"  params: {params}")
        print(f"  user attrs: {user_attrs}")
        if user_attrs.get(BASELINE_ATTR):
            print("  -> the best trial is the default configuration: this step keeps its defaults")
        print()
        for k, v in params.items():
            if k in merged_config:
                print(f"[WARNING] Overwriting key: {k}")
            merged_config[k] = v
        for k, v in user_attrs.items():
            if k == BASELINE_ATTR:
                continue
            if k in merged_user_attrs:
                print(f"[WARNING] Overwriting key: {k}")
            merged_user_attrs[k] = v
    return merged_config, merged_user_attrs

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
            print(f"[INFO] Warm-up {w + 1}/{warmup}: {label}")
            backend.get_sync_wall_times(dump=dumps[label])
    samples = {DEFAULT: [], OPTIMIZED: []}
    rows = []
    for r, pair in enumerate(measurement_order(repeats)):
        for position, label in enumerate(pair):
            wall_times = np.asarray(backend.get_sync_wall_times(dump=dumps[label]), dtype=float)
            if wall_times.size == 0:
                raise RuntimeError(f"No 'Total Wall Time' found in the output of the {label} run")
            value = float(np.mean(wall_times))
            samples[label].append(value)
            rows.append({"round": r, "position": position, "config": label, "mean_wall_time_ms": value,
                         "n_values": int(wall_times.size), "wall_times_ms": " ".join(f"{x:.3f}" for x in wall_times)})
            print(f"[INFO] Round {r + 1}/{repeats} {label:9s}: {value:.3f} ms")
    return samples, rows

def write_validation(workdir, rows, comparison):
    with open(os.path.join(workdir, "validation_samples.csv"), "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["round", "position", "config", "mean_wall_time_ms", "n_values", "wall_times_ms"])
        writer.writeheader()
        writer.writerows(rows)
    with open(os.path.join(workdir, "validation_summary.yaml"), "w") as f:
        yaml.safe_dump({k: (v.item() if hasattr(v, "item") else v) for k, v in comparison.as_dict().items()}, f, sort_keys=False)

DETERMINISTIC_WORKDIR_VAR = "TUNER_DETERMINISTIC_WORKDIR"


def run_deterministic_check(det_dir, workdir, run_config, param_file, tuned_config, env, gpu, backend_factory,
                            counts_only=False):
    """Run the deterministic check (see O2GPU_autotuner/deterministic.py) with the ca of `det_dir`, a standalone build
    compiled with GPUCA_DETERMINISTIC_MODE=GPU: the base header and the tuned configuration, dumped with that build.
    Writes deterministic_summary.yaml. Returns the Result."""
    if not os.path.isfile(os.path.join(det_dir, "ca")):
        raise ValueError(f"No ca in the deterministic build directory {det_dir}")
    tune.check_dataset(det_dir, run_config["dataset"])
    o2_checks.warn_about_bugs(det_dir, environment.find_o2_dir(det_dir), run_config.get("backend"))
    backend = backend_factory(workdir, backend=str(run_config["backend"]), num_runs=1, env=env, ca_dir=det_dir, gpu=gpu)
    backend.dataset = run_config["dataset"]
    backend.num_events = run_config["nEvents"]
    scratch = os.path.join(workdir, "work")
    os.makedirs(scratch, exist_ok=True)
    dumps = {DEFAULT: os.path.join(scratch, "deterministic_default.par"),
             OPTIMIZED: os.path.join(scratch, "deterministic_optimized.par")}
    backend.update_param_file({}, param_file, dump_path=dumps[DEFAULT])          # dumped with this build's headers
    backend.update_param_file(tuned_config, param_file, dump_path=dumps[OPTIMIZED])
    lines = deterministic.run_checks(backend, dumps, config.log_dir(workdir), counts_only=counts_only)
    result = deterministic.compare(lines)
    print()
    print(deterministic.format_report(result, det_dir))
    summary = os.path.join(workdir, "deterministic_summary.yaml")
    with open(summary, "w") as f:
        yaml.safe_dump({"build": det_dir, "verdict": result.verdict, "compared_with": result.compared_with,
                        "differences": [list(d) for d in result.differences], "results": result.lines}, f,
                       sort_keys=False)
    print(f"[INFO] Deterministic check: {summary}\n")
    return result


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Extract best configs from Optuna studies, write param and header files, and validate them against the defaults.")
    parser.add_argument("directory", help="Tuning directory")
    parser.add_argument("--repeats", type=int, default=5, help="Interleaved measurement rounds per configuration (default: 5)")
    parser.add_argument("--warmup", type=int, default=1, help="Discarded warm-up rounds before measuring (default: 1)")
    parser.add_argument("--confidence", type=float, default=0.95, help="Confidence level of the reported interval (default: 0.95)")
    parser.add_argument("--runs", type=int, default=12,
                        help="Benchmark runs (`ca --runs`) per measurement, averaged into one sample; only used when "
                             "the tuning did not set --nEvents, otherwise `ca -n <nEvents>` is used (default: 12)")
    parser.add_argument("--workdir", default=None,
                        help="Directory of the standalone build containing ca (default: the one used by o2gpu-tune, saved in "
                             f"run_config.yaml; for older runs ${config.WORKDIR_VAR}, else ../standalone next to this repository)")
    parser.add_argument("--gpu", default=None,
                        help="GPU device index used by ca (default: the one used by o2gpu-tune, saved in run_config.yaml)")
    parser.add_argument("--env-setup", default=None,
                        help="Shell snippet preparing the environment for ca/root, or 'none' (default: the one "
                             "used by o2gpu-tune, saved in run_config.yaml; for older runs the same automatic "
                             f"choice as o2gpu-tune: ${environment.ENV_VAR}, ${environment.O2_DIR_VAR}, CMake cache)")
    parser.add_argument("--deterministic-workdir", default=None,
                        help="Standalone build compiled with GPUCA_DETERMINISTIC_MODE=GPU: also check that the tuned "
                             "parameters give exactly the results of the defaults there "
                             f"(default: ${DETERMINISTIC_WORKDIR_VAR}, else no check)")
    parser.add_argument("--deterministic-only", action="store_true",
                        help="Only the deterministic check, without the timing validation")
    parser.add_argument("--deterministic-counts-only", action="store_true",
                        help="Compare only the cluster and track counts, not the hash of the output dump (for an O2 "
                             "without the --PROCdebugDumpFinal option)")
    args = parser.parse_args(argv)
    args.deterministic_workdir = config.setting(args.deterministic_workdir, DETERMINISTIC_WORKDIR_VAR)
    if args.deterministic_only and not args.deterministic_workdir:
        parser.error(f"--deterministic-only needs --deterministic-workdir (or ${DETERMINISTIC_WORKDIR_VAR})")
    if args.repeats < 1:
        parser.error("--repeats must be >= 1")
    if args.warmup < 0:
        parser.error("--warmup must be >= 0")
    if args.runs < 1:
        parser.error("--runs must be >= 1")
    if not 0.0 < args.confidence < 1.0:
        parser.error("--confidence must be in (0, 1)")
    return args

def resolve_env_setup(cli_value, config):
    """Explicit setup for environment.resolve_and_load: --env-setup, else exactly what o2gpu-tune
    used (saved in run_config.yaml, "none" if it inherited its environment), else None for runs
    made before env_setup was recorded (then the automatic choice applies)."""
    if cli_value:
        return cli_value
    if "env_setup" in config:
        return config["env_setup"] or environment.DISABLED
    return None

def main(argv=None, backend_factory=BenchmarkBackend):
    environment.line_buffered_output()
    args = parse_args(argv)
    workdir = os.path.realpath(args.directory)
    if not os.path.isdir(workdir):
        print(f"[ERROR] Not a directory: {workdir}")
        return 1
    try:
        run_config = load_config(workdir)
        ca_dir = config.workdir(args.workdir or run_config.get("workdir"))
        gpu = config.gpu(args.gpu) if args.gpu is not None else run_config.get("gpu")
        child_env, _ = environment.resolve_and_load(resolve_env_setup(args.env_setup, run_config), ca_dir)
    except (FileNotFoundError, RuntimeError, ValueError) as e:
        print(f"[ERROR] {e}")
        return 1
    o2_checks.warn_about_bugs(ca_dir, environment.find_o2_dir(ca_dir), run_config.get("backend"))
    print("\n========== EXTRACTING BEST CONFIGS ==========\n")
    try:
        merged_config, merged_user_attrs = extract_best_configs(workdir)
    except FileNotFoundError as e:
        print(f"[ERROR] {e}")
        return 1

    print("\n========== WRITING PARAM FILE ==========\n")
    dumps = {DEFAULT: os.path.join(workdir, "default.par"), OPTIMIZED: os.path.join(workdir, "optimized.par")}
    header_path = os.path.join(workdir, "optimized.h")
    param_file = os.path.realpath(str(run_config["parameter_file"]))
    reshaped_config = reshape_config(merged_config, merged_user_attrs)
    try:
        backend = backend_factory(workdir, backend=str(run_config["backend"]), num_runs=args.runs, env=child_env,
                                  ca_dir=ca_dir, gpu=gpu)
        backend.dataset = run_config["dataset"]
        backend.num_events = run_config["nEvents"]
        backend.update_param_file({}, param_file, dump_path=dumps[DEFAULT])
        backend.update_param_file(reshaped_config, param_file, modified_header_path=header_path, dump_path=dumps[OPTIMIZED])
        print(f"[INFO] Parameter file written to: {header_path}")
        print(f"[INFO] Dump written to: {dumps[OPTIMIZED]}")

        code = 0
        if not args.deterministic_only:
            print(f"\n[INFO] Validating: {args.warmup} warm-up + {args.repeats} interleaved rounds per configuration")
            samples, rows = measure_interleaved(backend, dumps, args.repeats, warmup=args.warmup)
            comparison = compare(samples[DEFAULT], samples[OPTIMIZED], confidence=args.confidence)
            write_validation(workdir, rows, comparison)
            print()
            print(format_report(comparison))
            print(f"[INFO] Raw samples: {os.path.join(workdir, 'validation_samples.csv')}")
            print(f"[INFO] Summary:     {os.path.join(workdir, 'validation_summary.yaml')}\n")
            code = 1 if comparison.verdict == SLOWDOWN else 0
    except Exception as e:
        print(f"[ERROR] Failed to test optimised configuration: {e}")
        return 1
    if args.deterministic_workdir:
        det_dir = os.path.realpath(os.path.expanduser(args.deterministic_workdir))
        print(f"\n========== DETERMINISTIC CHECK ({det_dir}) ==========\n")
        try:
            result = run_deterministic_check(det_dir, workdir, run_config, param_file, reshaped_config, child_env,
                                             gpu, backend_factory, counts_only=args.deterministic_counts_only)
        except Exception as e:
            print(f"[ERROR] Deterministic check failed: {e}")
            return 1
        if result.verdict != deterministic.IDENTICAL:
            code = 1
    return code


if __name__ == "__main__":
    raise SystemExit(main())
