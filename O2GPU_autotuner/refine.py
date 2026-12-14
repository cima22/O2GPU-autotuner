"""Refinement of the selected configuration (o2gpu-analyze --refine), in two phases:
1. block size +-warp of the kernels with most of the time of the large steps, measured on the step times of profiled
   runs (one compile per candidate, as the selection);
2. the compression gather mode (2 or 3) and the RTC stack size, measured on wall times with ca's run-time options on
   one compiled configuration (these options are not part of the RTC cache id, so ca loads it without compiling).
The stack size goes second: launch bounds change register spills, so the scratch memory of the kernels.
A change is kept only if the confidence interval of its gain excludes zero (Welch, as the validation).
"""
import csv
import logging
import os

import numpy as np
import yaml

from O2GPU_autotuner import base_header, traces
from O2GPU_autotuner.analyze import IMPROVEMENT, compare, measure_candidates
from O2GPU_autotuner.step_tuner import config_key

log = logging.getLogger(__name__)

MIN_ENTRIES = 5      # steps with at least this many tuned entries
MIN_SHARE = 0.2      # kernels with at least this share of the busy time of their step
MAX_MOVES = 3        # warp steps per kernel
GATHER = "PAR_COMP_GATHER_MODE"
GATHER_MODES = (2, 3)            # gather by kernel: into host memory (2) or on the GPU, then one DMA copy (3)
GATHER_OPTION = "--PROCtpcCompressionGatherMode"
STACK = "PAR_RTC_STACK_SIZE"
STACK_MULTIPLES = (1, 2, 4)      # of the largest scratch per thread of the trace, rounded up to 1 KiB
STACK_OPTION = "--BACKENDoverrideStackSize"


def compiled(backend, cfg, header_file, scratch, label):
    """(dump, RTC cache) of `cfg`, compiled."""
    dump = os.path.join(scratch, f"refine_{label}.par")
    cache = os.path.join(scratch, f"rtccache_refine_{label}")
    backend.update_param_file(cfg, header_file, dump_path=dump)
    backend.rtc(dump=dump, cache_dir=cache)
    return dump, cache


def step_config(step, cfg):
    return {e: cfg[e] for e in step.ranked[0][0] if e in cfg}


def targets(backend, steps, cfg):
    """{step: [entries]}: the launch bounds with at least MIN_SHARE of their step's busy time in the last profiled run,
    largest first, in tuned steps with at least MIN_ENTRIES entries. Block sizes fixed by the tune space are left
    out."""
    result = {}
    for s in steps:
        entries = s.ranked[0][0]
        if len(entries) < MIN_ENTRIES or len(step_config(s, cfg)) < len(entries):
            continue
        total = traces.mean_std(backend.busy_times_ms(list(s.kernels)))[0]
        shares = {}
        for e in entries:
            if not isinstance(cfg[e], dict) or (s.space or {}).get(e, {}).get("block_size", {}).get("type") == "single":
                continue
            kernels = [k for k, entry in s.kernels.items() if entry == e]
            shares[e] = traces.mean_std(backend.busy_times_ms(kernels))[0] / total
        picked = sorted((e for e, x in shares.items() if x >= MIN_SHARE), key=shares.get, reverse=True)
        if picked:
            log.info(f"{s.name}: refining {', '.join(f'{e} ({100 * shares[e]:.0f} %)' for e in picked)}")
            result[s.name] = picked
    return result


def moved(bounds, delta, backend):
    """`bounds` with the block size moved by `delta`, None outside [warp, max threads per block]. Min blocks that fit
    stay a real minimum (hipcc ignores one that does not fit)."""
    block_size = bounds["block_size"] + delta
    lim = backend.limits
    if not backend.warp_size <= block_size <= lim["max_threads_per_block"]:
        return None
    bpsm = bounds.get("blocks_per_sm")
    if bpsm and bounds["block_size"] * bpsm <= lim["max_threads_per_sm"]:
        bpsm = min(bpsm, lim["max_threads_per_sm"] // block_size)
    return {"block_size": block_size, "blocks_per_sm": bpsm}


def refine_block_sizes(backend, steps, cfg, header_file, scratch, rounds, warmup, confidence):
    """Hill climbing by one warp on the targets: each iteration measures the current configuration and two candidates
    moving one kernel of every target step by +warp and -warp. A step takes a significantly faster move and continues
    in its direction (up to MAX_MOVES), else goes to its next kernel. Returns (config, rows, decisions)."""
    cfg = dict(cfg)
    dump, cache = compiled(backend, cfg, header_file, scratch, "start")
    backend.profile_benchmark(dump=dump, cache_dir=cache)
    work = {name: {"entries": entries, "dirs": (1, -1), "moves": 0}
            for name, entries in targets(backend, steps, cfg).items()}
    by_name = {s.name: s for s in steps}
    rows, decisions = [], []
    iteration = 0
    while work:
        iteration += 1
        moves, configs = {}, {"base": cfg}
        for d, label in ((1, "plus"), (-1, "minus")):
            new, changed = dict(cfg), {}
            for name, w in work.items():
                e = w["entries"][0]
                bounds = moved(cfg[e], d * backend.warp_size, backend) if d in w["dirs"] else None
                if bounds:
                    new[e], changed[name] = bounds, (e, bounds)
            if changed:
                moves[label], configs[label] = changed, new
        samples = {}
        if moves:
            refined = [by_name[n] for n in work]
            candidates = {label: (c, {s.name: config_key(step_config(s, c)) for s in refined})
                          for label, c in configs.items()}
            log.info(f"\nBlock sizes, iteration {iteration}: " + "; ".join(
                label + ": " + ", ".join(f"{e} {b['block_size']}" for e, b in changed.values())
                for label, changed in moves.items()))
            samples, run_rows = measure_candidates(backend, refined, candidates, header_file, scratch, rounds, warmup)
            rows += [{"phase": "block_size", "iteration": iteration, **r} for r in run_rows]
        for name in list(work):
            w = work[name]
            e = w["entries"][0]
            base = samples.get(name, {}).get(config_key(step_config(by_name[name], cfg)), [])
            best = None
            for label, changed in moves.items():
                cand = samples[name].get(candidates[label][1][name], []) if name in changed else []
                if len(base) < 2 or len(cand) < 2:
                    continue
                c = compare(base, cand, confidence)
                bounds = changed[name][1]
                decisions.append({"iteration": iteration, "step": name, "entry": e, "from": dict(cfg[e]), "to": bounds,
                                  "mean_ms": c.mean_default, "candidate_ms": c.mean_optimized,
                                  "gain_pct": c.improvement_pct,
                                  "ci_pct": [c.improvement_ci_low_pct, c.improvement_ci_high_pct],
                                  "verdict": c.verdict})
                log.info(f"{name}: {e} {cfg[e]['block_size']} -> {bounds['block_size']}: {c.mean_default:.3f} -> "
                         f"{c.mean_optimized:.3f} ms ({c.improvement_pct:+.2f} %, CI [{c.improvement_ci_low_pct:.2f}, "
                         f"{c.improvement_ci_high_pct:.2f}] %): {c.verdict}")
                if c.verdict == IMPROVEMENT and (best is None or c.mean_optimized < best[1]):
                    best = (label, c.mean_optimized)
            if best:
                cfg[e] = moves[best[0]][name][1]
                w["dirs"] = (1,) if best[0] == "plus" else (-1,)
                w["moves"] += 1
                if w["moves"] < MAX_MOVES:
                    continue
            w["entries"].pop(0)
            w["dirs"], w["moves"] = (1, -1), 0
            if not w["entries"]:
                del work[name]
    return cfg, rows, decisions


def measure_runtime(backend, dump, cache, name, options, current, rounds, warmup, confidence):
    """Mean wall time of ca runs with each value of `name` ({value: run-time options}), the order rotating between
    rounds. Returns (best value: `current` unless one is significantly faster, rows, {value: comparison})."""
    values = list(options)
    samples = {v: [] for v in values}
    rows = []
    for r in range(warmup + rounds):
        for v in values[r % len(values):] + values[:r % len(values)]:
            log.info(f"{'Round ' + str(r - warmup + 1) + '/' + str(rounds) if r >= warmup else 'Warm-up'}: {name} {v}")
            try:
                wall = backend.get_wall_times(dump=dump, cache_dir=cache, options=options[v])
            except (RuntimeError, TimeoutError) as e:
                log.warning(f"Run with {name} {v} failed ({e}): no sample")
                continue
            if r >= warmup and len(wall):
                samples[v].append(float(np.mean(wall)))
                rows.append({"phase": name, "round": r - warmup, "candidate": v, "mean_wall_time_ms": samples[v][-1]})
    best, summary = current, {}
    for v in values:
        if v == current or len(samples[v]) < 2 or len(samples[current]) < 2:
            continue
        c = compare(samples[current], samples[v], confidence)
        summary[v] = {"mean_ms": c.mean_optimized, "current_ms": c.mean_default, "gain_pct": c.improvement_pct,
                      "ci_pct": [c.improvement_ci_low_pct, c.improvement_ci_high_pct], "verdict": c.verdict}
        log.info(f"{name} {current} -> {v}: {c.mean_default:.3f} -> {c.mean_optimized:.3f} ms "
                 f"({c.improvement_pct:+.2f} %, CI [{c.improvement_ci_low_pct:.2f}, "
                 f"{c.improvement_ci_high_pct:.2f}] %): {c.verdict}")
        if c.verdict == IMPROVEMENT and c.mean_optimized < np.mean(samples[best]):
            best = v
    return best, rows, summary


def refine_runtime(backend, cfg, header_text, header_file, scratch, rounds, warmup, confidence):
    """Gather mode, then stack size (from the largest scratch per thread of a profiled run of `cfg`).
    Returns ({PAR: new value}, rows, summary)."""
    defaults = base_header.resolved_defines(header_text)

    def current(name):
        value = cfg.get(name, defaults.get(base_header.macro_for(name)))
        return int(value) if value is not None else None

    dump, cache = compiled(backend, cfg, header_file, scratch, "final")
    backend.profile_benchmark(dump=dump, cache_dir=cache)
    changes, rows, summary, options = {}, [], {}, []
    gather = current(GATHER)
    if gather is None:
        log.warning(f"No {GATHER} in the header: gather mode not refined")
    else:
        candidates = {v: [GATHER_OPTION, str(v)] for v in sorted({gather, *GATHER_MODES})}
        best, r, summary[GATHER] = measure_runtime(backend, dump, cache, GATHER, candidates, gather, rounds, warmup,
                                                   confidence)
        rows += r
        options = candidates[best]
        if best != gather:
            changes[GATHER] = best
    stack, scratch_bytes = current(STACK), backend.max_scratch_bytes()
    if stack is None or not scratch_bytes:
        log.warning(f"No {STACK} in the header or no scratch size in the trace: stack size not refined")
    else:
        low = -(-scratch_bytes // 1024) * 1024
        log.info(f"Largest scratch per thread: {scratch_bytes} B; stack sizes from {low} B")
        candidates = {v: options + [STACK_OPTION, str(v)] for v in sorted({stack, *(m * low for m in STACK_MULTIPLES)})}
        best, r, summary[STACK] = measure_runtime(backend, dump, cache, STACK, candidates, stack, rounds, warmup,
                                                  confidence)
        rows += r
        if best != stack:
            changes[STACK] = best
    return changes, rows, summary


def run(backend, steps, cfg, header_text, header_file, workdir, rounds, warmup, confidence):
    """Both phases on the selected configuration `cfg`; writes refine_samples.csv and refine_summary.yaml.
    Returns the refined configuration."""
    scratch = os.path.join(workdir, "work")
    os.makedirs(scratch, exist_ok=True)
    log.info(f"\n========== REFINEMENT: {warmup} warm-up + {rounds} rounds per candidate ==========\n")
    refined, rows, decisions = refine_block_sizes(backend, steps, cfg, header_file, scratch, rounds, warmup, confidence)
    par_changes, runtime_rows, runtime = refine_runtime(backend, refined, header_text, header_file, scratch, rounds,
                                                        warmup, confidence)
    refined.update(par_changes)
    changes = {k: v for k, v in refined.items() if cfg.get(k) != v}
    if rows + runtime_rows:
        fields = list(dict.fromkeys(k for row in rows + runtime_rows for k in row))
        with open(os.path.join(workdir, "refine_samples.csv"), "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows + runtime_rows)
    with open(os.path.join(workdir, "refine_summary.yaml"), "w") as f:
        yaml.safe_dump({"changes": changes, "block_sizes": decisions, "runtime": runtime}, f, sort_keys=False)
    lines = ["========== REFINEMENT ==========", *(f"{k}: {cfg.get(k, 'default')} -> {v}" for k, v in changes.items())]
    log.info("\n" + "\n".join(lines if changes else lines + ["No significant change"]) + "\n" + "=" * 32)
    log.info(f"Summary: {os.path.join(workdir, 'refine_summary.yaml')}")
    return refined
