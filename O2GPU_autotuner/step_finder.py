#!/usr/bin/env python3
"""Automatic step finder (o2gpu-steps): derive the tuning steps from a kernel trace of ca.

A unit is one macro of the base header the tuner can set: a launch bound GPUCA_LB_GPUTPC<X> or a GPUCA_PAR_<X>,
reached from a kernel's GPUCA_LB_ macro through the links of the header (e.g. the StreamCompaction kernels -> the unit
PAR_CF_SCAN_WORKGROUP_SIZE, both NoiseSuppression kernels -> CFNoiseSuppression). Kernels whose bounds end at another
macro (GPUCA_WARP_SIZE, GPUCA_LB_COMPRESSION_GATHER) or have none (rocprim, runtime copies and memsets) are not units.

Two units are in the same step when their kernels really run at the same time: a launch of one overlaps a launch of
the other for more than `min_overlap` of the shorter of the two and more than `min_shared_us`, in any event. They
share the GPU then, so the time of one depends on the launch bounds of the other. (The absolute minimum keeps apart
kernels that run one after the other: their timestamps can overlap by a fraction of a microsecond, which is more than
1 % of a kernel of a few microseconds.) The steps are the connected components of these overlaps. Units
that never run at the same time do not influence each other's time and get separate steps; the tuner tunes all steps
in the same iterations (one compile and one ca run for all), so separate steps cost nothing.

A step is timed by the busy time of its own kernels (parsing.step_durations_ms): the length of the union of their
intervals per event. Steps whose busy time is below `threshold` of the busy time of all kernels of an event are
dropped: their units keep their defaults.

Steps are named (see step_name): a step holding an anchor of _step_names.yaml gets that name, a single unit its
tune-space name, variants of one kernel class the class name, anything else <first unit>_plus<N>.
"""
import argparse
import copy
import datetime
import os
import subprocess
from dataclasses import dataclass, field

import yaml

from O2GPU_autotuner import base_header, config, environment, spaces
from O2GPU_autotuner.benchmark_backend import parsing

NAMES_FILE = "_step_names.yaml"      # {step name: anchor unit}
PAR_FILE = "_par_kernels.yaml"       # {PAR_X: unit whose step tunes it}
REPORT_FILE = "_steps.yaml"          # written next to the generated tune spaces
DEFAULT_ENTRY = {"block_size": {"type": "range", "min": 1, "max_value": "max_block_size", "step": 1}}
DEFAULT_THRESHOLD = 0.01
DEFAULT_MIN_OVERLAP = 0.01
DEFAULT_MIN_SHARED_US = 1.0


# --------------------------------------------------------------------------- units

def kernel_units(header_text):
    """({trace kernel: unit}, {trace kernel: macro}) for every GPUCA_LB_ macro of the header: the unit is the tune-space
    name of the macro its links end at, if the tuner can set that macro; the second dict holds the other kernels with
    the macro they end at (e.g. krnl_GPUTPCCFDecodeZSLink: GPUCA_WARP_SIZE)."""
    raw = {macro: value.strip() for macro, value in base_header.parse_defines(header_text)}
    units, untunable = {}, {}
    for macro in raw:
        if not macro.startswith("GPUCA_LB_"):
            continue
        chain, value = [macro], raw[macro]
        while value in raw and value not in chain:   # follow the links, stopping at a cycle
            chain.append(value)
            value = raw[value]
        target = chain[-1]
        kernel = "krnl_" + macro[len("GPUCA_LB_"):]
        if target.startswith("GPUCA_LB_GPUTPC") or target.startswith("GPUCA_PAR_"):
            units[kernel] = base_header.name_for(target)
        else:
            untunable[kernel] = target
    return units, untunable


def unit_class(unit):
    """O2 kernel class of a unit: GMMergerHitWeights for GMMergerHitWeights_compute; a PAR is its own class."""
    return unit if unit.startswith("PAR_") else unit.split("_")[0]


# --------------------------------------------------------------------------- events

@dataclass
class Event:
    launches: list          # [(start ns, end ns, unit)] of the tunable kernels
    busy_ns: int            # busy time of all kernels of the event (tunable or not)
    other: dict             # {kernel: busy ns} of the kernels that are not units


def collect_events(views, units):
    """Events (parsing.split_events views) with at least one tunable kernel, as Event."""
    events = []
    for view in views:
        view = view.dropna(subset=["StartNs", "EndNs"])
        launches, other = [], {}
        for name, start, end in zip(view["Kernel_Name"], view["StartNs"], view["EndNs"]):
            kernel = parsing.kernel_id(name)
            if kernel in units:
                launches.append((int(start), int(end), units[kernel]))
            else:
                other.setdefault(kernel or str(name), []).append((int(start), int(end)))
        if launches:
            events.append(Event(launches, parsing.busy_ns(zip(view["StartNs"].astype("int64"), view["EndNs"].astype("int64"))),
                                {k: parsing.busy_ns(v) for k, v in other.items()}))
    return events


def overlapping_pairs(launches, min_overlap=DEFAULT_MIN_OVERLAP, min_shared_us=DEFAULT_MIN_SHARED_US):
    """{(unit a, unit b)} (a < b) of the units with launches running at the same time for more than `min_overlap` of
    the shorter of the two launches and more than `min_shared_us` microseconds."""
    pairs, active = set(), []
    for start, end, unit in sorted(launches):
        active = [a for a in active if a[1] > start]
        for other_start, other_end, other_unit in active:
            if other_unit == unit:
                continue
            shared = min(end, other_end) - start   # the active launch started before this one
            if shared > min_shared_us * 1e3 and shared > min_overlap * min(end - start, other_end - other_start):
                pairs.add(tuple(sorted((unit, other_unit))))
        active.append((start, end, unit))
    return pairs


# --------------------------------------------------------------------------- steps

@dataclass
class Step:
    name: str
    units: dict                     # {unit: mean busy ms per event}, largest first
    busy_ms: float                  # mean busy time per event of all its kernels
    fraction: float                 # busy_ms / mean busy time of all kernels of an event
    kept: bool
    overlaps: list = field(default_factory=list)   # [(unit a, unit b, number of events)]
    pars: list = field(default_factory=list)       # PAR entries attached through _par_kernels.yaml


@dataclass
class Result:
    steps: list
    n_events: int
    event_busy_ms: float
    other_ms: dict                  # {kernel: mean busy ms} of the kernels that are not units
    notes: list


def _mean_ms(values, n):
    return sum(values) / n / 1e6 if n else 0.0


def step_name(units, anchors):
    """Name of a step holding `units` (see the module docstring). `anchors`: {name: unit}, in priority order."""
    for name, anchor in anchors.items():
        if anchor in units:
            return name
    if len(units) == 1:
        return next(iter(units))
    classes = {unit_class(u) for u in units}
    if len(classes) == 1:
        return classes.pop()
    return f"{sorted(units)[0]}_plus{len(units) - 1}"


def _components(units, pairs):
    """{unit: representative} of the connected components of `units` joined by `pairs`."""
    parent = {u: u for u in units}

    def find(u):
        while parent[u] != u:
            parent[u] = parent[parent[u]]
            u = parent[u]
        return u

    for a, b in pairs:
        parent[find(a)] = find(b)
    return {u: find(u) for u in parent}


def find_steps(events, threshold=DEFAULT_THRESHOLD, min_overlap=DEFAULT_MIN_OVERLAP, anchors=None, par_units=None,
               min_shared_us=DEFAULT_MIN_SHARED_US, forbidden=None):
    """Group the units of `events` into steps (see the module docstring). Returns a Result. `forbidden`: names never
    tuned (spaces.do_not_tune()); such PARs are not attached."""
    anchors, par_units, notes, forbidden = anchors or {}, par_units or {}, [], forbidden or {}
    n = len(events)
    all_units, pair_events = set(), {}
    for event in events:
        all_units.update(unit for _, _, unit in event.launches)
        for pair in overlapping_pairs(event.launches, min_overlap, min_shared_us):
            pair_events[pair] = pair_events.get(pair, 0) + 1
    group_of = _components(all_units, pair_events)
    # the steps there would be with the overlaps seen in at least half of the events only
    common_of = _components(all_units, [p for p, count in pair_events.items() if count * 2 >= n])

    groups = {}
    for unit, group in group_of.items():
        groups.setdefault(group, set()).add(unit)
    unit_busy = {u: [] for u in all_units}
    group_busy = {g: [] for g in groups}
    for event in events:
        per_unit, per_group = {}, {}
        for start, end, unit in event.launches:
            per_unit.setdefault(unit, []).append((start, end))
            per_group.setdefault(group_of[unit], []).append((start, end))
        for unit, intervals in per_unit.items():
            unit_busy[unit].append(parsing.busy_ns(intervals))
        for group, intervals in per_group.items():
            group_busy[group].append(parsing.busy_ns(intervals))
    event_busy = _mean_ms([e.busy_ns for e in events], n)

    # Busiest first, also for the names: a small (perhaps dropped) step never takes the name of a bigger one.
    found = sorted(((_mean_ms(group_busy[g], n), sorted(members), members) for g, members in groups.items()),
                   key=lambda f: (-f[0], f[1]))
    steps, used = [], {}
    for busy, _, members in found:
        units = {u: _mean_ms(unit_busy[u], n) for u in sorted(members, key=lambda u: (-sum(unit_busy[u]), u))}
        fraction = busy / event_busy if event_busy else 0.0
        claimed = [a for a, unit in anchors.items() if unit in members]
        if len(claimed) > 1:
            notes.append(f"Step with {', '.join(claimed)} anchors: named {claimed[0]}.")
        name = step_name(members, anchors)
        if name in used:
            used[name] += 1
            notes.append(f"Two steps would be named {name}: the second is {name}_{used[name]}.")
            name = f"{name}_{used[name]}"
        else:
            used[name] = 1
        overlaps = sorted((a, b, c) for (a, b), c in pair_events.items() if a in members)
        if len({common_of[u] for u in members}) > 1:
            rare = [f"{a} and {b} in {count} of {n} events" for a, b, count in overlaps
                    if count * 2 < n and common_of[a] != common_of[b]]
            notes.append(f"Step {name} is one step only because of overlaps seen in fewer than half of the events: "
                         f"{'; '.join(rare)}.")
        steps.append(Step(name, units, busy, fraction, fraction >= threshold, overlaps))

    for par, unit in par_units.items():
        owner = next((s for s in steps if unit in s.units), None)
        if par in forbidden:
            notes.append(f"{par}: in _par_kernels.yaml but must not be tuned (do_not_tune.yaml), so it is not attached.")
        elif owner is None:
            notes.append(f"{par}: its kernel {unit} is not in the trace, so it is not tuned.")
        elif not owner.kept:
            notes.append(f"{par}: its kernel {unit} is in the dropped step {owner.name}, so it is not tuned.")
        elif par not in owner.units:
            owner.pars.append(par)

    other = {}
    for event in events:
        for kernel, busy in event.other.items():
            other[kernel] = other.get(kernel, 0) + busy
    other_ms = {k: v / n / 1e6 for k, v in sorted(other.items(), key=lambda kv: -kv[1])} if n else {}
    return Result(steps, n, event_busy, other_ms, notes)


# --------------------------------------------------------------------------- tune spaces

def load_templates(template_dir):
    """({entry: definition} from the tune spaces of `template_dir`, notes); the first definition of an entry wins."""
    entries, notes = {}, []
    if not os.path.isdir(template_dir):
        return entries, [f"No template tune spaces in {template_dir}: every kernel gets the default range."]
    for step, space in spaces.load_spaces(template_dir, spaces.discover_steps(template_dir)).items():
        for entry, definition in (space or {}).items():
            if entry in entries and entries[entry] != definition:
                notes.append(f"{entry} is defined differently in several template tune spaces: using the first one.")
            entries.setdefault(entry, definition)
    return entries, notes


def load_mapping(path):
    """{str: str} of a YAML mapping file, {} if it does not exist."""
    if not os.path.exists(path):
        return {}
    with open(path) as f:
        return {str(k): str(v) for k, v in (yaml.safe_load(f) or {}).items()}


def step_space(step, templates, notes, forbidden=None):
    """Tune space of a kept step: the template entry of each unit (default range for a kernel without one, listed in a
    note, since a kernel with constraints needs a template entry), without the units that must not be tuned
    (`forbidden`, spaces.do_not_tune()): they keep their defaults."""
    space, default_range = {}, []
    for unit in list(step.units) + step.pars:
        if unit in (forbidden or {}):
            notes.append(f"{unit} (step {step.name}) must not be tuned (do_not_tune.yaml): it keeps its default.")
        elif unit in templates:
            space[unit] = copy.deepcopy(templates[unit])
        elif unit.startswith("PAR_"):
            notes.append(f"{unit} (step {step.name}) has no template entry giving its values: not tuned, and the "
                         "kernels following it are not timed. Add it to a template tune space.")
        else:
            space[unit] = copy.deepcopy(DEFAULT_ENTRY)
            default_range.append(unit)
    if default_range:
        notes.append(f"Step {step.name}: no template entry for {', '.join(default_range)}, so the default block-size "
                     "range is used. Add an entry to a template tune space if a kernel needs constraints.")
    return space


def _previous_report(out_dir):
    path = os.path.join(out_dir, REPORT_FILE)
    if not os.path.exists(path):
        return None
    with open(path) as f:
        return yaml.safe_load(f) or {}


def check_output_dir(out_dir):
    """The generated step files listed by the previous report of `out_dir` (to be replaced). Raises ValueError if
    `out_dir` holds tune spaces that o2gpu-steps did not write, e.g. the hand-written ones."""
    previous = _previous_report(out_dir)
    generated = {s["name"] for s in (previous or {}).get("steps", []) if s.get("kept")}
    if os.path.isdir(out_dir):
        foreign = [s for s in spaces.discover_steps(out_dir) if s not in generated]
        if foreign:
            raise ValueError(f"{out_dir} holds tune spaces not written by o2gpu-steps ({', '.join(foreign)}.yaml): "
                             "choose another --spaces-out.")
    return previous


def membership_changes(previous, steps):
    """Lines describing how the kept steps differ from the `previous` report of the same directory."""
    if not previous:
        return []
    before = {s["name"]: set(s.get("units", {})) | set(s.get("pars", [])) for s in previous.get("steps", []) if s.get("kept")}
    after = {s.name: set(s.units) | set(s.pars) for s in steps if s.kept}
    lines = []
    for name in sorted(before.keys() | after.keys()):
        if name not in after:
            lines.append(f"step {name} is no longer generated")
        elif name not in before:
            lines.append(f"new step {name}")
        elif before[name] != after[name]:
            added, removed = sorted(after[name] - before[name]), sorted(before[name] - after[name])
            lines.append(f"step {name} changed:" + (f" added {', '.join(added)}" if added else "")
                         + (f" removed {', '.join(removed)}" if removed else ""))
    return lines


def write_steps(out_dir, result, templates, sources, threshold, min_overlap, previous=None,
                min_shared_us=DEFAULT_MIN_SHARED_US, forbidden=None):
    """Write one <step>.yaml per kept step and the report _steps.yaml to `out_dir`. Returns {step: path}."""
    os.makedirs(out_dir, exist_ok=True)
    for old in (s["name"] for s in (previous or {}).get("steps", []) if s.get("kept")):
        path = os.path.join(out_dir, f"{old}.yaml")
        if os.path.exists(path):
            os.remove(path)
    stamp = datetime.datetime.now().isoformat(sep=" ", timespec="seconds")
    written = {}
    for step in (s for s in result.steps if s.kept):
        space = step_space(step, templates, result.notes, forbidden)
        if not space:
            result.notes.append(f"Step {step.name} has nothing to tune: no tune space written.")
            continue
        units = ", ".join(f"{u} {ms:.1f}" for u, ms in step.units.items())
        header = (f"# Generated by o2gpu-steps on {stamp} from {', '.join(sources)}.\n"
                  f"# Units (mean busy ms per event): {units}" + (f"; attached: {', '.join(step.pars)}" if step.pars else "") + "\n"
                  f"# Busy time {step.busy_ms:.1f} ms per event, {100 * step.fraction:.1f} % of the GPU busy time of an event.\n")
        path = os.path.join(out_dir, f"{step.name}.yaml")
        with open(path, "w") as f:
            f.write(header + yaml.safe_dump(space, sort_keys=False))
        written[step.name] = path
    report = {
        "generated": stamp, "sources": list(sources), "events": result.n_events,
        "event_busy_ms": round(result.event_busy_ms, 3), "threshold": threshold, "min_overlap": min_overlap,
        "min_shared_us": min_shared_us,
        "steps": [{"name": s.name, "kept": s.kept, "busy_ms": round(s.busy_ms, 3), "fraction": round(s.fraction, 5),
                   "units": {u: round(ms, 3) for u, ms in s.units.items()}, "pars": s.pars,
                   "overlaps": [[a, b, c] for a, b, c in s.overlaps]} for s in result.steps],
        "not_units_ms": {k: round(v, 3) for k, v in result.other_ms.items()},
        "notes": result.notes,
    }
    with open(os.path.join(out_dir, REPORT_FILE), "w") as f:
        yaml.safe_dump(report, f, sort_keys=False)
    return written


def short_kernel_name(name):
    """A trace kernel name without template arguments, signature and suffix: void rocprim::detail::block_sort_kernel."""
    for stop in ("<", "(", " [clone", ".kd"):
        if stop in name:
            name = name[:name.index(stop)]
    return name.strip()


def format_result(result, threshold):
    lines = [f"{result.n_events} event{'s' if result.n_events != 1 else ''}, {result.event_busy_ms:.1f} ms of GPU busy "
             f"time per event; threshold {100 * threshold:g} % = {threshold * result.event_busy_ms:.1f} ms.", "",
             "Steps (busy ms per event, share of the GPU busy time, units with their own busy ms):"]
    for s in (s for s in result.steps if s.kept):
        units = ", ".join(f"{u} {ms:.1f}" for u, ms in s.units.items()) + "".join(f", {p}" for p in s.pars)
        lines.append(f"  {s.name:<36} {s.busy_ms:8.1f} ms {100 * s.fraction:5.1f} %   {units}")
    dropped = [s for s in result.steps if not s.kept]
    if dropped:
        lines += ["", "Dropped, below the threshold (their units keep their defaults): "
                      + ", ".join(f"{s.name} {s.busy_ms:.1f}" for s in dropped)]
    if result.other_ms:
        other = {}
        for kernel, ms in result.other_ms.items():
            other[short_kernel_name(kernel)] = other.get(short_kernel_name(kernel), 0) + ms
        top = [f"{k} {v:.1f}" for k, v in sorted(other.items(), key=lambda kv: -kv[1])[:6] if v >= 0.05]
        if top:
            lines += ["", f"Kernels that are not units (busy ms per event): {', '.join(top)}"]
    return "\n".join(lines)


# --------------------------------------------------------------------------- trace sources

def read_trace(path):
    """Kernel table of a trace written by the tuner's profiling: rocprofv3/rocprofv2 CSV (AMD) or nsys JSON lines (NVIDIA)."""
    if path.endswith(".csv"):
        return parsing.parse_amd_trace(path)
    if path.endswith(".jsonl"):
        return parsing.parse_nvidia_trace(path)
    raise ValueError(f"Unknown trace format: {path} (expected the tuner's times_raw.csv from rocprofv3/rocprofv2 or "
                     "times_raw.jsonl from nsys)")


def profile_defaults(args, output_dir):
    """Run ca once under the profiler with the default launch bounds. Returns (trace views, parameter file, source)."""
    from O2GPU_autotuner.benchmark_backend.benchmarkBackend import BenchmarkBackend
    workdir = config.workdir(args.workdir)
    gpu = config.gpu(args.gpu)
    dataset = config.dataset(args.dataset)
    explicit = config.parameter_file(args.parameter_file)
    child_env, _ = environment.resolve_and_load(args.env_setup, workdir)
    config.check_dataset(workdir, dataset)
    backend = BenchmarkBackend(output_dir, backend=args.backend, env=child_env, ca_dir=workdir, gpu=gpu)
    backend.dataset = dataset
    if args.nEvents is not None:
        backend.num_events = args.nEvents
    if explicit:
        parameter_file = base_header.resolve_parameter_file(explicit, backend.backend)
    else:
        parameter_file = base_header.generate_base_header(backend, output_dir, environment.find_o2_dir(workdir))
    views, trace = profile_views(backend, parameter_file)
    return views, parameter_file, trace


def profile_views(backend, parameter_file):
    """Run ca once under the profiler with the values of `parameter_file` (dataset and events: those of `backend`).
    Returns (trace views, trace file)."""
    print(f"[INFO] Profiling ca with the defaults of {parameter_file} on dataset {backend.dataset} ...")
    backend.update_param_file({}, parameter_file, log_file=backend.benchmark_backend_log)
    backend.rtc()
    backend.profile_benchmark()
    trace = os.path.join(backend.output_folder, "times_raw.csv" if backend.backend == "amd" else "times_raw.jsonl")
    return parsing.split_events(backend._get_df_from_raw()), trace


def find_and_write(views, header_text, template_dir, spaces_out, sources, threshold=DEFAULT_THRESHOLD,
                   min_overlap=DEFAULT_MIN_OVERLAP, min_shared_us=DEFAULT_MIN_SHARED_US):
    """Find the steps of the trace `views` (units from `header_text`, the base header of the traced run), write their
    tune spaces to `spaces_out` and print the result. Returns {step: path}. Raises ValueError (nothing written) if
    `spaces_out` holds other tune spaces or the trace has no unit."""
    previous = check_output_dir(spaces_out)
    units, _ = kernel_units(header_text)
    events = collect_events(views, units)
    if not events:
        raise ValueError("No kernel of the base header in the trace: nothing to group.")
    templates, template_notes = load_templates(template_dir)
    forbidden = spaces.do_not_tune()
    result = find_steps(events, threshold, min_overlap,
                        anchors=load_mapping(os.path.join(template_dir, NAMES_FILE)),
                        par_units=load_mapping(os.path.join(template_dir, PAR_FILE)), min_shared_us=min_shared_us,
                        forbidden=forbidden)
    result.notes[:0] = template_notes
    written = write_steps(spaces_out, result, templates, sources, threshold, min_overlap, previous, min_shared_us,
                          forbidden)
    print(format_result(result, threshold))
    for line in membership_changes(previous, result.steps):
        print(f"[INFO] Compared with the previous steps of {spaces_out}: {line}")
    for note in result.notes:
        print(f"[NOTE] {note}")
    print(f"\n[INFO] {len(written)} tune spaces written to {spaces_out} (report: {REPORT_FILE}).")
    return written


# --------------------------------------------------------------------------- command line

def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Find the tuning steps from a kernel trace of ca: kernels running at "
                                                 "the same time are tuned together, the others separately.")
    parser.add_argument("--trace", nargs="+", default=None,
                        help="Existing trace(s) written by the tuner (times_raw.csv of rocprofv3/rocprofv2, times_raw.jsonl of "
                             "nsys) instead of profiling ca. Needs --parameter-file: the base header of that run.")
    parser.add_argument("--output", default="o2gpu_steps",
                        help="Directory for the trace, logs and base header of the profiling run (default: ./o2gpu_steps)")
    parser.add_argument("--spaces-out", default=None,
                        help="Directory for the generated tune spaces (default: <output>/tune_spaces); give it to "
                             "o2gpu-tune --tune-spaces")
    parser.add_argument("--threshold", type=float, default=DEFAULT_THRESHOLD,
                        help="Drop steps whose busy time is below this fraction of the GPU busy time of an event (default 0.01)")
    parser.add_argument("--min-overlap", type=float, default=DEFAULT_MIN_OVERLAP,
                        help="Two launches run at the same time when they overlap for more than this fraction of the "
                             "shorter one (default 0.01)")
    parser.add_argument("--min-shared-us", type=float, default=DEFAULT_MIN_SHARED_US,
                        help="... and for more than this many microseconds (default 1): kernels that run one after the "
                             "other can overlap by less in the trace")
    parser.add_argument("--templates", default=None,
                        help="Tune-space directory giving the entry of each unit, the step names (_step_names.yaml) and "
                             f"the PAR attachments (_par_kernels.yaml) (default: ${config.TUNE_SPACE_DIR_VAR}, else the bundled ones)")
    parser.add_argument("--dataset", default=None, help=f"Dataset for the profiling run (default: ${config.DATASET_VAR})")
    parser.add_argument("--nEvents", type=int, help="Number of events of the profiling run (default: 3 runs over the dataset)")
    parser.add_argument("--backend", default="auto", help="Force a backend: auto, nvidia, amd")
    parser.add_argument("--workdir", default=None, help=f"Directory of the standalone build (default: ${config.WORKDIR_VAR})")
    parser.add_argument("--gpu", default=None, help=f"GPU device index used by ca (default: ${config.GPU_VAR})")
    parser.add_argument("--parameter-file", default=None,
                        help="Base header: the defaults profiled, and the links between kernels and units. Default: "
                             f"${config.PARAMETER_FILE_VAR}, else generated from the defaults of ca, as o2gpu-tune does.")
    parser.add_argument("--env-setup", default=None, help="Shell snippet preparing the environment, as for o2gpu-tune")
    return parser.parse_args(argv)


def main(argv=None):
    environment.line_buffered_output()
    args = parse_args(argv)
    output_dir = os.path.realpath(args.output)
    spaces_out = os.path.realpath(args.spaces_out or os.path.join(output_dir, "tune_spaces"))
    template_dir = config.tune_space_dir(args.templates)
    try:
        if not 0 <= args.threshold < 1 or not 0 <= args.min_overlap < 1:
            raise ValueError("--threshold and --min-overlap are fractions in [0, 1)")
        if args.min_shared_us < 0:
            raise ValueError("--min-shared-us must not be negative")
        check_output_dir(spaces_out)
        if args.trace:
            parameter_file = config.parameter_file(args.parameter_file)
            if not parameter_file or parameter_file == "bundled" or not os.path.isfile(parameter_file):
                raise ValueError("--trace needs --parameter-file <base header of the traced run> (e.g. <run>/baseParams.h)")
            sources = [os.path.realpath(t) for t in args.trace]
            views = [v for t in sources for v in parsing.split_events(read_trace(t))]
        else:
            os.makedirs(output_dir, exist_ok=True)
            views, parameter_file, source = profile_defaults(args, output_dir)
            sources = [source]
        with open(parameter_file, errors="replace") as f:
            header_text = f.read()
        find_and_write(views, header_text, template_dir, spaces_out, sources, args.threshold, args.min_overlap,
                       args.min_shared_us)
    except (RuntimeError, ValueError, OSError, subprocess.SubprocessError) as e:
        print(f"[ERROR] {e}")
        return 1
    print(f"[INFO] Tune them with:\n  o2gpu-tune --tune-spaces {spaces_out} ...")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
