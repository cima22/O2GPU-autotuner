"""The base parameter header of a tuning, generated from the `ca` build itself.

`ca --RTCTECHprintLaunchBounds 2` prints the launch bounds and GPUCA_PAR_* parameters it would use on this GPU
and exits before compiling. The printed values are already resolved, so the links between parameters are lost,
e.g. the StreamCompaction kernels using GPUCA_PAR_CF_SCAN_WORKGROUP_SIZE. They are restored from
  - GPUParameters.csv of the O2 checkout: rows whose default value is another macro;
  - tune_spaces/_kernel_groups.yaml: kernels the tuner tunes together (e.g. the three GMMergerTrackFit variants).
A member is linked only if its printed value equals the target's, so the header reproduces ca's defaults exactly.

On AMD, the printout is the code given to the RTC compiler: the second launch-bound value is already converted from
minimum blocks per CU (what parameter headers and .par files hold) to minimum waves per EU,
ceil(maxThreads * minBlocks / (AMD_EUS_PER_CU * WARP_SIZE)). waves_to_min_blocks() converts it back.
"""
import csv
import difflib
import os
import re
from collections import Counter

import yaml

from O2GPU_autotuner import config, environment, spaces

PRINT_MARKER = "RTC Launch Bounds:"
PRINT_OPTION = ["--RTCTECHprintLaunchBounds", "2"]
CSV_IN_O2 = os.path.join("GPU", "GPUTracking", "Definitions", "Parameters", "GPUParameters.csv")
DEFAULTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "defaults")
BUNDLED = "bundled"   # --parameter-file value selecting the bundled header of the detected vendor
AMD_MARKER = "GPUCA_PAR_AMD_EUS_PER_CU"   # defined by AMD headers only; ca aborts on AMD GPUs without it
GROUPS_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "tune_spaces", "_kernel_groups.yaml")
HEADER_NAME = "baseParams.h"

_DEFINE = re.compile(r"^\s*#define\s+(\w+)(?:\s+(.*?))?\s*$")
_MACRO = re.compile(r"GPUCA_\w+")


def parse_defines(text):
    """[(macro, value)] of every `#define` in `text`, in order."""
    return [(m.group(1), m.group(2) or "") for m in map(_DEFINE.match, text.splitlines()) if m]


def parse_printed_defines(output):
    """[(macro, value)] printed by `ca --RTCTECHprintLaunchBounds` after "RTC Launch Bounds:".
    Raises ValueError when ca printed none (e.g. it crashed before)."""
    lines = output.splitlines()
    start = next((i for i, line in enumerate(lines) if line.strip() == PRINT_MARKER), None)
    if start is None:
        raise ValueError(f"ca did not print its launch bounds ('{PRINT_MARKER}' missing from its output)")
    defines = []
    for line in lines[start + 1:]:
        m = _DEFINE.match(line)
        if not m:
            if defines:
                break
            continue
        defines.append((m.group(1), m.group(2) or ""))
    if not defines:
        raise ValueError(f"ca printed '{PRINT_MARKER}' but no #define after it")
    return defines


def waves_to_min_blocks(defines):
    """Undo O2's AMD conversion of the printed launch bounds (see the module docstring). Returns (defines, notes).
    Picks the largest minBlocks giving the printed waves per EU; for small blocks several values give the same
    waves (e.g. 7 and 8 blocks of 64 threads both give 2), and all of them compile to the same code.
    Without GPUCA_PAR_AMD_EUS_PER_CU > 0 (NVIDIA), the defines are returned unchanged."""
    values = dict(defines)
    try:
        factor = int(values.get("GPUCA_PAR_AMD_EUS_PER_CU", 0)) * int(values.get("GPUCA_WARP_SIZE", 0))
    except ValueError:
        factor = 0
    if factor <= 0:
        return list(defines), []
    converted, notes = [], []
    for macro, value in defines:
        parts = [p.strip() for p in value.split(",")]
        if macro.startswith("GPUCA_LB_") and len(parts) == 2 and all(p.isdigit() for p in parts) and int(parts[0]) > 0:
            threads, waves = int(parts[0]), int(parts[1])
            blocks = waves * factor // threads
            if -(-threads * blocks // factor) == waves:
                value = f"{threads}, {blocks}"
            else:
                notes.append(f"{macro} {value}: no minimum blocks per CU gives {waves} waves per EU, kept as printed")
        converted.append((macro, value))
    return converted, notes


def csv_links(csv_path):
    """{target macro: [member names]} for the rows of O2's GPUParameters.csv whose default is another GPUCA_ macro,
    e.g. "GPUCA_PAR_CF_SCAN_WORKGROUP_SIZE": ["GPUTPCCFStreamCompaction_scanStart", ...]."""
    links = {}
    with open(csv_path, newline="") as f:
        reader = csv.reader(f)
        column = next(reader).index("default")
        for row in reader:
            if len(row) <= column:
                continue
            value = row[column].strip().strip('"').strip()
            if _MACRO.fullmatch(value):
                links.setdefault(value, []).append(row[0].strip())
    return links


def load_groups(path=GROUPS_FILE):
    """{target macro: [member names]} from the kernel groups file (empty if it does not exist)."""
    if not os.path.exists(path):
        return {}
    with open(path) as f:
        return {str(k): [str(m) for m in v] for k, v in (yaml.safe_load(f) or {}).items()}


def merge_links(*sources):
    merged = {}
    for links in sources:
        for target, members in links.items():
            merged.setdefault(target, [])
            merged[target] += [m for m in members if m not in merged[target]]
    return merged


def _same(a, b):
    return re.sub(r"\s+", "", a) == re.sub(r"\s+", "", b)


def build_header(defines, links, source="ca --RTCTECHprintLaunchBounds 2"):
    """Header text from ca's printed `defines`, with the `links` restored. Returns (text, notes)."""
    values = dict(defines)

    def macro_of(name):
        for prefix in ("GPUCA_LB_", "GPUCA_PAR_", ""):
            if prefix + name in values:
                return prefix + name
        return None

    linked, added, notes = {}, [], []
    for target, names in links.items():
        members = [m for m in map(macro_of, names) if m and m != target]
        if not members:
            continue
        if target in values:
            base = values[target]
        else:   # a target ca does not print (not a kernel): define it with the members' most common value
            base = Counter(values[m] for m in members).most_common(1)[0][0]
            added.append((target, base))
            values[target] = base
        for m in members:
            if _same(values[m], base):
                linked[m] = target
            else:
                notes.append(f"{m} is {values[m]} on this GPU, not {target} ({base}): kept separate")

    lines = [f"// Base parameters of the tuning, generated by O2GPU_autotuner from `{source}`",
             "// (the defaults of this ca build on this GPU), with the links between parameters restored.", ""]
    lines += [f"#define {target} {value}" for target, value in added]
    lines += [f"#define {macro} {linked.get(macro, value)}".rstrip() for macro, value in defines]
    return "\n".join(lines) + "\n", notes


def macro_for(name):
    """The header macro a tune-space entry rewrites (see rewrite_header)."""
    return f"GPUCA_{name}" if name.startswith("PAR_") else f"GPUCA_LB_GPUTPC{name}"


def missing_names(header_text, spaces):
    """Tune-space entries with no #define in the header, which rewrite_header would silently skip.
    Returns [(step, name, [suggestions])]; suggestions are tune-space names."""
    defined = {macro for macro, _ in parse_defines(header_text)}
    problems = []
    for step, space in spaces.items():
        for name in space or {}:
            macro = macro_for(name)
            if macro in defined:
                continue
            candidates = sorted(d for d in defined if d.startswith(macro + "_"))
            candidates += [d for d in difflib.get_close_matches(macro, defined, n=3, cutoff=0.75) if d not in candidates]
            problems.append((step, name, [name_for(c) for c in candidates]))
    return problems


def kernel_for(name):
    """Name in the profiler trace of the kernel of a tune-space entry, e.g. krnl_GPUTPCTrackletSelector."""
    return "krnl_" + macro_for(name)[len("GPUCA_LB_"):]


def step_kernels(header_text, space):
    """{kernel name in the trace: tune-space entry} for every kernel whose launch bounds the entries of `space` set:
    the kernel of each entry, and each kernel whose GPUCA_LB_ macro links to an entry's macro in the header, e.g. the
    StreamCompaction kernels for PAR_CF_SCAN_WORKGROUP_SIZE, both NoiseSuppression kernels for CFNoiseSuppression."""
    raw = {macro: value.strip() for macro, value in parse_defines(header_text)}
    entry_of_macro = {macro_for(name): name for name in space or {}}
    kernels = {kernel_for(name): name for name in space or {} if not name.startswith("PAR_")}
    for macro in raw:
        if not macro.startswith("GPUCA_LB_"):
            continue
        chain, value = [macro], raw[macro]
        while value in raw and value not in chain:   # follow the links, stopping at a cycle
            chain.append(value)
            value = raw[value]
        entry = next((entry_of_macro[m] for m in chain if m in entry_of_macro), None)
        if entry is not None:
            kernels.setdefault("krnl_" + macro[len("GPUCA_LB_"):], entry)
    return kernels


def resolved_defines(header_text):
    """{macro: value} of the header, a value that is just another macro replaced by that macro's value."""
    values = {macro: value.strip() for macro, value in parse_defines(header_text)}

    def resolve(value):
        for _ in range(len(values)):   # bounded: a cycle of links ends unresolved
            if value not in values:
                break
            value = values[value]
        return value
    return {macro: resolve(value) for macro, value in values.items()}


def parse_launch_bounds(value):
    """(threads, min blocks) of a launch-bound value "T", "T, B" or "T, B, forceBlocks" (B = 0 when absent),
    or None if it is not numeric."""
    parts = [p.strip() for p in value.split(",")]
    if not 1 <= len(parts) <= 3 or not all(p.isdigit() for p in parts) or int(parts[0]) <= 0:
        return None
    return int(parts[0]), int(parts[1]) if len(parts) > 1 else 0


def default_config(header_text, space):
    """The values of a tune space in a header, as StepTuner samples them: (config, problems) with config
    {kernel: {"block_size": T, "blocks_per_sm": B}, "PAR_X": value} and problems listing what is missing."""
    values = resolved_defines(header_text)
    config, problems = {}, []
    for name in space or {}:
        macro = macro_for(name)
        value = values.get(macro)
        if value is None:
            problems.append(f"{name}: no #define {macro}")
        elif name.startswith("PAR_"):
            config[name] = int(value) if re.fullmatch(r"-?\d+", value) else value
        elif parse_launch_bounds(value) is None:
            problems.append(f"{name}: {macro} is '{value}', not '<threads>[, <min blocks>]'")
        else:
            threads, blocks = parse_launch_bounds(value)
            config[name] = {"block_size": threads, "blocks_per_sm": blocks}
    return config, problems


def name_for(macro):
    if macro.startswith("GPUCA_LB_GPUTPC"):
        return macro[len("GPUCA_LB_GPUTPC"):]
    return macro[len("GPUCA_"):] if macro.startswith("GPUCA_PAR_") else macro


def format_missing(problems, header):
    lines = [f"These tune-space entries have no #define in {header}, so tuning them would change nothing:"]
    for step, name, suggestions in problems:
        hint = f" (did you mean: {', '.join(suggestions)}?)" if suggestions else ""
        lines.append(f"  - {step}.yaml: {name}{hint}")
    lines.append("Fix the tune spaces, or link the new names in tune_spaces/_kernel_groups.yaml.")
    return "\n".join(lines)


# --------------------------------------------------------------------------- setting values

def rewrite_header(text, kernels_config):
    """Return `text` (a GPU parameter header) with launch bounds and PAR macros replaced.

    kernels_config maps
      - kernel name -> {"block_size": int|None, "blocks_per_sm": int|None}
        (rewrites `#define GPUCA_LB_GPUTPC<kernel> <block_size>[, <blocks_per_sm>]`;
        blocks_per_sm == 0 drops the second value, None leaves it untouched)
      - "PAR_<NAME>" -> value  (rewrites `#define GPUCA_PAR_<NAME> <value>`)
    Lines that do not match any entry are returned unchanged.
    Raises ValueError for a parameter of spaces.do_not_tune().
    """
    forbidden = sorted(set(kernels_config) & set(spaces.do_not_tune()))
    if forbidden:
        raise ValueError(f"Refusing to change {', '.join(forbidden)}: listed in {spaces.DO_NOT_TUNE_FILE}")
    macro_updates = {}
    kernel_updates = {}
    for key, value in kernels_config.items():
        if isinstance(value, dict):
            kernel_updates[key] = value
        elif key.startswith("PAR_"):
            macro_updates[f"GPUCA_{key}"] = value

    new_lines = []
    for line in text.splitlines(keepends=True):
        stripped = line.strip()
        for macro_name, macro_value in macro_updates.items():
            if re.match(rf"#define\s+{re.escape(macro_name)}(\s|$)", stripped):
                line = f"#define {macro_name} {macro_value}\n"
                break
        for kernel_name, bounds in kernel_updates.items():
            define_name = f"GPUCA_LB_GPUTPC{kernel_name}"
            match = re.match(rf"^(\s*#define\s+{re.escape(define_name)}\s+)(.*)", line)
            if not match:
                continue
            prefix = match.group(1)
            existing_vals = [v.strip() for v in match.group(2).strip().split(",") if v.strip()]
            if not existing_vals:
                continue
            if bounds.get("block_size") is not None:
                existing_vals[0] = str(bounds["block_size"])
            bpsm = bounds.get("blocks_per_sm")
            if bpsm is not None:
                if bpsm > 0:
                    if len(existing_vals) >= 2:
                        existing_vals[1] = str(bpsm)
                    else:
                        existing_vals.append(str(bpsm))
                else:
                    existing_vals = existing_vals[:1]
            line = f"{prefix}{', '.join(existing_vals)}\n"
            break
        new_lines.append(line)
    return "".join(new_lines)


# --------------------------------------------------------------------------- the header of a run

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


def generate_base_header(backend, output_dir, o2_dir):
    """Write <output_dir>/baseParams.h from the defaults of this ca build on this GPU, with the links between
    parameters restored (see base_header). Returns its path. Raises ValueError if that is not possible."""
    output = backend.print_launch_bounds()
    log = os.path.join(config.log_dir(output_dir), "ca_launch_bounds.log")
    with open(log, "w") as f:
        f.write(output)
    try:
        defines, notes = waves_to_min_blocks(parse_printed_defines(output))
    except ValueError as e:
        tail = "".join("\n    " + line for line in output.strip().splitlines()[-5:])
        raise ValueError(f"{e}. Last lines of its output (all of it in {log}):{tail}\n"
                         f"To use a header instead: --parameter-file <header>, or --parameter-file {BUNDLED}.") from e
    csv_path = os.path.join(o2_dir, CSV_IN_O2) if o2_dir else None
    if not csv_path or not os.path.isfile(csv_path):
        raise ValueError(f"GPUParameters.csv of the O2 checkout not found ({csv_path or 'O2 checkout unknown'}). It is "
                         "needed to restore the links between parameters (e.g. the StreamCompaction kernels follow "
                         f"PAR_CF_SCAN_WORKGROUP_SIZE). Set ${environment.O2_DIR_VAR}, or pass --parameter-file.")
    links = merge_links(csv_links(csv_path), load_groups())
    text, link_notes = build_header(defines, links)
    for note in notes + link_notes:
        print(f"[INFO] {note}")
    path = os.path.join(output_dir, HEADER_NAME)
    with open(path, "w") as f:
        f.write(text)
    print(f"[INFO] Base parameters generated from ca's defaults ({len(defines)} values, links from {csv_path}): {path}")
    return path
